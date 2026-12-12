"""Frozen urban S, one cold 7200-second engine per predeclared matrix."""
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import time

import numpy as np

from ..configuration import digest
from ..paths import PROJECT, RESULTS
from .city_value import encode, tape
from .environment_b import dump, table
from .environment_b_build import verify_tables
from .environment_b_design import legal
from .environment_b_fork import continuation
from .environment_b_pair import H, S_FILE, S_SHA, require, scheduler
from .prototype_build import bind, matrices
from .prototype_verify import verify
from .urban_demand import UrbanDemand
from .urban_graph_history import RECEIPT_SHA, STUDY, _sealed
from .urban_profile import city_profile
from .urban_review import CASES, HARDWARE


ARMS = tuple(f"s{seed}_{arm}" for seed in (13, 14) for arm in
             ("A_mean", "B_mean", "A_sample", "B_sample", "C_sample", "D_sample"))


def _check_cases(cases, hw):
    require(set(cases) == set(dict(CASES)), "Expected both urban days")
    for day, runs in cases.items():
        require(set(runs) == set(ARMS), f"Wrong arm budget for day {day}")
        for arm, x in runs.items():
            require(isinstance(x, np.ndarray) and legal(x, hw), f"Illegal layout: {day} {arm}")


def _runtime(receipt, city):
    seals = receipt["hashes"]
    base = STUDY / str(HARDWARE)
    require(city == json.loads(_sealed(base/"scenario.json", seals[f"{HARDWARE}/scenario.json"])),
            "Urban hardware or demand drift")
    build = base/"build"
    manifest = json.loads(_sealed(build/"receipt.json", seals[f"{HARDWARE}/build/receipt.json"]))
    model = json.loads(_sealed(STUDY/"scheduler.json", seals["scheduler.json"]))
    dll = build/"env_b_probe.dll"
    for path, stamp in ((dll, manifest["dll"]), (S_FILE, S_SHA)):
        require(path.is_file() and digest(path) == stamp, f"Missing or changed frozen dependency: {path}")
    w = scheduler()
    require(model == dict(archive=S_SHA, s24=sha256(w).hexdigest(), resource_prior=True,
                          epsilon=0, updates=0), "Different frozen scheduler")
    lib = ct.CDLL(str(dll))
    bind(lib)
    hw = city["hardware"]
    verify_tables(lib, hw)
    lib.pd_inspect.argtypes = [ct.c_void_p, ct.c_void_p]
    work, rates = np.empty((28, 32)), np.empty((28, 32))
    require(lib.pd_inspect(work.ctypes.data, rates.ctypes.data) == 896, "Wrong probe ABI")
    for actual, expected in zip((work, rates), matrices(hw)):
        np.testing.assert_array_equal(actual, expected)
    source = dict(commit=receipt["commit"], receipt_sha256=RECEIPT_SHA,
                  dll=dll.relative_to(PROJECT).as_posix(), dll_sha256=manifest["dll"],
                  model=S_FILE.relative_to(PROJECT).as_posix(), scheduler=model)
    return lib, w, source


def _prepare(folder, day, key, city, runs, receipt):
    archive = STUDY / str(HARDWARE) / str(key)
    seal = receipt["hashes"][f"{HARDWARE}/{key}/hashes.json"]
    hashes = json.loads(_sealed(archive/"hashes.json", seal))
    info = json.loads(_sealed(archive/"input.json", hashes["input.json"]))
    require((info["day_offset"], info["key"]) == (day, key), "Wrong day identity")
    old = json.loads(_sealed(archive/"D.jsonl", hashes["D.jsonl"]).splitlines()[0])
    first = json.loads(_sealed(archive/"plans.json", hashes["plans.json"]))["D"][0]
    ref = np.unpackbits(np.frombuffer(bytes.fromhex(first), dtype="u1")).reshape(28, 32).astype(bool)
    require(legal(ref, city["hardware"]) and ref.sum() == old["replicas"]
            and old["arm"] == "D" and old["gs"] == 1, "Invalid reference")
    plans = {"ref": ref[None], **{a: np.ascontiguousarray(x[None]) for a, x in runs.items()}}
    dump(folder/"plans.json", {name: [encode(seq[0])] for name, seq in plans.items()})

    class CheckedDay(UrbanDemand):
        def requests(self, step):
            # Verify the full second block before tape takes the 1.50001 s tail.
            rows = super().requests(step)
            i = step - day*12
            require(i in (0, 1), "Unregistered demand window")
            record = info["records"][i]
            require(not record["tail"] and record["gs"] == i+1 and len(rows) == record["count"]
                    and sha256(rows).hexdigest() == record["sha256"], "Demand fingerprint drift")
            return rows

    data = tape(city, day, key, 1, folder, demand=CheckedDay)
    require(data[1][1] == old["arrived"], "Reference arrival count mismatch")
    return data, plans, old, hashes, info["records"][0]["sha256"]


def _compare_reference(folder, archived, hashes, current):
    """The continuous archive refreshes S work rates at 7200 s. This tail does not."""
    equal = current["terminal_sha256"] == archived["terminal_sha256"]
    require(current["end_active"] == archived["active"], "Reference boundary differs")
    changed = 0
    if not equal:
        path = STUDY / str(HARDWARE) / folder.name / "D_terminal.npy"
        require(digest(path) == hashes[path.name], "Archived terminal file differs")
        n = current["arrived"]
        prior = np.load(path, mmap_mode="r", allow_pickle=False)[:n]
        now = np.load(folder/"ref_terminal.npy", mmap_mode="r", allow_pickle=False)[:n]
        require(sha256(prior).hexdigest() == archived["terminal_sha256"], "Archived terminal hash")
        diff = prior != now
        require(diff.any() and np.all(np.abs(prior[diff]) > H) and np.all(np.abs(now[diff]) > H),
                "Unexpected reference divergence before boundary")
        changed = int(diff.sum())
    delta = {k: current[k]-archived[k] for k in
             ("reward_raw", "completed_ms", "penalized_ms", "p99_completed_ms", "timeouts")}
    if equal:
        require(max(map(abs, delta.values())) < 1e-7, "Reference metrics differ")
    return dict(day=current["day"], key=current["key"], identical_terminals=equal,
                archived_terminal_sha256=archived["terminal_sha256"], changed_after_boundary=changed,
                active_at_7200=archived["active"], current_minus_archived=delta,
                note="Exact first-cohort replay" if equal else
                "Only crossing requests differ. Isolated tail holds first-period work rates. "
                "Full-day replay refreshes rates at 7200 s.")


def _reuse_reference(prior, folder, key):
    """Recover completed reference calls only, before starting other arms."""
    raw = _sealed(prior.with_suffix('.log'), '18862793a358692149844f584a2c7e1f1b52abe21705aa436ea7bcd1518638f7')
    tag = f'{key} ref '
    (summary,) = [json.loads(line[len(tag):]) for line in raw.decode('utf-16').splitlines()
                  if line.startswith(tag)]
    original = prior/'physics'/str(key)
    for name in ('plans.json', 'requests.npy', 'input.json'):
        require(digest(original/name) == digest(folder/name), 'Reference input changed')
    for name in ('ref.jsonl', 'ref_terminal.npy', 'ref_hosts.npy', 'ref_ticks.npy'):
        with (folder/name).open('xb') as target:
            target.write((original/name).read_bytes())
    require(summary['arm'] == 'ref' and summary['demand'] == key, 'Reference source')
    return summary, json.loads((folder/'ref.jsonl').read_bytes())


def _day(root, day, key, runs, city, receipt, lib, weights, prior):
    folder = root / str(key)
    folder.mkdir()
    hw = city["hardware"]
    data, plans, archived, hashes, main_sha = _prepare(folder, day, key, city, runs, receipt)
    scheduler_sha = sha256(weights).hexdigest()
    summaries, rows = [], []
    for name, seq in plans.items():
        matrix_sha = sha256(seq).hexdigest()
        if name == "ref" and prior is not None:
            print("REUSED_REF", day, key, matrix_sha, flush=True)
            summary, gs = _reuse_reference(prior, folder, key)
        else:
            print("URBAN_PHYSICAL", day, key, name, matrix_sha, flush=True)
            summary, (gs,) = continuation(lib, hw, folder, data, weights, name, seq, None, None)
        require(sha256(seq).hexdigest() == matrix_sha and summary["gs"] == 1
                and sha256(weights).hexdigest() == scheduler_sha
                and summary["max_work_error"] <= 1e-6 and summary["max_capacity_error"] <= 1e-8
                and summary["arrived"] == summary["completed"] + summary["timeouts"]
                and summary["pending_target"] == 0 and summary["switch"] == 0,
                f"Action or conservation mismatch {day} {name}")
        if name == "ref":
            # The simulator writes utilization to disk only, not to its return dict.
            ledger = json.loads((folder/"ref.jsonl").read_bytes())
            require(np.array_equal(ledger["utilization"], archived["utilization"])
                    and gs["stage_dispatches"] == archived["stage_dispatches"],
                    "Reference service before boundary differs")
        summaries.append(summary)
        rows.append(dict(**summary, day=day, key=key, matrix_sha256=matrix_sha,
                         main_external_sha256=main_sha,
                         **{k: gs[k] for k in ("reward_raw", "replicas", "terminal_sha256",
                                               "cpu_queue_samples", "wired_queue_samples")}))
    table(folder/"summary.csv", summaries)
    check = verify(folder, hw, plans)
    for row in rows:
        arm = check["arms"][row["arm"]]
        require(row["matrix_sha256"] == arm["layout_sha256"], "Verification layout identity")
        row.update(tail_requests=check["tail_requests"], **arm["per_period_ms"][0],
                   hosts_sha256=arm["cpu"]["hosts_sha256"], ticks_sha256=arm["cpu"]["ticks_sha256"])
    return rows, _compare_reference(folder, archived, hashes, rows[0])


def run_physics(out: Path, cases: dict[int, dict[str, np.ndarray]], prior=None) -> dict:
    """No online selection. Each day shares one tape across 13 independent engines."""
    started = time.perf_counter()
    require(out.resolve().is_relative_to((RESULTS/"URBAN_D_SCORE_20261213").resolve())
            and not (out/"physical.json").exists(), "Choose a fresh score audit output")
    city = city_profile()
    _check_cases(cases, city["hardware"])
    receipt = json.loads(_sealed(STUDY/"receipt.json", RECEIPT_SHA))
    lib, weights, source = _runtime(receipt, city)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT, text=True).strip()
    root = out/"physics"
    root.mkdir(parents=True)
    # eb_run creates one engine per call. Callback ledgers and split state are thread_local.
    with ThreadPoolExecutor(max_workers=2) as executor:
        jobs = [executor.submit(_day, root, d, k, cases[d], city, receipt, lib, weights.copy(), prior)
                for d, k in CASES]
        results = [job.result() for job in jobs]
    rows = [r for records, _ in results for r in records]
    require(len(rows) == 26 and digest(S_FILE) == S_SHA, "Budget or scheduler changed")
    result = dict(status="PASS", commit=commit, source=source, gs=len(rows), simulation_seconds=H,
                  tail_seconds=1.50001, latency_unit="ms", training_updates=0, rows=rows,
                  distinct_requests=sum(group[0]["arrived"] for group, _ in results),
                  scored_requests=sum(r["arrived"] for r in rows),
                  references_reused=2 if prior else 0, new_calls=24 if prior else 26,
                  reference_checks=[check for _, check in results], seconds=time.perf_counter()-started)
    dump(out/"physical.json", result)
    return result
