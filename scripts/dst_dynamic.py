"""Complete the EXP115 frozen timing panel without re-running historical arms."""
import argparse
from collections import Counter
from datetime import timedelta
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import numpy as np
import torch

from edge_joint.adaptive_physics import footprint, switch_cost
from edge_joint.adaptive_storage import append, run_lock
from scripts import dst_fixed4 as frozen


ROOT = Path("runs/results/DST_DYNAMIC")
DOC = Path("research/DST_DYNAMIC")
STABLE = frozen.ROOT
PERIODS = frozen.PERIODS
SEEDS = tuple(frozen.MODEL_SHA)
MODES = ("stable", "grow", "decline", "fluctuate")
POLICIES = ("fixed2", "fixed4", "KEEP", "learned")
CAP = 2016
WORKERS = 4
SMOKE_GS = 3
mature, require, write, fp = frozen.mature, frozen.require, frozen.write, frozen.fp


def historical_paths(seed, index):
    folder = mature.ROOT / "multi" / f"seed{seed}" / "episodes"
    return {arm: folder / f"test.{index}.{old}.json" for arm, old in (("fixed2", "2h"), ("learned", "last"))}


def case_id(seed, index):
    return f"{seed}.test.{index}"


def key_for(seed, index, arm):
    return f"{case_id(seed, index)}.{arm}"


def output(key):
    return ROOT / f"{key}.json"


def ledger_path(key):
    return ROOT / f"{key}.attempts.jsonl"


def action_for(arm, gs):
    require(arm in ("fixed4", "KEEP") and 1 <= gs <= PERIODS, "Unregistered policy or GS")
    return frozen.fixed4_action(gs) if arm == "fixed4" else int(gs == 1)


def verify_pair(original, other, case):
    require(original["case"] == other["case"] == case, "Original case mismatch")
    for z in (original, other):
        require(z["scored_periods"] == list(range(1, PERIODS + 1))
                and z["rows"][-1]["score_deadline"] == 4040 and not z["train"]
                and z["full_DS_state_frozen"] and z["new_T_updates"] == 0
                and all(r["epsilon"] == 0 and r["t_epsilon"] == 0 for r in z["rows"]), "Historical freeze or horizon")
    require(original["model_hashes"] == other["model_hashes"]
            and original["model_counts"] == other["model_counts"]
            and original["rows"][0]["active_matrix"] == other["rows"][0]["active_matrix"]
            and original["external_step_hashes"] == other["external_step_hashes"]
            and frozen.request_ids(original["ledger"]) == frozen.request_ids(other["ledger"]),
            "Historical pair is not matched")


def verified_new(z, original, arm):
    return (z.get("policy") == arm and z.get("case") == original["case"]
            and z.get("model_sha256") == frozen.MODEL_SHA[original["seed"]]
            and z.get("observed_until") == 4040 and z.get("physical_next_period") == 169
            and z.get("state_digest_before") and z["state_digest_before"] == z.get("state_digest_after")
            and z.get("new_training_updates") == dict(D=0, S=0, T=0)
            and [r["period"] for r in z["rows"]] == list(range(1, PERIODS + 1))
            and z["rows"][0]["active_matrix"] == original["rows"][0]["active_matrix"]
            and z["metrics"]["redeploy"] == (83 if arm == "fixed4" else 0)
            and all(r["action"] == ("BOOTSTRAP" if r["period"] == 1 else
                    "REDEPLOY" if action_for(arm, r["period"]) else "KEEP") for r in z["rows"])
            and frozen.request_ids(z["ledger"]) == frozen.request_ids(original["ledger"]))


def preflight():
    require(not frozen.git("status", "--porcelain", "--untracked-files=no"), "Commit tracked execution source before sealing")
    for path in ("edge_d", "edge_s", "edge_joint", "comparison", "configs", "scripts/exp088_run.py",
                 "scripts/exp106_physics.py", "scripts/exp115_train.py"):
        require(not frozen.git("diff", "877f3ae3", "HEAD", "--name-only", "--", path), f"Protected source drift: {path}")
    for arm, expected in (("fixed4", list(range(1, 168, 2))), ("KEEP", [1])):
        require([gs for gs in range(1, 169) if action_for(arm, gs)] == expected, f"{arm} cadence")
    protocol_path = mature.ROOT / "protocol.json"
    protocol = mature.read(protocol_path)
    resource = Path("runs/results/EXP114/resource_tables.json")
    require(mature.sha(resource) == protocol["resource_table_sha"], "Frozen resource tables")
    stable_completion = mature.read(STABLE / "completion.json")
    keep_archive = frozen.archived("physical_light_evidence")["records"]
    keep_cases = frozen.archived("physical_protocol")["cases"]
    sources = ("scripts/dst_dynamic.py", "scripts/dst_dynamic_report.py", "scripts/dst_fixed4.py",
               "scripts/dst_fixed4_report.py", "scripts/exp088_run.py", "edge_joint/adaptive_training.py")
    inputs, cases, jobs, inventory = {}, {}, {}, []
    for path in (protocol_path, resource, STABLE / "seal.json", STABLE / "completion.json"):
        inputs[path.as_posix()] = mature.sha(path)
    for seed in SEEDS:
        _, stable = frozen.history(seed)
        checkpoint, model, digest = frozen.loaded(seed, protocol, stable["2h"])
        inputs[checkpoint.as_posix()] = mature.sha(checkpoint)
        for index, mode in enumerate(MODES):
            paths = historical_paths(seed, index)
            fixed, learned = (mature.read(paths[a]) for a in ("fixed2", "learned"))
            case = next(c for c in protocol["cases"] if c["id"] == f"EXP115.{seed}.test.{index}")
            require(case["lifecycle"]["mode"] == mode and case["slots"] == PERIODS, "Registered demand type")
            verify_pair(fixed, learned, case)
            require(model.hashes() == fixed["model_hashes"] and fixed["metrics"]["redeploy"] == 167, "Mature identity/cadence")
            ps = case["lifecycle"]["plan_seed"]
            plan = mature.ROOT / "plans" / f"{ps}.json"
            receipt = mature.ROOT / "plan_identities" / f"{ps}.json"
            require(plan.is_file() and receipt.is_file()
                    and mature.sha(plan) == mature.read(receipt)["sha256"], "Historical plan identity")
            env = mature._world(case, protocol["candidate"])
            opening = frozen.physics.observation(env, None, frozen.physics.context(), 1, case, frozen.model_tuple(model))
            frozen.legal(opening["candidate"], env)
            require(frozen.physics.matrix_hex(opening["candidate"]) == fixed["rows"][0]["active_matrix"], "Opening layout drift")
            for row in learned["rows"][1:]:
                action, q, explored = model.t.act([*row["timing_observation"], (169 - row["period"]) / 167], 0.)
                require(action == row["t_action"] and not explored
                        and np.allclose(q, row["q_centered"], rtol=1e-6, atol=1e-6), "Archived T replay")
            for path in (*paths.values(), plan, receipt):
                inputs[path.as_posix()] = mature.sha(path)
            record = cases[case_id(seed, index)] = dict(case=case, case_sha256=fp(case), restored_state_digest=digest,
                request_sequence_sha256=fp(frozen.request_ids(fixed["ledger"])),
                opening_matrix=fixed["rows"][0]["active_matrix"], external_step_hashes=fixed["external_step_hashes"],
                user_plan=mature.read(receipt), model_sha256=frozen.MODEL_SHA[seed], fixed2_seconds=fixed["seconds"],
                arms={a: dict(origin="EXP115", path=p.as_posix()) for a, p in paths.items()})
            if index == 0:
                path = STABLE / f"test.0.seed{seed}.fixed4.json"
                require(mature.sha(path) == stable_completion["result_sha256"][str(seed)]
                        and verified_new(mature.read(path), fixed, "fixed4"), "Stable fixed4 receipt")
                inputs[path.as_posix()] = mature.sha(path)
                name = f"D0_KEEP_S.{seed}"
                require(next(c for c in keep_cases if c["seed"] == seed) == case, "Stable KEEP case")
                frozen.verify_history(seed, {"2h": fixed, "last": learned}, keep_archive[name], case)
                record["arms"].update(fixed4=dict(origin="DST_FIXED4", path=path.as_posix()),
                    KEEP=dict(origin="EXP122", key=name, archive=frozen.ARCHIVE))
                fig = STABLE / f"seed{seed}.reward-e2e-cost.png"
                inputs[fig.as_posix()] = mature.sha(fig)
                continue
            for arm, suffix in (("fixed4", "4h"), ("KEEP", "keep")):
                key = key_for(seed, index, arm)
                candidates = [paths["fixed2"].with_name(f"test.{index}.{s}.json") for s in set((suffix, arm))]
                found = False
                for path in sorted(candidates):
                    if not path.is_file():
                        continue
                    z = mature.read(path)
                    match = bool(verified_new(z, fixed, arm))
                    inventory.append(dict(path=path.as_posix(), strictly_paired=match))
                    if match:
                        inputs[path.as_posix()] = mature.sha(path)
                        record["arms"][arm] = dict(origin="verified_history", path=path.as_posix())
                        found = True
                        break
                if not found:
                    jobs[key] = dict(seed=seed, index=index, arm=arm, max_gs=PERIODS, historical_seconds=fixed["seconds"])
                    record["arms"][arm] = dict(origin="new", path=output(key).as_posix())
        require(mature.digest(model.state()) == digest, "Zero-GS preflight altered complete state")
    # Old EXP112 reports use different case identities and do not supply EXP115 counterparts.
    inventory.extend(dict(path=path.as_posix(), strictly_paired=False, case=mature.read(path).get("case"))
                     for path in sorted(Path("runs/results/EXP112").glob("seed*/compact/test.[123].keep.json")))
    cap = len(jobs) * PERIODS
    require(cap <= CAP and len(cases) == 8 and all(len(c["arms"]) == 4 for c in cases.values()), "Panel budget")
    # Longest first, with the first three GS of the first job serving as the smoke test.
    order = sorted(jobs, key=lambda key: (-jobs[key]["historical_seconds"], jobs[key]["arm"] == "KEEP", key))
    duration = sum(j["historical_seconds"] for j in jobs.values())
    now = mature.now()
    seal = dict(source_sha=frozen.head(), formal_base=frozen.BASE, registered_at=now.isoformat(),
        physical_limit=cap, maximum_authorized_gs=CAP, tail_seconds_per_job=8, updates=0,
        processes=WORKERS, threads_per_process=1, jobs=jobs, order=order, cases=cases,
        historical_inventory=inventory, inputs=inputs, sources={p: mature.sha(p) for p in sources},
        timing=dict(serial_historical_seconds=duration, historical_seconds_per_gs=duration / max(1, cap),
                    estimated_wall_seconds=[round(duration / WORKERS * 1.1), round(duration / WORKERS * 1.85)],
                    estimate_basis="EXP115 same-case fixed2, four processes, allowance for startup and contention"),
        smoke=dict(first_job=order[0] if order else None, gs=SMOKE_GS, counts_in_job=True))
    require(not (ROOT / "seal.json").exists(), "Already sealed")
    write(ROOT / "seal.json", seal)
    print(f"Sealed {len(jobs)} jobs, {cap} GS, {WORKERS} workers; ETA {seal['timing']}", flush=True)


def unpack(value):
    return np.unpackbits(np.frombuffer(bytes.fromhex(value), dtype=np.uint8)).reshape(28, 32).astype(bool)


class MeasuredSimulator(frozen.physics.ForkableMeasuredSimulator):
    """Observe each actual dispatch after the original scheduler has acted."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.dst_dispatch = np.zeros((28, 32), dtype=np.int32)

    def ready(self, request, previous=None):
        stage = self.c.services[request.arrival.service][request.index]
        super().ready(request, previous)
        self.dst_dispatch[stage, request.destination] += 1


def dispatch_audit(sim, env, row):
    counts = sim.dst_dispatch.copy()
    sim.dst_dispatch.fill(0)
    active = sim.deployment
    require(counts.sum() == row["s_decisions"] + row.get("drain_decisions", 0)
            and not counts[~active].any(), "Actual dispatch counts or legal mask")
    old = unpack(row["old_matrix"])
    require(row["switch_cost"] == switch_cost(env, old, active)
            and row["holding_cost"] == env.cost["holding_weight"] * footprint(env, active), "Original matrix fee")
    nodes = np.argwhere(counts > 0)
    return dict(dispatch_stage_node=[[int(k), int(n), int(counts[k, n])] for k, n in nodes],
                dispatch_includes_tail=row["period"] == PERIODS)


def worker(key):
    from scripts.exp106_physics import rows_read
    seal = mature.read(ROOT / "seal.json")
    job = seal["jobs"][key]
    require(seal["source_sha"] == frozen.head() and job["max_gs"] == PERIODS, "Worker code or quota")
    seed, index, arm = job["seed"], job["index"], job["arm"]
    registered = seal["cases"][case_id(seed, index)]
    reference = mature.read(registered["arms"]["fixed2"]["path"])
    p = mature.read(mature.ROOT / "protocol.json")
    ledger = ledger_path(key)
    with run_lock(ROOT / "locks" / key):
        require(not ledger.exists() and not output(key).exists(), "Existing physical attempt; no retry")
        count = 0
        def begin(s, gs):
            nonlocal count
            require(not (ROOT / "STOP_REQUESTED").exists(), "Stopped before another physical step")
            require(s == seed and gs == count + 1 and gs <= job["max_gs"], "Job quota or sequence")
            append(ledger, [dict(seed=seed, gs=gs, status="started", at=mature.now().isoformat(),
                                 tail_seconds=8 if gs == PERIODS else 0)])
            count += 1

        def progress(gs, row, seconds):
            if gs == SMOKE_GS and key == seal["smoke"]["first_job"]:
                path = ROOT / f"{key}.scored.jsonl"
                scored = rows_read(path)
                require([r["period"] for r in scored] == [1, 2] and sum(r["requests"] for r in scored) > 0
                        and row["action"] == ("REDEPLOY" if arm == "fixed4" else "KEEP"), "In-trajectory smoke")
                write(ROOT / "smoke.json", dict(job=key, included_gs=gs, settled_gs=[1, 2],
                      seconds_per_gs=seconds / gs, physical_state_continues=True,
                      verified=["requests", "dispatch legality", "resource conservation", "original fees", "GS3 timing"]))

        previous_factory = frozen.physics.ForkableMeasuredSimulator
        frozen.physics.ForkableMeasuredSimulator = MeasuredSimulator
        try:
            result = frozen.evaluate_frozen(seed, p, seal["source_sha"], registered, reference, arm,
                lambda gs: action_for(arm, gs), 83 if arm == "fixed4" else 0,
                ROOT / f"{key}.scored.jsonl", ledger, begin, dispatch_audit, progress)
            require(verified_new(result, reference, arm), "Completed trajectory identity")
            write(output(key), result)
            print(f"{key}: {result['seconds']:.2f}s, completed={result['metrics']['completed']}", flush=True)
        except Exception:
            write(ROOT / f"{key}.failure.json", dict(at=mature.now().isoformat(), traceback=traceback.format_exc()))
            raise
        finally:
            frozen.physics.ForkableMeasuredSimulator = previous_factory


def supervise():
    seal = mature.read(ROOT / "seal.json")
    require(seal["source_sha"] == frozen.head()
            and not frozen.git("status", "--porcelain", "--untracked-files=no"), "Sealed source changed")
    require(seal["physical_limit"] == PERIODS * len(seal["jobs"]) <= CAP
            and seal["processes"] == WORKERS and all(j["max_gs"] == PERIODS for j in seal["jobs"].values()), "Sealed budget")
    require(not (ROOT / "started.json").exists() and not list(ROOT.glob("*.attempts.jsonl")), "Run already started")
    for path, sha in (seal["sources"] | seal["inputs"]).items():
        require(mature.sha(path) == sha, f"Sealed file changed: {path}")
    start = mature.now()
    estimate = [(start + timedelta(seconds=s)).isoformat() for s in seal["timing"]["estimated_wall_seconds"]]
    write(ROOT / "started.json", dict(at=start.isoformat(), source_sha=seal["source_sha"], eta=estimate))
    print(f"Starting up to {seal['physical_limit']} GS; ETA {estimate}", flush=True)
    pending, active, failed = list(seal["order"]), {}, []
    signals = os.environ | {k: "1" for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}
    try:
        while active or (pending and not failed):
            for key, (proc, log) in list(active.items()):
                exitcode = proc.poll()
                if exitcode is None:
                    continue
                log.close()
                del active[key]
                if exitcode:
                    failed.append(dict(job=key, exitcode=exitcode))
                    (ROOT / "STOP_REQUESTED").touch()
                else:
                    print(f"Complete {key}", flush=True)
            slots = WORKERS if (ROOT / "smoke.json").is_file() else 1
            while pending and not failed and len(active) < slots:
                key = pending.pop(0)
                log = (ROOT / f"{key}.log").open("xb")
                proc = subprocess.Popen([sys.executable, "-u", "-m", "scripts.dst_dynamic", "worker", key],
                                        stdout=log, stderr=subprocess.STDOUT, env=signals,
                                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                active[key] = proc, log
            if active:
                time.sleep(1)
    finally:
        if active:
            (ROOT / "STOP_REQUESTED").touch()
            for proc, log in active.values():
                proc.wait()
                log.close()
        records = {key: frozen.legacy.rows_read(ledger_path(key)) for key in seal["jobs"]}
        success = {key: mature.sha(output(key)) for key in seal["jobs"] if output(key).is_file()}
        attempted = sum(r["status"] == "started" for rr in records.values() for r in rr)
        completed = sum(r["status"] == "completed" for rr in records.values() for r in rr)
        finished = mature.now()
        write(ROOT / "completion.json", dict(source_sha=seal["source_sha"], attempted=attempted, completed=completed,
            failed=failed, started=start.isoformat(), finished=finished.isoformat(),
            wall_seconds=(finished - start).total_seconds(), successful_result_sha256=success,
            tail_seconds=sum(r.get("tail_seconds", 0) for rr in records.values() for r in rr),
            training_updates=dict(D=0, S=0, T=0)))
    require(not failed and len(success) == len(seal["jobs"])
            and attempted == completed == seal["physical_limit"], "Incomplete panel; logs retained and no retries")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("preflight", "run", "all", "report", "worker"))
    parser.add_argument("job", nargs="?")
    parser.add_argument("--publish-assets", action="store_true", help="Copy publication evidence into research/DST_DYNAMIC")
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    if args.phase == "worker":
        worker(args.job)
        return
    with run_lock(ROOT):
        if args.phase in ("preflight", "all"):
            preflight()
        if args.phase in ("run", "all"):
            supervise()
        if args.phase in ("report", "run", "all"):
            from scripts.dst_dynamic_report import report
            report(args.publish_assets)


if __name__ == "__main__":
    main()
