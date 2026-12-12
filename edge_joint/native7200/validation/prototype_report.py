"""Recompute paired City D contrasts from the sealed, publishable first-pass evidence."""
import csv
import json
from math import isclose
from pathlib import Path

import numpy as np

from ..configuration import digest
from ..paths import RESULTS
from .city_verify import _charges
from .environment_b import dump, table
from .environment_b_pair import require
from .prototype_profile import ROUND

CASES = ((9, 20261221), (12, 20261222))
HARDWARE = (2026122301, 2026122302)
ARMS = ("scalar", "keep", "split5", "uneven", "pinned", "exchange", "back", "early")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def check_files(folder, files, required):
    require(set(required) <= files.keys(), "Missing seals")
    omitted = 0
    for name, expected in files.items():
        path = (folder/name).resolve()
        require(path.is_relative_to(folder.resolve()), "Invalid evidence path")
        if path.suffix in (".npy", ".chk") and not path.exists():
            omitted += 1
        else:
            require(path.is_file() and digest(path) == expected, f"Changed evidence {name}")
    return omitted


def actions(plans, base, decision):
    whole = base["whole5"]["matrix"]
    expected = {name: [base[name]["matrix"] if name in base else whole]*12 for name in plans}
    if decision:
        new = decision["new"]
        require(decision["old"] == whole and new != whole and decision["applied_after"] == 5
                and decision["restore_after"] == 9, "Unexpected action boundary")
        expected["exchange"][5:] = [new]*7
        expected["back"][5:9] = [new]*4
        expected["early"] = [new]*12
    require(plans == expected, "Different executed plan")


def check_one(rows, codes, hw, totals, tape):
    plan = np.asarray([np.unpackbits(np.frombuffer(bytes.fromhex(code), dtype="u1"))
                       for code in codes], dtype=bool).reshape(12, 28, 32)
    holding, switch, flips = _charges(plan, hw)
    require(len(rows) == 12, "Incomplete trajectory")
    for i, row in enumerate(rows):
        require(row["gs"] == i+1 and row["arrived"] == tape[i]["count"]
                and row["completed"]+row["timeouts"] == row["arrived"]
                and row["changed_bits"] == flips[i]
                and row["replicas"] == plan[i].sum(), "Window or action mismatch")
        for field, value in (("holding", holding[i]), ("switch", switch[i]),
                             ("reward_raw", -.01*row["penalized_ms"]-holding[i]-switch[i])):
            require(isclose(row[field], value, rel_tol=0, abs_tol=1e-10), "Wrong "+field)
    avg = sum(r["arrived"]*r["penalized_ms"] for r in rows)/totals["arrived"]
    require(sum(r["arrived"] for r in rows) == totals["arrived"]
            and sum(r["timeouts"] for r in rows) == totals["timeouts"]
            and totals["pending_target"] == 0 and np.count_nonzero(flips) == totals["changes"]
            and isclose(avg, totals["penalized_ms"], rel_tol=0, abs_tol=1e-8)
            and isclose(sum(r["reward_raw"] for r in rows), totals["reward"], rel_tol=0, abs_tol=1e-9),
            "Bad full-day totals")


def load_group(src, label, day, key):
    root = src/str(label)
    group = root/str(key)
    scalar = label == "scalar"
    replay = label == HARDWARE[0] and key == CASES[0][1]
    arms = {"scalar"} if scalar else set(ARMS[1:]) | ({"replay"} if replay else set())
    seals = read(group/"hashes.json")
    needed = {"verified.json", "plans.json", "input.json", "periods.csv", "execution.json",
              "summary.csv", "sources.csv", "cpu_ledger.csv", *[name+".jsonl" for name in arms]}
    if not scalar:
        needed.update(("decision.json", "boundaries.json"))
    omitted = check_files(group, seals, needed)
    inputs = read(group/"input.json")
    execution = read(group/"execution.json")
    checked = read(group/"verified.json")
    plans = read(group/"plans.json")
    tape = inputs["records"]
    count = sum(r["count"] for r in tape[:12])
    shared = 0 if scalar else 2*sum(r["count"] for r in tape[:5])
    require(inputs["day_offset"] == day and inputs["key"] == key and checked["status"] == "PASS"
            and checked["request_sha256"] == inputs["abi_sha256"] == execution["fingerprint"]
            and count == checked["target_requests"] == execution["unique"]
            and execution["requests"] == len(arms)*count-shared
            and execution["gs"] == len(arms)*12-(0 if scalar else 10)
            and arms == set(plans) == set(checked["arms"]) == set(execution["arms"]),
            "Invalid group receipt")
    decision = None if scalar else read(group/"decision.json")
    actions(plans, read(root/"controls.json"), decision)
    hw = read(root/"scenario.json")["hardware"]
    with (group/"periods.csv").open(encoding="utf8", newline="") as f:
        data = [{k: v if k in ("terminal_sha256", "arm") else json.loads(v) for k,v in row.items()}
                for row in csv.DictReader(f)]
    require(len(data) == len(arms)*12, "Unexpected GS count")
    rows = {name: [row for row in data if row["arm"] == name] for name in arms}
    totals = checked["arms"]
    for name in arms:
        check_one(rows[name], plans[name], hw, totals[name], tape)
    if replay:
        require(totals["replay"] == totals["keep"], "Non-identical checkpoint replay")
    return inputs, execution, totals, rows, omitted


def difference(trial, control):
    saved = control["penalized_ms"]-trial["penalized_ms"]
    p99 = control["p99_completed_ms"]-trial["p99_completed_ms"]
    delta = trial["reward"]-control["reward"]
    lost = trial["timeouts"]-control["timeouts"]
    ok = delta > 0 and saved > 0 and p99 >= 0 and lost <= 0
    return dict(delta_reward=delta, saved_ms=saved, p99_saved_ms=p99, extra_timeouts=lost,
                delta_holding=trial["holding"]-control["holding"],
                delta_switch=trial["switch"]-control["switch"], net_ms_per_gs=100*delta/12,
                positive=ok, positive_and_10ms=ok and 100*delta/12 >= 10)


def service_rows(group, folder, arm, total, batch, hw):
    """Optional decomposition from local traces, after digest verification."""
    end = np.load(folder/f"{arm}_terminal.npy", mmap_mode="r")[:len(batch)]
    nodes = np.load(folder/f"{arm}_hosts.npy", mmap_mode="r")[:len(batch)]
    delay = np.where(end < 0, 11500., 1000*(end-batch["t"]))
    sid = batch["service"]
    n = np.bincount(sid, minlength=10)
    loss = np.bincount(sid[end < 0], minlength=10)
    ms = np.bincount(sid, delay, minlength=10)
    hop = (nodes[:,1:] != nodes[:,:-1]) & (nodes[:,1:] > 0)
    moved = np.bincount(sid[hop.any(axis=1)], minlength=10)
    require(len(batch) == total["arrived"] and loss.sum() == total["timeouts"]
            and isclose(ms.sum()/len(batch), total["penalized_ms"], abs_tol=1.e-7, rel_tol=0),
            "Service time mismatch")
    return [dict(**group, arm=arm, service=i, stages="-".join(map(str,chain)), requests=n[i],
                 timeouts=loss[i], across_hosts=moved[i], penalized_ms=ms[i]/n[i] if n[i] else None,
                 contribution_ms=ms[i]/len(batch)) for i,chain in enumerate(hw["services"])]


def hardware_rows(root, h):
    hw = read(root/"scenario.json")["hardware"]
    plan = read(root/"controls.json")["whole5"]["matrix"]
    deployed = np.unpackbits(np.frombuffer(bytes.fromhex(plan), dtype="u1")).reshape(28,32)
    cpu = np.array(hw["cpu_CU_s"])
    rows = []
    for k,work in enumerate(hw["work_by_host_CU"]):
        effective = cpu*hw["work_CU"][k]/np.asarray(work)
        require(isclose(sum(cpu),sum(effective),rel_tol=1.e-12), "Throughput drift")
        faster = cpu[:,None] > cpu[None,:]
        reversals = faster & (effective[:,None] < effective[None,:])
        rows.append(dict(hardware=h, stage=k, nominal_CU=hw["work_CU"][k],
                         multiplier_min=min(effective/cpu), multiplier_max=max(effective/cpu),
                         strictly_reversed_pairs=int(reversals.sum()),
                         all_nodes_CU_s=sum(effective), deployed_nominal_CU_s=deployed[k]@cpu,
                         deployed_effective_CU_s=deployed[k]@effective))
    return rows



def review(src: Path, out: Path):
    from .prototype_figures import plot

    require(out.parent == (RESULTS/ROUND).resolve(), "Use a fresh review folder")
    receipt = read(src/"receipt.json")
    folders = ("scalar", *HARDWARE)
    needed = {"identity.json", "scheduler.json"}
    for h in folders:
        needed.update(f"{h}/{name}.json" for name in ("controls", "scenario", "build/receipt"))
        if h != "scalar":
            needed.add(f"{h}/build/checks.json")
        needed.update(f"{h}/{key}/hashes.json" for _,key in CASES)
    check_files(src, receipt["hashes"], needed)
    require(read(src/"identity.json")["commit"] == receipt["commit"]
            and read(src/"scheduler.json")["updates"] == receipt["updates"] == 0, "Run identity")
    raw, daily, pairs, timing, balance = [], [], [], [], []
    services = []
    hardware = [row for h in HARDWARE for row in hardware_rows(src/str(h), h)]
    omitted = gs = requests = distinct = 0
    for day,key in CASES:
        for h in folders:
            data, count, totals, rows, skipped = load_group(src, h, day, key)
            omitted += skipped
            gs += count["gs"]
            requests += count["requests"]
            if h == "scalar":
                original, control, series = data, totals["scalar"], rows["scalar"]
                distinct += count["unique"]
                continue
            require(original == data, "Unpaired external input")
            totals["scalar"], rows["scalar"] = control, series
            group = dict(day=day,key=key,hardware=h)
            folder = src/str(h)/str(key)
            hw = read(folder.parent/"scenario.json")["hardware"]
            if not omitted:
                batch = np.load(folder/"requests.npy", mmap_mode="r")[:count["unique"]]
            for arm in ARMS:
                t = totals[arm]
                if not omitted:
                    path = folder if arm != "scalar" else src/"scalar"/str(key)
                    services.extend(service_rows(group, path, arm, t, batch, hw))
                by_gs = rows[arm]
                raw.extend(dict(**group, **r) for r in by_gs)
                daily.append(dict(**group, arm=arm, request_sha256=count["fingerprint"],
                                  **{k:v for k,v in t.items() if k not in ("cpu","per_period_ms")},
                                  peak_cpu=max(r["cpu_peak_util"] for r in by_gs),
                                  peak_wired=max(r["wired_peak_util"] for r in by_gs),
                                  **t["cpu"]))
                if arm != "keep":
                    pairs.append(dict(**group, test=arm, reference="keep", **difference(t, totals["keep"])))
            best = max(("keep","early","uneven","split5"), key=lambda a: totals[a]["reward"])
            for arm in ("exchange", "back"):
                for reference in dict.fromkeys(("keep","early",best)):
                    timing.append(dict(**group, test=arm, reference=reference, best_static=best,
                                       **difference(totals[arm], totals[reference])))
                    net = 0.
                    for r,b in zip(rows[arm],rows[reference],strict=True):
                        net += r["reward_raw"]-b["reward_raw"]
                        balance.append(dict(**group, test=arm, reference=reference, gs=r["gs"],
                                            saved_ms=b["penalized_ms"]-r["penalized_ms"],
                                            delta_switch=r["switch"]-b["switch"], cumulative_delta_reward=net))
    require(gs == receipt["physical_gs"] == 332 and requests == receipt["physical_requests"]
            and distinct == receipt["distinct_target_requests"], "Budget mismatch")
    out.mkdir(exist_ok=False,parents=True)
    table(out/"hardware.csv",hardware)
    if not omitted:
        table(out/"services.csv",services)
    for filename, records in (("daily",daily),("windows",raw),("contrasts",pairs),
                              ("timing",timing),("payback",balance)):
        table(out/(filename+".csv"),records)
    plot(out, raw, pairs)
    dump(out/"review.json",dict(
        simulation_commit=receipt["commit"],receipt_sha256=digest(src/"receipt.json"),
        analysis_sha256=digest(Path(__file__)),physical_gs=gs,physical_requests=requests,
        distinct_target_requests=distinct,missing_large_files=omitted,
        reference="keep",positive={arm:sum(r["positive"] for r in pairs if r["test"]==arm)
                                   for arm in ARMS if arm != "keep"},
        plots_and_tables={f.name:digest(f) for f in sorted(out.iterdir())}))
    print("REVIEWED",gs,requests,distinct,"omitted local trace files",omitted)
