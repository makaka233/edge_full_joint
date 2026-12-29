"""Post-hoc REBUILD192 audit of nominal CPU service for still-unselected stages.

python -B -m research.REBUILD192.availability_audit --out availability_a

At prefix k exactly k non-STOP cells are immutable. For an uncovered row i
use the projected arrival rate d for its business and the CURRENT frame CPU
rates only. Eligible hosts fit i under RAM and disk after that prefix. Missing
pin masks and competing coverage are relaxed, so the set is an upper bound.
Rank v_j=current CPU_j / work_ij from largest to smallest. If m hosts share
invocations uniformly, each has nominal load d/m. Ignoring other work, the
largest sustainable mean rate at those hosts is m times their slowest rate.
The largest such value with m hosts is attained at the m fastest. Hence
F=max_m m*v_m. G=max_m m*v_(m+1) removes one fastest host. Both are 0 for
an empty set. The joint warning is b=v_1 < d <= F and G < d. It indicates a
nominal need for multiple sites and sensitivity to losing the strongest.
It does not mean that losing that site is legal or imminent, or that the
remaining sites are jointly feasible. Never undo a sampled prefix.

This is a fluid calculation at fixed instantaneous supply and unit mean job
size. It assumes uniform S and omits prior work, downstream release, transfer,
startup, future changes of demand and supply, dispatch noise and contention.
Neither F nor G bounds the actual number of completed requests under any S.
This is retrospective discrimination, not a proposed policy or causal saving.
No simulator, native replay, training, predictor execution or deployment search.
"""
import argparse
from collections import Counter
from hashlib import sha256
import io
import json
import math
import os
from pathlib import Path
import subprocess
import time

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from simulation.catalog192 import BUS, M, draw, key, provision, smooth

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/"runs/results/REBUILD192"
STEP, LIMIT = 8, 10_000
FIT = {
    "h6": ("singleton_a", "h6_joint", 897, 1240),
    "h7": ("h7_segment192", "h7_login", 49, 192),
    "h8": ("h8_segment192", "h8_balance", 49, 192),
}
EVAL = {0: (12, 12), 24: (12, 12), 36: (8, 336)}
MODEL = "h6_joint-1536-base"
SIGNALS = ("single", "sum_warning", "sum_short", "warning", "short")
RTOL, ATOL = 1.e-9, 1.e-7


def require(ok, why):
    if not ok:
        raise ValueError(why)


def digest(data):
    return sha256(data).hexdigest()


def primitive(value):
    return value.tolist() if isinstance(value, np.ndarray) else value.item()


def low_priority():
    if os.name == "nt":
        import ctypes
        lib = ctypes.WinDLL("kernel32", use_last_error=True)
        lib.GetCurrentProcess.restype = ctypes.c_void_p
        lib.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
        if not lib.SetPriorityClass(lib.GetCurrentProcess(), 0x4000):
            raise ctypes.WinError(ctypes.get_last_error())
        return "BELOW_NORMAL_PRIORITY_CLASS"
    os.nice(10)
    return "nice +10"


def read(path, sources, expected=None):
    raw = path.read_bytes()
    stamp = digest(raw)
    require(expected is None or stamp == expected, "input hash changed "+str(path))
    sources[path.relative_to(ROOT).as_posix()] = stamp
    return raw


def opening_cpu(s, steps):
    """Exact current CPU from independent named external streams, no demand or future labels."""
    nframes = STEP*(steps-1)+1
    def rng(purpose):
        return np.random.default_rng(key(s.split, s.index, purpose))
    centers = rng("geo").random((6, 2))
    sites = np.exp(-np.sum((s.xy[:, None]-centers[None])**2, axis=2)/.067)
    sites /= np.maximum(1.e-12, np.linalg.norm(sites, axis=1, keepdims=True))
    regional = smooth(rng("regional_supply"), nframes, (6,), 1.85)[::STEP]
    local = smooth(rng("cpu"), nframes, (s.n,), .07)[::STEP]
    cpu = .79+.19*np.tanh(.7*(regional@sites.T)+.75*local)
    return cpu*s.rates[:s.n]


def nominal(v):
    """Rows are independent, zeros represent missing hosts."""
    ordered = np.sort(v, axis=-1)[..., ::-1]
    ranks = np.arange(1, ordered.shape[-1]+1)
    best = ordered[..., 0]
    full = (ordered*ranks).max(-1)
    without = (ordered[..., 1:]*ranks[:-1]).max(-1, initial=0.)
    return best, full, without


def residual(s, seq):
    """Row k is a function of seq[:k] exclusively. Do not subtract any later choices."""
    stages, hosts = np.divmod(seq, s.n)
    use = np.zeros((len(seq)+1, s.n), dtype=np.int32)
    def left(budget):
        use[np.arange(1, len(seq)+1), hosts] = budget[stages]
        return budget[M:]-use.cumsum(0, dtype=np.int32)
    ram, disk = left(s.ram), left(s.disk)
    require((ram[-1] >= 0).all() and (disk[-1] >= 0).all(), "over budget")
    return ram, disk


def timeline(service, d):
    """Vectorized prefix-wise scores. No first-use index, costs, outcome or actual assignment."""
    best, full, without = nominal(service)
    total = service.sum(-1)
    threshold = d*(1.-RTOL)-ATOL
    single = best < threshold
    return dict(b=best, F=full, G=without, U=total, sites=(service > 0).sum(-1),
                single=single & (total >= threshold),
                sum_warning=single & (total >= threshold) & (total-best < threshold),
                sum_short=total < threshold,
                warning=single & (full >= threshold) & (without < threshold), short=full < threshold)


def snapshot(v, k):
    return dict(prefix=int(k), **{key_: float(v[key_][k]) for key_ in ("b", "F", "G", "U")},
                sites=int(v["sites"][k]))


def scan(s, seq, demand, current):
    """All stages, including prefixes immediately before first use. STOP excluded.

    Eligible sets can only shrink. Testing the final uncovered maximum b first
    is solely a computation shortcut. When b never drops below d, none of our
    five indicators can fire. Otherwise inspect every prefix until first use.
    The briefer timeline itself never changes any earlier indicator.
    """
    n = s.n
    require(seq.ndim == 1 and np.all((0 <= seq) & (seq < M*n)), "bad cell")
    ram, disk = residual(s, seq)
    first = np.full(M, len(seq), np.int32)
    np.minimum.at(first, seq//n, np.arange(len(seq)))
    require((first < len(seq)).all(), "missing stage")
    legal_upper = (ram[first] >= s.ram[:M, None]) & (disk[first] >= s.disk[:M, None])
    require(legal_upper[np.arange(M), seq[first] % n].all(), "chosen host outside relaxation")
    rates = current/s.work
    d = demand[BUS]
    last = timeline(rates*legal_upper, d)
    record = dict(d=d, first=first, **{"pre_"+k: last[k] for k in ("b", "F", "G", "U", "sites")})
    for k in SIGNALS:
        record[k] = np.full(M, -1, dtype=np.int32)
    record["warning_prefix_count"] = np.zeros(M, dtype=np.int32)
    warned = []
    for i in np.flatnonzero(last["b"] < d*(1.-RTOL)-ATOL):
        stop = int(first[i])+1
        fit = (ram[:stop] >= s.ram[i]) & (disk[:stop] >= s.disk[i])
        v = timeline(fit*rates[i], d[i])
        for k in SIGNALS:
            hits = np.flatnonzero(v[k])
            if len(hits):
                record[k][i] = hits[0]
        a = int(record["warning"][i])
        if a < 0:
            continue
        q = int(record["short"][i])
        length = int(v["warning"].sum())
        record["warning_prefix_count"][i] = length
        require((q < 0 or q > a) and length == (stop if q < 0 else q)-a, "warning interval mismatch")
        sites = np.flatnonzero(fit[a])
        values = rates[i, sites]
        warned.append(dict(stage=int(i), business=int(BUS[i]), d=float(d[i]), **snapshot(v, a),
                           sites_upper=sites.tolist(), service_rates=values.tolist(),
                           previous=snapshot(v, a-1) if a else None,
                           first_choice=int(first[i]), lead_to_selection=int(first[i])-a,
                           first_short=snapshot(v, q) if q >= 0 else None,
                           lead_to_short=q-a if q >= 0 else None, warning_prefixes=length))
    return record, warned


def fit_inputs(group, sources, origins):
    tag, run, lo, hi = FIT[group]
    base = BASE/tag
    summary = json.loads(read(base/"summary.json", sources))
    require(summary["options"] == dict(run=run, first=lo, through=hi, out=tag), "unexpected frozen window")
    stamps = json.loads(read(base/"sources.json", sources))
    require(stamps["simulation/catalog192.py"] == sources["simulation/catalog192.py"],
            "catalog differs from training")
    def records(name):
        return [json.loads(b) for b in read(base/name, sources, summary["artifact_sha256"][name]).splitlines()]
    episodes = records("episodes.jsonl")
    labels = {}
    for item in records("segments.jsonl"):
        labels.setdefault(item["id"], []).append(item)
    require(len(episodes) == (hi-lo+1)*4, "incomplete frozen inventory")
    origins[group] = dict(window=summary["options"], revision=summary["provenance"]["training_sha"],
                          request_count=summary["all"]["requests"], total=summary["all"]["total"],
                          hot=summary["all"]["controls"]["hot_entered_at_most_10000"]["all"])
    for j, row in enumerate(episodes):
        u, p, arm = lo+j//4, j//2 % 2, j % 2
        ix = key("fit", 192941, ("estate", u, p))
        name = f"{u}p{p}a{arm}"
        require((row["id"], row["system"], row["arm"], row["update"]) == (name, ix, arm, u), "wrong key")
        path = BASE/run/f"e{u:05d}_{ix}_{arm}.npz"
        require(stamps[path.relative_to(ROOT).as_posix()] == row["archive_sha256"], "unbound NPZ")
        yield dict(group=group, split="fit", ix=ix, name=name, steps=12, path=path, row=row,
                   expected=row["archive_sha256"], labels=labels.pop(name, []))
    require(not labels, "unmatched severe labels")


def dev_inputs(group, sources, origins):
    origins[group] = {}
    for first in ((36,) if group == "long" else (0, 24)):
        size, steps = EVAL[first]
        base = BASE/f"h6_dev_{first}_1536"
        meta, weights, report = (json.loads(read(base/(name+".json"), sources))
                                 for name in ("run", "sources", "summary"))
        require(meta["argv"][1:] == ["study192", "ensemble", "validate", "--run", base.name,
                "--source", "h6_joint", "--first", str(first), "--systems", str(size), "--steps", str(steps),
                "--workers", "2", "--at", "1536"] and meta["hashes"]["catalog192.py"] ==
                sources["simulation/catalog192.py"] and set(report["results"]) == set(weights) == {MODEL},
                "wrong dev source, mode, horizon or catalog")
        stats = report["results"][MODEL]
        origins[group][first] = dict(revision=meta["revision"], source=weights[MODEL], summary=stats)
        n, total, severe = 0, 0., 0
        for ix in range(first, first+size):
            ledger = json.loads(read(base/f"{ix}.json", sources))
            require(set(ledger) == {MODEL} and len(ledger[MODEL]) == 1, "wrong development variants")
            row, = ledger[MODEL]
            require((row["split"], row["index"], row["arm"], row["steps"], row["seed"], row["update"],
                     row["observations"]) == ("dev", ix, 0, steps, key("dev", ix, "eval"), None, 3072)
                    and 0 <= row["integration_error"] <= 1.e-7, "wrong development trajectory")
            n += row["requests"]
            total += row["total"]
            severe += int(row["backlog"] > LIMIT)
            yield dict(group=group, split="dev", ix=ix, name=str(ix), path=base/f"{ix}_{MODEL}_0.npz",
                       steps=steps, row=row, expected=None, labels=None)
        require((stats["cases"], stats["requests"], stats["severe"]) == (size, n, severe) and
                math.isclose(stats["delay"], total/n, rel_tol=1.e-12), "wrong evaluation summary")


def checked_tape(item, s, caps, sources):
    raw = read(item["path"], sources, item["expected"])
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        data = {k: z[k] for k in ("rates", "x", "count", "paths", "load", "frames", "exposure",
                                     "history", "measured", "offered")}
    r, t = item["row"], item["steps"]
    require(all(np.isfinite(v).all() for v in data.values()), "nonfinite NPZ")
    x, count, path = data["x"], data["count"], data["paths"]
    require(x.shape == (t, M, s.n) and x.any(-1).all() and (x <= 1).all() and (x >= 0).all()
            and (count == x.sum((1, 2))+1).all() and len(path) == count.sum()
            and (path[count.cumsum()-1] == M*s.n).all(), "invalid path or missing stage")
    seq = np.delete(path, count.cumsum()-1)
    coded = seq+np.repeat(np.arange(t)*M*s.n, count-1)
    require((seq >= 0).all() and (seq < M*s.n).all(), "invalid choice")
    np.testing.assert_array_equal(np.sort(coded), np.flatnonzero(x))
    f, h, rates = data["frames"], data["history"], data["rates"]
    require(f.shape == (t*STEP, 24) and f[-1, 23] == 0 and h.sum() == f[:, 1].sum() == r["requests"]
            and f[:, 4].max() == r.get("backlog", r.get("peak")) and f[-1, 20] == r["total"]
            and rates.shape == (t, 32, 8) and (rates >= 0).all(), "ledger or settlement mismatch")
    np.testing.assert_array_equal(h.sum((1, 2)), f[:, 0])
    np.testing.assert_array_equal(np.cumsum(f[:, 0]-f[:, 1]), f[:, 23])
    np.testing.assert_array_equal(f[:-1, 4], f[:-1, 23])
    np.testing.assert_allclose(data["exposure"].sum(1), f[:, 3].reshape(t, STEP).sum(1),
                               rtol=2.e-8, atol=1.e-7)
    np.testing.assert_allclose(f[:, 3].sum(), r["total"], rtol=2.e-8, atol=1.e-7)
    if item["split"] == "fit":
        require(digest(rates.tobytes()) == r["predictions"] and digest(h.tobytes()) == r["external"]["history"]
                and digest(data["offered"][:, 2].tobytes()) == r["external"]["capacities"], "frozen input drift")
    # Independent clock/rate check against the archived uniform dispatch model.
    weight = x*s.work/x.sum(-1, keepdims=True)
    expected = (rates.sum(1)[:, BUS, None]*weight).sum(1)/caps
    np.testing.assert_allclose(expected, data["load"][:, :s.n], atol=1.e-13, rtol=2.e-13)
    return data


def starts(frames):
    high = frames[:, 4] > LIMIT
    lo = np.flatnonzero(high & ~np.r_[False, high[:-1]])
    hi = np.flatnonzero(high & ~np.r_[high[1:], False])
    return [(int(a), int(b)) for a, b in zip(lo, hi, strict=True)]


def outcome(s, a, t, scan_rows, warnings):
    """Post-outcome label only, never an input to scan. Matches singleton_audit."""
    area = a["exposure"][t]
    j = int(area.argmax())
    category = "cpu" if j < s.n else "wire" if j < s.n+s.edges else (
        "radio" if j < len(area)-1 else "activation")
    meta = dict(resource=category, node=j, dominant_share=float(area[j]/area.sum()),
                stage=None, warned=bool(warnings), matched=False,
                resource_point=float(a["load"][t, j]) if category in ("cpu", "wire") else None,
                resource_measured=float(a["measured"][t, j]) if category in ("cpu", "wire") else None,
                entry_ratio=float(a["offered"][t, 0, j]/a["offered"][t, 2, j]) if j < len(area)-1 else None)
    if category != "cpu":
        return dict(**meta, reason="not_cpu")
    x = a["x"][t]
    realized = a["history"][t*STEP:(t+1)*STEP].sum((0, 1))/7200.
    ideal = x[:, j]*s.work[:, j]*realized[BUS]/x.sum(1)
    i = int(ideal.argmax())
    if ideal[i] <= 0:
        return dict(**meta, reason="no_current_cpu_contributor")
    first = int(scan_rows["first"][i])
    seq_len = int(a["count"][t])-1
    alert = next((w for w in warnings if w["stage"] == i), None)
    d = float(scan_rows["d"][i])
    pre = {k[4:]: float(column[i]) for k, column in scan_rows.items() if k.startswith("pre_")}
    chosen = np.flatnonzero(x[i])
    if alert:
        reason = "matched"
    elif pre["b"] >= d*(1.-RTOL)-ATOL:
        reason = "one_site_still_nominally_sufficient"
    elif pre["F"] < d*(1.-RTOL)-ATOL:
        reason = "short_before_warning"
    else:
        reason = "noncritical_until_covered"
    meta.update(reason=reason, stage=i, business=int(BUS[i]), matched=alert is not None,
                stage_share=float(ideal[i]/ideal.sum()), d=d, observed_rate=float(realized[BUS[i]]),
                before_choice=pre, first_choice=first, later_cells=seq_len-first-1,
                chosen_hosts=chosen.tolist(), copies=len(chosen), last_singleton=first == seq_len-1,
                warning=alert, prior_backlog=int(a["frames"][t*STEP-1, 4]) if t else 0)
    return meta


def check_label(v, after, area):
    """An all-zero argmax in the old detail function is not a stage attribution."""
    undefined = (v["resource"] == "cpu" and v["detail"]["stage_share"] is None)
    if undefined:
        require(v["stage"] == 0 and after["reason"] == "no_current_cpu_contributor",
                "unexplained undefined stage")
    expected = None if undefined else v["stage"]
    require((expected, v["resource"], v["resource_id"]) ==
            (after["stage"], after["resource"], after["node"])
            and math.isclose(v["area"], area, rel_tol=1.e-12),
            "frozen dominant resource or area mismatch")
    return bool(undefined)


def episode(item, s, caps, sources):
    a = checked_tape(item, s, caps, sources)
    f = a["frames"]
    labels = item["labels"]
    segments = starts(f)
    if labels is not None:
        require([(v["start"], v["end"]) for v in labels] == segments, "frozen onset mismatch")
    steps, onsets, matrix = [], [], []
    above_before = False
    paths = np.split(a["paths"], a["count"].cumsum()[:-1])
    for t, actions in enumerate(paths):
        rows, alarms = scan(s, actions[:-1], a["rates"][t].sum(0), caps[t])
        matrix.append(rows)
        frames = f[STEP*t:STEP*(t+1)]
        peak = int(frames[:, 4].max())
        entry = int(f[t*STEP-1, 4]) if t else 0
        info = dict(group=item["group"], episode=item["name"], system=item["ix"], t=t,
                    entry=entry, peak=peak, before_first=not above_before, severe=peak > LIMIT,
                    requests=int(frames[:, 0].sum()), area=float(frames[:, 3].sum()),
                    cells=len(actions)-1, uncovered_prefix_count=int((rows["first"]+1).sum()),
                    signals={k: int((v >= 0).sum()) for k, v in rows.items() if k in SIGNALS},
                    alarms=alarms, warned=bool(alarms), matched=False)
        above_before |= info["severe"]
        if info["severe"]:
            after = outcome(s, a, t, rows, alarms)
            info.update(matched=after["matched"], outcome=after)
            for ordinal, (start, end) in enumerate(segments):
                if start//STEP != t:
                    continue
                area = float(f[start:end+1, 3].sum())
                undefined = labels is not None and check_label(labels[ordinal], after, area)
                onsets.append(dict(group=item["group"], episode=item["name"], system=item["ix"],
                                   t=t, start=start, end=end, peak=int(f[start:end+1, 4].max()),
                                   area=area, undefined_frozen_stage=undefined,
                                   warning_rows=[w["stage"] for w in alarms], **after))
        steps.append(info)
    return steps, onsets, {k: np.stack([row[k] for row in matrix]) for k in matrix[0]}


def quantiles(values):
    return dict(n=len(values), min_q25_median_q75_max=np.quantile(values, [0, .25, .5, .75, 1]).tolist()
                if values else None)


def alarms_summary(steps):
    positives = sum(r["severe"] for r in steps)
    results = {}
    for kind in SIGNALS:
        marked = [r for r in steps if r["signals"][kind]]
        hit = sum(r["severe"] for r in marked)
        fp = len(marked)-hit
        results[kind] = dict(steps=len(marked), true_positive=hit, false_positive=fp,
                             missed=positives-hit, true_negative=len(steps)-positives-fp,
                             precision=hit/len(marked) if marked else None,
                             recall=hit/positives if positives else None,
                             false_positive_rate=fp/(len(steps)-positives) if len(steps) > positives else None)
    hits = [r["outcome"]["warning"] for r in steps if r["matched"]]
    false = [r for r in steps if r["warned"] and not r["severe"]]
    warnings = [v for r in steps for v in r["alarms"]]
    details = dict(matched=len(hits), warned_rows=len(warnings),
                   warning_prefixes=sum(w["warning_prefixes"] for w in warnings),
                   nonevent_peaks=quantiles([r["peak"] for r in false]),
                   nonevent_peak_le20=sum(r["peak"] <= 20 for r in false),
                   missing_reasons=dict(Counter(r["outcome"]["reason"] for r in steps
                                                if r["severe"] and not r["matched"])))
    for k in ("lead_to_short", "lead_to_selection", "sites", "prefix"):
        values = [w[k] for w in hits if w[k] is not None]
        details[k] = dict(**quantiles(values), ge5=sum(v >= 5 for v in values),
                          ge10=sum(v >= 10 for v in values))
    return dict(steps=len(steps), severe=positives, stage_prefixes=sum(r["uncovered_prefix_count"] for r in steps),
                signals=results, matching=details)


def summarize(steps, onsets):
    warm = [r for r in steps if r["t"]]
    entry = [r for r in warm if r["entry"] <= LIMIT]
    def event_summary(group):
        return dict(segments=len(group), systems=len({r["system"] for r in group}),
                    area=math.fsum(r["area"] for r in group))
    return dict(episodes=len({r["episode"] for r in steps}), steps=len(steps),
                requests=sum(r["requests"] for r in steps), area=math.fsum(r["area"] for r in steps),
                cold=alarms_summary([r for r in steps if not r["t"]]), hot=alarms_summary(warm),
                hot_through_first=alarms_summary([r for r in warm if r["before_first"]]),
                hot_entered_at_most_10000=alarms_summary(entry),
                segments=event_summary(onsets), matched=event_summary([r for r in onsets if r["matched"]]),
                no_warning=event_summary([r for r in onsets if not r["warned"]]),
                warned_other_row=event_summary([r for r in onsets if r["warned"] and not r["matched"]]))


NOTES = [
    "One record per deployment. Zero-based t, system, stage and host. t=0 alone is cold.",
    "Primary denominator: all t>0 with the immediately preceding 900 s boundary <=10000 unfinished.",
    "True positive means at least one warning at any still-uncovered row and a frame-end peak >10000",
    "in the same deployment. It does not require matching the dominant row. Matching is separate.",
    "Alarms may be followed by mitigating choices. A false positive is an observed non-crossing only.",
    "For each row, k is the number of immutable non-STOP choices already made. 'first' is k just",
    "before the first copy. Prefix k=0 and the prefix just before selection are included.",
    "row_state.npz arrays [record, stage] follow steps.jsonl exactly. d is the archived prediction",
    "summed across APs. pre_* stores the value just before that stage's first selection.",
    "sites counts hosts in a RAM/disk relaxation, not guaranteed legal choices. U is their total",
    "current individual service rates, b the largest, F the optimal uniform nominal service and",
    "G the corresponding F after losing one fastest host. Demand threshold q=d*(1-1e-9)-1e-7.",
    "Indicator columns hold first k or -1 if absent. single: b<q<=U. sum_warning: single and U-b<q.",
    "sum_short: U<q. warning: b<q<=F and G<q. short: F<q. Only warning is the primary diagnostic.",
    "lead_to_selection counts intervening cells. lead_to_short is the number of further actual",
    "choices until F<q for the same unselected row. Null if the row was covered first.",
    "An irreversible loss may already have occurred under real pins or load. No rollback is assumed.",
    "For both arms each trajectory counts once. No claim of independent trials or holdout performance.",
    "Match labels use the largest-area individual resource in the onset deployment. For a CPU only,",
    "the largest row contributor uses realized step counts with unit mean work and uniform assignment.",
    "A prior all-zero argmax with null stage share is flagged undefined_frozen_stage. It has no current",
    "CPU contributor to match. The episode, resource, observed backlog and whole segment area are retained.",
    "Outcome data, logged physical costs and later choices never enter an earlier decision score.",
    "A segment is consecutive 900 s frames ending above 10000. Its area includes final settlement",
    "when the final frame is part of the segment. This association does not quantify avoidable loss.",
    "Multiple onsets in one deployment are separate segments but count once in the step denominator.",
    "Training manifests and NPZ hashes are bound to the frozen singleton audits. Evaluation uses",
    "the archived rates and checks common declared weight SHA and physical load, without loading a model.",
    "H7/H8 windows are early updates 49-192, H6 is 897-1240. Direct causal contrasts are unsupported.",
]


def audit():
    sources, origins, report = {}, {}, {}
    for p in (Path(__file__).resolve(), ROOT/"simulation/catalog192.py"):
        read(p, sources)
    steps, onsets, arrays = [], [], []
    for group in (*FIT, "day", "long"):
        inputs = fit_inputs(group, sources, origins) if group in FIT else dev_inputs(group, sources, origins)
        i0, j0 = len(steps), len(onsets)
        last = None
        for item in inputs:
            signature = (item["split"], item["ix"], item["steps"])
            if signature != last:
                s = provision(draw(signature[0], signature[1]))
                caps = opening_cpu(s, signature[2])
                last = signature
            batch, pieces, state = episode(item, s, caps, sources)
            for r in batch:
                r["record"] = len(steps)
                steps.append(r)
            onsets.extend(pieces)
            arrays.append(state)
        stats = summarize(steps[i0:], onsets[j0:])
        if group in FIT:
            origin = origins[group]
            observed = stats["hot_entered_at_most_10000"]
            require(stats["requests"] == origin["request_count"]
                    and math.isclose(stats["area"], origin["total"], rel_tol=2.e-8)
                    and (observed["steps"], observed["severe"]) ==
                    (origin["hot"]["steps"], origin["hot"]["above_10000"]), "denominator mismatch")
        report[group] = stats
        print(group, stats["steps"], "steps", stats["segments"]["segments"], "segments", flush=True)
    require(len({d["source"] for g in ("day", "long") for d in origins[g].values()}) == 1,
            "different H6 evaluation checkpoints")
    return sources, origins, report, steps, onsets, arrays


def main():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--out", required=True)
    args = cli.parse_args()
    dest = BASE/args.out
    require(args.out.isidentifier() and not dest.exists() and Path.cwd() == ROOT, "fresh output at project root")
    priority = low_priority()
    start = time.perf_counter()
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    sources, origins, report, steps, onsets, arrays = audit()
    misses = [r for r in onsets if r["group"] in ("day", "long") and not r["matched"]]
    evidence = {}
    dest.mkdir()
    for name, records in (("steps", steps), ("segments", onsets), ("evaluation_misses", misses)):
        target = dest/(name+".jsonl")
        with target.open("x", encoding="utf8") as f:
            for record in records:
                print(json.dumps(record, allow_nan=False, default=primitive), file=f)
        evidence[target.name] = digest(target.read_bytes())
    target = dest/"row_state.npz"
    np.savez_compressed(target, **{name: np.concatenate([a[name] for a in arrays]) for name in arrays[0]})
    evidence[target.name] = digest(target.read_bytes())
    payload = dict(groups=report, revision=revision, priority=priority, notes=NOTES, inputs=origins,
                   artifacts=evidence, misses=misses, seconds=time.perf_counter()-start)
    for name, data in (("sources", sources), ("summary", payload)):
        with (dest/(name+".json")).open("x", encoding="utf8") as f:
            json.dump(data, f, indent=2, allow_nan=False, default=primitive)


if __name__ == "__main__":
    main()
