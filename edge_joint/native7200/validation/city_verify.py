"""Read-only replay of a city group's request, action, charge and terminal ledgers."""
import csv
from hashlib import sha256
import json
import math

import numpy as np

from .environment_b import dump, table
from .environment_b_build import routes
from .environment_b_pair import H, ROW, require
from .environment_b_transfer_audit import decompose


PARTS = ("cpu", "wireless", "access", "inter", "penalty")


def _mmap(path):
    return np.load(path, mmap_mode="r", allow_pickle=False)


def _match(actual, expected, where):
    for k, v in expected.items():
        got = actual[k]
        if v is None:
            ok = got in (None, "")
        elif isinstance(v, str):
            ok = got == v
        else:
            tol = 0 if isinstance(v, int) else 1.e-7
            ok = math.isclose(float(got), v, abs_tol=tol, rel_tol=0)
        require(ok, f"{where}: {k} recorded {got}, recomputed {v}")


def _metrics(delay):
    """Input is completion time in seconds or -1 on timeout. Quantile owns its buffer."""
    done = delay[delay >= 0]
    lost = len(delay) - len(done)
    seconds = float(done.sum())
    return dict(arrived=len(delay), completed=len(done), timeouts=lost,
                completed_ms=seconds*1000/len(done) if len(done) else None,
                p99_completed_ms=float(np.quantile(done, .99, overwrite_input=True))*1000 if len(done) else None,
                penalized_ms=(seconds+11.5*lost)*1000/len(delay) if len(delay) else None)


def _check_input(batch, info):
    require(batch.ndim == 1 and batch.dtype == ROW and
            sha256(batch).hexdigest() == info["abi_sha256"], "Request identity")
    n = len(info["records"])-1
    cursor = 0
    spans = []
    external = sha256()
    for i, r in enumerate(info["records"]):
        size = r["count"]
        require(r["first"] == cursor and r["gs"] == i+1 and r["tail"] == (i == n)
                and size >= (i < n), "Noncontiguous request ledger")
        sl = slice(cursor, cursor+size)
        b = batch[sl]
        stop = i*H+(H if i < n else 1.50001)
        require(np.array_equal(b["id"], np.arange(cursor, cursor+size)) and
                (np.diff(b["t"]) >= 0).all() and (b["t"] >= i*H).all() and
                (b["t"] < stop).all() and ((0 <= b["ap"]) & (b["ap"] < 32)).all() and
                ((0 <= b["service"]) & (b["service"] < 10)).all(), "Invalid request")
        original = np.empty(size, dtype=[("seconds", "<f8"), ("uid", "<i8"),
                                         ("ap", "u1"), ("service", "u1")])
        original["seconds"] = b["t"] + info["day_offset"]*86400
        for field in ("uid", "ap", "service"):
            original[field] = b[field]
        require(sha256(original).hexdigest() == r["sha256"], f"External fingerprint GS {i+1}")
        external.update(original)
        spans.append(sl)
        cursor += size
    require(cursor == len(batch) and n > 0, "Incomplete tape")
    if "external_sha256" in info:
        require(external.hexdigest() == info["external_sha256"], "External tape fingerprint")
    return spans


def _charges(plan, hw):
    require(plan.dtype == bool and plan.shape[1:] == (28, 32) and
            plan.any(axis=2).all(), "Invalid matrix or stage coverage")
    normalized = np.zeros((28, 32))
    for resource in ("ram_GiB", "ssd_GiB"):
        size = np.asarray(hw["stage_"+resource])
        capacity = np.asarray(hw[resource])
        require((size @ plan <= capacity).all(), "Exceeded "+resource)
        normalized += size[:, None] / capacity[None, :]
    price = normalized * (2/32)
    previous = np.concatenate((plan[:1], plan[:-1]))
    holding = (plan * price).sum((1, 2)) * .08
    switch = (((plan & ~previous) + .25*(previous & ~plan))*price).sum((1, 2)) * .04
    return holding, switch, (plan != previous).sum((1, 2))


def _breakdown(b, tick, node, end, hw, net, plan):
    require((node <= 32).all() and np.isfinite(tick).all() and (tick >= 0).all(),
            "Invalid dispatch log")
    parts = decompose(b, tick, node, end, hw, net)
    # The engine drains events at t <= boundary before installing the next matrix.
    head = np.array([chain[0] for chain in hw["services"]])[b["service"]]
    for j in range(3):
        used = node[:, j] > 0
        when = tick[used, j, 0]
        period = np.searchsorted(np.arange(1, len(plan))*H, when, side="left")
        require(plan[period, head[used]+j, node[used, j]-1].all(), "Ineligible dispatch")
    return np.column_stack([parts[k] for k in PARTS])


def _arm(folder, batch, spans, hw, name, plan, summary):
    n, count = len(spans)-1, spans[-1].start
    logs = [json.loads(line) for line in (folder/f"{name}.jsonl").read_text().splitlines()]
    require(len(logs) == len(plan) == n and plan.ndim == 3, "Missing period or action")
    holding, switch, flips = _charges(plan, hw)
    ends = _mmap(folder/f"{name}_terminal.npy")
    require(ends.shape == batch.shape and ends.dtype == np.float64, "Wrong terminal shape")
    paths = [folder/f"{name}_{part}.npy" for part in ("ticks", "hosts")]
    traced = paths[0].exists()
    require(traced == paths[1].exists(), "Incomplete stage traces")
    if traced:
        ticks, hosts = map(_mmap, paths)
        require(ticks.shape == (len(batch), 3, 2) and hosts.shape == (len(batch), 3)
                and hosts.dtype == np.uint8, "Stage trace shape")
        net = routes(hw)
    by_period = []
    by_source = np.zeros((2, len(PARTS)))
    delay = np.empty(count)
    reward = 0.
    for p, (sl, row) in enumerate(zip(spans, logs)):
        b, end = batch[sl], ends[sl]
        duration = abs(end)-b["t"]
        require((end != 0).all() and (duration >= 0).all() and (duration <= 1.50000001).all()
                and np.allclose(duration[end < 0], 1.5, atol=1.e-8, rtol=0), "Terminal clock")
        delay[sl] = np.where(end < 0, -1., duration)
        metrics = _metrics(delay[sl])
        # No request can cross two boundaries (deadline is much shorter than H).
        active = int(np.count_nonzero(abs(end) > (p+1)*H))
        raw = -.01*metrics["penalized_ms"]-holding[p]-switch[p]
        reward += raw
        _match(row, dict(**metrics, gs=p+1, arm=name, terminal_sha256=sha256(end).hexdigest(),
                         replicas=int(plan[p].sum()), changed_bits=int(flips[p]), active=active,
                         reward_raw=raw, holding=holding[p], switch=switch[p]), f"{name} GS {p+1}")
        if traced:
            parts = _breakdown(b, ticks[sl], hosts[sl], end, hw, net, plan)
            fixed = b["uid"] < 0
            by_source[0] += parts[~fixed].sum(0)
            by_source[1] += parts[fixed].sum(0)
            by_period.append(dict(gs=p+1, **dict(zip(PARTS, parts.mean(0).tolist()))))
    tail = ends[count:]
    finished = tail != 0
    elapsed = abs(tail[finished])-batch["t"][count:][finished]
    require((elapsed >= 0).all() and (elapsed <= 1.50000001).all() and
            (abs(tail) <= n*H+1.50001).all() and
            np.allclose(elapsed[tail[finished] < 0], 1.5, atol=1.e-8, rtol=0), "Tail clock")
    totals = dict(**_metrics(delay), gs=n, holding=float(holding.sum()), switch=float(switch.sum()),
                  total_cost=float(holding.sum()+switch.sum()), changes=int(np.count_nonzero(flips)),
                  reward=float(reward), end_active=active, tail_active=int((~finished).sum()),
                  pending_target=0, dispatches=sum(r["stage_dispatches"] for r in logs))
    _match(summary, totals, name)
    sources = []
    payload = np.array([[sum(hw["work_CU"][j] for j in chain), hw["input_Mbit"][chain[0]],
                         sum(hw["input_Mbit"][j] for j in chain[1:])] for chain in hw["services"]])
    fixed = batch["uid"][:count] < 0
    for i, label in enumerate(("mobile", "fixed")):
        mask = fixed if i else ~fixed
        metrics = _metrics(delay[mask])
        counts = np.bincount(batch["service"][:count][mask], minlength=len(payload))
        cu, first, inter = (counts @ payload).tolist()
        means = dict.fromkeys([k+"_ms" for k in PARTS]+["network_ms"])
        if traced and metrics["arrived"]:
            avg = by_source[i]/metrics["arrived"]
            means.update(zip((k+"_ms" for k in PARTS), avg.tolist()))
            means["network_ms"] = float(avg[1:4].sum())
            _match(metrics, {"penalized_ms": float(avg.sum())}, f"{name} {label}")
        sources.append(dict(arm=name, source=label, **metrics, work_CU=cu, input_Mbit=first,
                            inter_Mbit=inter, **means))
    totals.update(layout_sha256=sha256(np.ascontiguousarray(plan)).hexdigest(),
                  per_period_ms=by_period, traced=traced)
    return totals, sources


def verify(folder, hw, plans):
    """Validate one matched group. Write only new, small derived evidence files."""
    batch = _mmap(folder/"requests.npy")
    info = json.loads((folder/"input.json").read_text(encoding="utf8"))
    spans = _check_input(batch, info)
    with (folder/"summary.csv").open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    require(plans and len(rows) == len(plans) and {r["arm"] for r in rows} == set(plans)
            and all(r["request_sha256"] == info["abi_sha256"] for r in rows), "Unpaired summaries")
    arms, sources = {}, []
    for row in rows:
        name = row["arm"]
        arms[name], split = _arm(folder, batch, spans, hw, name, plans[name], row)
        sources.extend(split)
    receipt = dict(status="PASS", request_sha256=info["abi_sha256"], arms=arms,
                   target_requests=spans[-1].start, tail_requests=spans[-1].stop-spans[-1].start)
    table(folder/"sources.csv", sources)
    dump(folder/"verified.json", receipt)
    return receipt
