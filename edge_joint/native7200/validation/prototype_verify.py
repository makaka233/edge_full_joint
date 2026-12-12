"""Independent per-host CPU ledger for frozen City D traces. No native calls."""
import csv
from hashlib import sha256
import json

import numpy as np

from .city_verify import _arm, _check_input, _mmap
from .environment_b import dump, table
from .environment_b_pair import H, require


def _busy(host, start, finish):
    """Union of CPU residence intervals, in seconds, separately on each host."""
    order = np.lexsort((start, host))
    offsets = np.searchsorted(host[order], np.arange(33))
    busy = np.zeros(32)
    for i, (a, b) in enumerate(zip(offsets, offsets[1:])):
        if b > a:
            ix = order[a:b]
            last = np.maximum.accumulate(finish[ix])
            first = start[ix]
            first[1:] = np.maximum(first[1:], last[:-1])
            busy[i] = np.maximum(last-first, 0.).sum()
    return busy


def _by_host(host, cu):
    return np.bincount(host, weights=cu, minlength=32)


def _demand(indices, work):
    # Count identical tickets exactly before summing. Sequential weighted
    # bincount can lose micro-CU after several million decimal-valued jobs.
    counts = np.bincount(indices, minlength=work.size).reshape(work.shape)
    return (counts*work).sum(axis=0)


def _tail(b, end, tk, node, plan, head, lengths):
    """Drain arrivals can still be in flight and are never scored as timeouts."""
    stop = len(plan)*H + 1.50001
    limit = np.where(end == 0, stop, abs(end))
    ready, cpu = tk[:, :, 0], tk[:, :, 1]
    used = node > 0
    service = b["service"]
    possible = np.arange(3) < lengths[service, None]
    require(((end != 0) | (b["t"]+1.5 > stop)).all() and
            (node <= 32).all() and (tk >= 0).all() and (tk <= limit[:, None, None]).all()
            and np.array_equal(ready > 0, used) and not (used & ~possible).any()
            and not ((cpu > 0) & ~used).any()
            and not ((end > 0)[:, None] & possible & (cpu == 0)).any(), "Invalid drain trace")
    previous = np.column_stack((b["t"], cpu[:, :-1]))
    r, j = np.nonzero(used)
    require((previous[r, j] > 0).all() and (ready[r, j] >= previous[r, j]).all()
            and ((cpu == 0) | (cpu >= ready)).all()
            and plan[-1, head[service[r]]+j, node[r, j]-1].all(), "Invalid drain dispatch")


def _trace(folder, name, batch, spans, plan, hw, work, split):
    ends, ticks, hosts = (_mmap(folder/f"{name}_{key}.npy") for key in ("terminal", "ticks", "hosts"))
    rows = [json.loads(line) for line in (folder/f"{name}.jsonl").read_text().splitlines()]
    capacity = np.asarray(hw["cpu_CU_s"], dtype=float)
    require(capacity.shape == (32,) and np.isfinite(capacity).all() and (capacity > 0).all(),
            "Invalid CPU capacities")
    head = np.asarray([c[0] for c in hw["services"]])
    lengths = np.asarray(list(map(len, hw["services"])))
    require([k for chain in hw["services"] for k in chain] == list(range(28)) and
            lengths.max() <= 3, "Unsupported service mapping")
    require(ticks.dtype == np.float64 and ticks.flags.c_contiguous and hosts.flags.c_contiguous,
            "Stage trace representation")
    tail = spans[-1]
    _tail(batch[tail], ends[tail], ticks[tail], hosts[tail], plan, head, lengths)
    submitted = np.zeros(32)
    completed = np.zeros(32)
    cancelled = np.zeros(32)
    cancelled_max = np.zeros(32)
    served = np.zeros(32)
    # Source-specific demands follow the arrival cohort through its full deadline.
    sources = np.zeros((2, 3))
    ledger = []
    for p, (sl, row) in enumerate(zip(spans, rows)):
        left, right = p*H, (p+1)*H
        # Only the previous 1.5 s can contribute carry-in work. The trace of a
        # scored request includes its later stages even if they run in the drain.
        lo = sl.start
        if p:
            prev = spans[p-1]
            lo = prev.start + np.searchsorted(batch["t"][prev], left-1.50001)
        window = slice(lo, sl.stop)
        node, tk, end = hosts[window], ticks[window], ends[window]
        ready, cpu = tk[:, :, 0], tk[:, :, 1]
        require(np.array_equal(node > 0, ready > 0), "Missing or spurious dispatch time")
        when = ready[node > 0]
        decisions = int(np.count_nonzero((when > left) & (when <= right)))
        require(decisions == row["stage_dispatches"], f"{name} GS {p+1} dispatch count")
        r, j = np.nonzero(node)
        h = node[r, j]-1
        service = batch["service"][window][r]
        stage = head[service]+j
        assigned = work[stage, h]
        start = cpu[r, j]
        nxt = np.minimum(j+1, 2)
        advanced = (j < 2) & (node[r, nxt] > 0)
        finish = np.where(advanced, ready[r, nxt], abs(end[r]))
        # At a deadline the preceding stage may finish at exactly the same
        # instant that the newly dispatched stage expires.
        done = (end[r] > 0) | advanced
        require(((finish[done]-start[done])*capacity[h[done]] >=
                 assigned[done]-capacity[h[done]]*1.e-6).all(), "CPU below exclusive time")
        for i, fixed in enumerate((False, True)):
            selected = (r >= sl.start-lo) & ((batch["uid"][window][r] < 0) == fixed)
            sources[i] += [assigned[selected].sum(), assigned[selected & (start > 0)].sum(),
                           assigned[selected & done].sum()]

        # Resource counters follow the execution clock instead of cohort IDs.
        active = (start > 0) & (start <= right) & (finish > left)
        h, start, finish, assigned, done = (x[active] for x in (h, start, finish, assigned, done))
        indices = stage[active]*32+h
        finished = finish <= right
        lost = finished & ~done
        pending = ~finished
        entered = start > left
        submitted += _demand(indices[entered], work)
        completed += _demand(indices[finished & done], work)
        cancelled += _demand(indices[lost], work)
        cancelled_max += _by_host(h[lost], np.minimum(assigned[lost],
                                    (finish[lost]-start[lost])*capacity[h[lost]]))
        outstanding = _by_host(h[pending], assigned[pending])
        upper = completed + cancelled_max + _by_host(h[pending], np.minimum(assigned[pending],
                          (right-start[pending])*capacity[h[pending]]))
        lower = completed + _by_host(h[pending & done], np.maximum(0.,
                assigned[pending & done]-(finish[pending & done]-right)*capacity[h[pending & done]]))
        u = np.asarray(row["utilization"], dtype=float)
        require(u.shape == (168,) and np.isfinite(u).all() and u.min() >= -1.e-9
                and u.max() <= 1+1.e-9 and 0 <= row["work_error"] <= 1.e-6
                and 0 <= row["capacity_error"] <= 1.e-8, "Resource accounting")
        actual = u[:32]*capacity*H
        served += actual
        busy = _busy(h, np.maximum(start, left), np.minimum(finish, right))
        gap = np.abs(actual-busy*capacity)
        # Native resource_done can co-finish a task within max(1e-8, rate*1e-8).
        tol = 1.e-6 + np.bincount(h, minlength=32)*np.maximum(1., capacity)*1.e-8
        where = f"{name} GS {p+1}"
        require((gap <= tol).all(), where+" CPU busy time vs utilization")
        require(np.allclose(submitted, completed+cancelled+outstanding, atol=1.e-6, rtol=0),
                where+" CPU admission balance")
        require(((served >= lower-1.e-6) & (served <= upper+1.e-6)).all(),
                where+" CPU host work vs utilization")
        for i in range(32):
            ledger.append(dict(arm=name, gs=p+1, host=i, busy_s=busy[i], served_CU=actual[i],
                               busy_error_CU=gap[i], cumulative_submitted_CU=submitted[i],
                               cumulative_completed_CU=completed[i], cumulative_cancelled_face_CU=cancelled[i],
                               pending_face_CU=outstanding[i], cumulative_served_CU=served[i],
                               lower_CU=lower[i], upper_CU=upper[i]))
    for row, values in zip(split, sources):
        row.update(dispatched_CU=values[0], cpu_admitted_CU=values[1], stage_completed_CU=values[2])
    result = dict(served_CU=float(served.sum()), submitted_CU=float(submitted.sum()),
                  completed_CU=float(completed.sum()), cancelled_face_CU=float(cancelled.sum()),
                  pending_face_CU=float(outstanding.sum()), lower_CU=float(lower.sum()), upper_CU=float(upper.sum()),
                  max_busy_error_CU=float(max(r["busy_error_CU"] for r in ledger)),
                  hosts_sha256=sha256(hosts).hexdigest(), ticks_sha256=sha256(ticks).hexdigest())
    return result, ledger


def verify(folder, hw, plans):
    """Check all arms before publishing any PASS receipt or derived table."""
    batch = _mmap(folder/"requests.npy")
    info = json.loads((folder/"input.json").read_text(encoding="utf8"))
    spans = _check_input(batch, info)
    work = (np.asarray(hw["work_by_host_CU"], dtype="<f8") if "work_by_host_CU" in hw else
            np.repeat(np.asarray(hw["work_CU"], dtype="<f8")[:, None], 32, axis=1))
    require(work.shape == (28, 32) and np.isfinite(work).all() and (work > 0).all(),
            "Invalid work by host")
    with (folder/"summary.csv").open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    require(plans and len(rows) == len(plans) and {r["arm"] for r in rows} == set(plans)
            and all(r["request_sha256"] == info["abi_sha256"] for r in rows), "Unpaired summaries")
    arms, sources, ledger = {}, [], []
    for row in rows:
        name = row["arm"]
        totals, split = _arm(folder, batch, spans, hw, name, plans[name], row)
        require(totals["traced"], "Missing CPU trace")
        totals["cpu"], detail = _trace(folder, name, batch, spans, plans[name], hw, work, split)
        ledger.extend(detail)
        sources.extend(split)
        arms[name] = totals
    receipt = dict(status="PASS", request_sha256=info["abi_sha256"], arms=arms,
                   target_requests=spans[-1].start, tail_requests=spans[-1].stop-spans[-1].start,
                   work_by_host_sha256=sha256(np.ascontiguousarray(work)).hexdigest())
    table(folder/"cpu_ledger.csv", ledger)
    table(folder/"sources.csv", sources)
    dump(folder/"verified.json", receipt)
    return receipt
