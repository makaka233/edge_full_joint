"""Read-only audit of the registered 10-window urban D/S/T interface run."""
from hashlib import sha256
import json
from math import fsum
from pathlib import Path

import numpy as np

from .city_verify import _breakdown, _charges, _check_input, _metrics, _mmap
from .environment_b_build import routes
from .environment_b_pair import H, require
from .prototype_verify import _tail
from .urban_dst_ledger import Ledger
from .urban_profile import city_profile


def _json(folder, name):
    return json.loads((folder / (name + ".json")).read_text(encoding="utf8"))


def _decisions(rows, proposals, plan, hw):
    """Audit the realized draw separately from adoption and actual bit changes."""
    require(len(rows) == 10 and proposals.shape == plan.shape == (10, 28, 32), "Decision count")
    _charges(proposals, hw)  # Even a rejected proposal must satisfy the physical constraints.
    holds, switches, flips = _charges(plan, hw)
    stream = np.random.default_rng(20272105)
    age = keep = redeploy = 0
    for t, row in enumerate(rows):
        version = int(t == 9)
        require((row["t"], row["d_version"], row["s_version"], row["t_version"])
                == (t, version, t, version), f"Policy version at {t}")
        if t == 0:
            require(row["q"] is None and row["p_redeploy"] is None, "Spurious initial T")
            command = "INITIAL"
        else:
            q = np.asarray(row["q"], dtype=float)
            require(q.shape == (2,) and np.isfinite(q).all(), "Timing Q pair")
            p = .9 if q[1] > q[0] else .1
            require(abs(row["p_redeploy"] - p) < 1e-12, "Timing probability")
            command = "REDEPLOY" if stream.random() < p else "KEEP"
            keep += command == "KEEP"
            redeploy += command == "REDEPLOY"
        expected = plan[t-1] if command == "KEEP" else proposals[t]
        require(row["command"] == command and np.array_equal(plan[t], expected),
                f"Timing command or installation at {t}")
        age = 1 if flips[t] else age+1
        require(row["age"] == age and abs(holds[t]-row["holding"]) < 1e-12
                and abs(switches[t]-row["switch"]) < 1e-12, f"Age or fees at {t}")
    return dict(keep=keep, redeploy=redeploy, changes=int(np.count_nonzero(flips)),
                changed_bits=flips.tolist(), replicas=plan.sum((1, 2)).tolist(),
                holding=float(holds.sum()), switch=float(switches.sum()),
                total_cost=float(holds.sum() + switches.sum()))


def _crossing(t, end, node, tick, service, head, plan):
    """Follow a dispatched stage across reconfiguration even if its replica disappears."""
    right = (t+1)*H
    active = np.abs(end) > right
    ready = tick[active, :, 0]
    nxt = np.column_stack((ready[:, 1:], np.zeros(len(ready))))
    finish = np.where(nxt > 0, nxt, np.abs(end[active, None]))
    r, j = np.nonzero((ready > 0) & (ready <= right) & (finish > right))
    old_dest = node[active][r, j] - 1
    still_eligible = plan[t+1, head[service[active][r]] + j, old_dest]
    return dict(active=int(active.sum()), in_flight=len(r), withdrawn=int((~still_eligible).sum()),
                subsequent_dispatches=int(np.count_nonzero(ready > right)))


def review_run(folder):
    """Verify saved ID-ordered arrays and final fee and terminal ledgers, without a DLL."""
    folder = Path(folder)
    hw = city_profile()["hardware"]
    batch, ends, nodes, ticks = (_mmap(folder / (key + ".npy"))
                                  for key in ("requests", "ends", "nodes", "ticks"))
    info = _json(folder, "input")
    require(info["day_offset"] == 23 and info["key"] == 20272101, "Unregistered demand")
    spans = _check_input(batch, info)
    require(len(spans) == 11 and ends.shape == batch.shape and ends.dtype == np.float64
            and nodes.shape == (len(batch), 3) and nodes.dtype == np.uint8
            and ticks.shape == (len(batch), 3, 2) and ticks.dtype == np.float64,
            "Trace dimensions")
    with np.load(folder / "matrices.npz", allow_pickle=False) as z:
        proposals, plan = z["candidate"], z["installed"]
    decisions = _json(folder, "decisions")
    actions = _decisions(decisions, proposals, plan, hw)
    payments, cohorts = _json(folder, "payments"), _json(folder, "cohorts")
    require(len(payments) == len(cohorts) == 10, "Ledger length")
    head = np.array([s[0] for s in hw["services"]])
    lengths = np.array(list(map(len, hw["services"])))
    labels = np.repeat(np.arange(10), lengths)
    rate = np.full(10, 2.)
    net = routes(hw)
    book = Ledger()
    tail = spans[-1]
    require(np.isfinite(ticks).all() and (ticks >= 0.).all()
            and np.array_equal(nodes > 0, ticks[:, :, 0] > 0.), "Invalid stage stamps")
    _tail(batch[tail], ends[tail], ticks[tail], nodes[tail], plan, head, lengths)
    crossings = []
    for t, sl in enumerate(spans[:-1]):
        b, e = batch[sl], ends[sl]
        expected = rate[labels]*hw["work_CU"]
        require(np.array_equal(expected, info["stage_pressure_CU_s"][t])
                and info["records"][t]["fixed"] == np.count_nonzero(b["uid"] < 0),
                f"Stage pressure or request source at {t}")
        rate = np.bincount(b["service"], minlength=10)/H
        # The kernel drains events at <= boundary before applying the next layout.
        # Rebuild exactly what the live learner could have seen at that instant.
        final = t == 9
        stop = len(batch) if final else sl.stop
        observed = ends[:stop] if final else np.where(np.abs(ends[:stop]) <= (t+1)*H, ends[:stop], 0.)
        row = decisions[t]
        pay = book.pay(t, batch["t"][:stop], observed, row["holding"], row["switch"], final)
        require(pay == payments[t], f"Settlement mismatch at {t}")
        pieces = _breakdown(b, ticks[sl], nodes[sl], e, hw, net, plan)
        mean_ms = float(pieces.sum()) / len(b)
        require(abs(mean_ms - cohorts[t]["penalized_ms"]) <= 1e-5
                and abs(-.01*mean_ms - row["holding"] - row["switch"] - cohorts[t]["reward"]) <= 1e-8,
                f"Independent latency or reward at {t}")
        if not final:
            crossing = _crossing(t, e, nodes[sl], ticks[sl], b["service"], head, plan)
            require(crossing["active"] == pay["pending"], "Cross-window count")
            crossings.append(crossing)
    require(book.cohorts() == cohorts, "Arrival cohort mismatch")
    reward = fsum(x["reward"] for x in cohorts)
    paid = fsum(x["reward"] for x in payments)
    require(abs(reward-paid) <= 1e-8, "Cumulative payment mismatch")
    k = tail.start
    totals = _metrics(np.where(ends[:k] < 0, -1., ends[:k] - batch["t"][:k]))
    return dict(status="PASS", gs=10, demand=info["key"], request_sha256=info["abi_sha256"],
                terminal_sha256=sha256(ends).hexdigest(), installed_sha256=sha256(plan).hexdigest(),
                candidate_sha256=sha256(proposals).hexdigest(), nodes_sha256=sha256(nodes).hexdigest(),
                ticks_sha256=sha256(ticks).hexdigest(), **totals, **actions, reward=reward,
                paid_reward=paid, dispatches=int(np.count_nonzero(nodes[:k])),
                no_dispatch_timeouts=int(np.count_nonzero((ends[:k] < 0) & (nodes[:k, 0] == 0))),
                carried=sum(x["active"] for x in crossings), crossings=crossings,
                through_withdrawal=sum(x["withdrawn"] for x in crossings),
                late_target_dispatches=int(np.count_nonzero(ticks[:k, :, 0] > 10*H)),
                tail_arrived=len(batch)-k, tail_pending=int(np.count_nonzero(ends[tail] == 0.)),
                pending_target=0)
