"""Paired V2 cold-start rollouts. One tape and one complete engine per action."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import re

import numpy as np

from .city_value import encode, tape
from .city_verify import _metrics
from .environment_b import dump, table
from .environment_b_design import fees, legal
from .environment_b_fork import continuation
from .environment_b_pair import H, require
from .prototype_verify import verify
from .urban_demand import UrbanDemand


class SlotDemand(UrbanDemand):
    """tape uses day offsets in days. City random streams require integer steps."""

    def requests(self, step):
        require(step == int(step), "Expected an integral physical period")
        return super().requests(int(step))


def _offset(day, slot, n, days):
    require(all(type(x) is int for x in (day, slot, n)) and day >= 0
            and slot in (0, 3, 6, 9) and n in (1, 4) and day*12+slot+n < days*12,
            "Invalid clock or missing drain period")
    return day + slot / 12


def _check(summary, rows, n, count, stamp):
    require(summary["gs"] == len(rows) == n and summary["request_sha256"] == stamp
            and summary["max_work_error"] <= 1e-6 and summary["max_capacity_error"] <= 1e-8
            and summary["arrived"] == count == summary["completed"] + summary["timeouts"]
            and summary["pending_target"] == summary["switch"] == summary["changes"] == 0,
            "Input, work, terminal or fixed-action mismatch")
    for i, row in enumerate(rows, 1):
        require(row["gs"] == i and row["arm"] == summary["arm"]
                and abs(row["reward_raw"] + .01*row["penalized_ms"]
                        + row["holding"] + row["switch"]) <= 1e-7,
                "Cohort charge mismatch")
    require(abs(sum(r["reward_raw"] for r in rows)-summary["reward"]) <= 1e-7,
            "Accumulated reward mismatch")


def _services(city, x, batch, ends, summary):
    """All scored arrivals, including timeouts. Charge stages even at zero demand."""
    hw = city["hardware"]
    count = summary["arrived"]
    target = ends[:count]
    require((target != 0).all(), "Missing target terminal")
    delay = np.where(target < 0, -1., target-batch["t"][:count])
    rows = []
    for sid, chain in enumerate(hw["services"]):
        part = np.zeros_like(x)
        part[chain] = x[chain]
        holding, switch = fees(part, part, hw)
        metrics = _metrics(delay[batch["service"][:count] == sid])
        rows.append(dict(demand=summary["demand"], arm=summary["arm"], service_id=sid,
                         service=city["urban"]["services"][sid][0], **metrics,
                         replicas=int(part.sum()), holding=holding*summary["gs"], switch=switch))
    require(all(sum(r[k] for r in rows) == summary[k] for k in ("arrived", "completed", "timeouts"))
            and abs(sum(r["holding"] for r in rows)-summary["holding"]) <= 1e-7
            and abs(sum((r["penalized_ms"] or 0.)*r["arrived"] for r in rows)/count
                    - summary["penalized_ms"]) <= 1e-7, "Service attribution mismatch")
    return rows


def run_group(folder, city, lib, weights, day, slot, key, n, actions):
    """Run all precommitted actions; return in insertion order only after verification."""
    hw = city["hardware"]
    offset = _offset(day, slot, n, city["days"])
    require(folder.name == str(key) and actions and
            len({name.casefold() for name in actions}) == len(actions), "Group identity mismatch")
    for name, x in actions.items():
        require(re.fullmatch(r"[A-Za-z0-9_-]+", name) and isinstance(x, np.ndarray)
                and legal(x, hw), "Invalid arm name or deployment")
    folder.mkdir()
    plans = {name: np.repeat(x[None], n, axis=0) for name, x in actions.items()}
    dump(folder/"plans.json", {a: [encode(x)]*n for a, x in actions.items()})
    data = tape(city, offset, key, n, folder, demand=SlotDemand)
    batch, offsets, _, stamp = data
    original_s = sha256(weights).hexdigest()

    def run(name):
        local_s = weights.copy()
        summary, periods = continuation(lib, hw, folder, data, local_s, name, plans[name], None, None)
        require(sha256(local_s).hexdigest() == original_s and summary["arm"] == name
                and (plans[name] == actions[name]).all(), "Changed policy or matrix")
        _check(summary, periods, n, offsets[n], stamp)
        return summary, periods

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(run, actions))
    summaries = [summary for summary, _ in results]
    table(folder/"summary.csv", summaries)
    table(folder/"periods.csv", [row for _, periods in results for row in periods])
    check = verify(folder, hw, plans)
    require(check["status"] == "PASS" and check["request_sha256"] == stamp
            and check["target_requests"] == offsets[n] and sha256(weights).hexdigest() == original_s,
            "Unpaired verification")
    rows, services = [], []
    for summary in summaries:
        name = summary["arm"]
        x = np.ascontiguousarray(actions[name])
        verified = check["arms"][name]
        require(verified["layout_sha256"] == sha256(plans[name]).hexdigest(), "Plan mismatch")
        ends = np.load(folder/f"{name}_terminal.npy", mmap_mode="r", allow_pickle=False)
        services.extend(_services(city, x, batch, ends, summary))
        rows.append(dict(**summary, matrix_sha256=sha256(x).hexdigest(), day=day, slot=slot,
                         tail_requests=check["tail_requests"]))
    table(folder/"services.csv", services)
    dump(folder/"group.json", dict(start_seconds=(day*12+slot)*H, scheduler_sha256=original_s,
                                   rows=rows))
    return rows
