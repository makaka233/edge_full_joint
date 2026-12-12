"""Read-only attribution for independent, single-layout urban windows.

All times are ms. Plain clock columns and *_timeout use all arrivals as the
denominator. *_idle and *_extra are conditional means over completed jobs.
"""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .city_verify import _check_input, _match
from .environment_b import table
from .environment_b_build import routes
from .environment_b_pair import H, require
from .environment_b_transfer_audit import decompose
from .urban_density_services import _placements
from .urban_profile import city_profile


CLOCKS = ("wireless", "access", "inter", "cpu")


def _split(jobs, ticks, hosts, end, hw, net):
    """Uncongested times follow the actual complete dispatch, never a fastest route."""
    parts = decompose(jobs, ticks, hosts, end, hw, net)
    first = np.array([c[0] for c in hw["services"]])[jobs["service"]]
    bits = np.asarray(hw["input_Mbit"])[first]
    ap = jobs["ap"]
    done = end > 0
    rates = np.broadcast_to(hw["ap_Mbps"], (len(hw["cpu_CU_s"]),))
    parts["wireless_idle"] = bits / rates[ap] * 1000
    parts["access_idle"] = bits * net[2][ap, hosts[:, 0].astype(int)-1] * 1000
    for key in CLOCKS:
        idle = parts[key+"_idle"]
        idle[~done] = 0.
        # The native co-finish tolerance is 0.001 ms per stage. Preserve the
        # measured difference (including roundoff) instead of clipping it.
        extra = np.where(done, parts[key]-idle, 0.)
        require((extra >= -.003).all(), f"{key} below isolated time")
        parts[key+"_extra"] = extra
        parts[key+"_timeout"] = np.where(done, 0., parts[key])
    return parts


def _summarize(parts, selected):
    failed = parts["timeouts"].astype(bool)
    done = selected & ~failed
    n, completed = int(selected.sum()), int(done.sum())

    def avg(key, mask):
        return float(parts[key][mask].mean()) if mask.any() else None

    row = dict(requests=n, completed=completed, timeouts=n-completed,
               completed_ms=avg("e2e", done), penalized_ms=avg("e2e", selected),
               penalty=avg("penalty", selected))
    for key in CLOCKS:
        row[key] = avg(key, selected)
        row[key+"_timeout"] = avg(key+"_timeout", selected)
        row[key+"_idle"] = avg(key+"_idle", done)
        row[key+"_extra"] = avg(key+"_extra", done)
        if n:
            full = row[key+"_idle"]+row[key+"_extra"] if completed else 0.
            require(abs(row[key]-full*completed/n-row[key+"_timeout"]) < 1e-7,
                    f"{key} clock imbalance")
    if n:
        require(abs(sum(row[k] for k in CLOCKS)+row["penalty"]-row["penalized_ms"]) < 1e-7,
                "Cohort clock imbalance")
        timeout = sum(row[k+"_timeout"] for k in CLOCKS)
        require(abs(timeout-1500*(n-completed)/n) < 1e-7 and
                abs(row["penalty"]-10000*(n-completed)/n) < 1e-7, "Timeout imbalance")
    return row


def _clocks(folder, city, row, net):
    arm, n = row["arm"], row["arrived"]
    path = folder/"physics"/str(row["key"])
    info = json.loads((path/"input.json").read_bytes())
    jobs = np.load(path/"requests.npy", allow_pickle=False)
    main, tail = _check_input(jobs, info)
    require(row["gs"] == 1 and not row["changes"] and not row["pending_target"]
            and info["day_offset"] == row["day"] and info["key"] == row["key"]
            and main.stop == n and tail.stop-n == row["tail_requests"]
            and info["abi_sha256"] == row["request_sha256"]
            and info["records"][0]["sha256"] == row["main_external_sha256"],
            "Different input or unsettled cohort")
    ticks, hosts, end = (np.load(path/f"{arm}_{k}.npy", allow_pickle=False)
                         for k in ("ticks", "hosts", "terminal"))
    for k, a in (("ticks", ticks), ("hosts", hosts), ("terminal", end[main])):
        require(sha256(a).hexdigest() == row[k+"_sha256"], f"{arm} {k} fingerprint")
    jobs = jobs[main]
    parts = _split(jobs, ticks[main], hosts[main], end[main], city["hardware"], net)
    ident = dict(day=row["day"], key=row["key"], arm=arm)
    cohort = _summarize(parts, np.ones(n, dtype=bool))
    fields = (*CLOCKS, "completed", "timeouts", "penalty", "completed_ms", "penalized_ms")
    _match(row, {k:cohort[k] for k in fields}, arm)
    services = [dict(**ident, service=spec[0], **_summarize(parts, jobs["service"] == i))
                for i, spec in enumerate(city["urban"]["services"])]
    require(sum(s["requests"] for s in services) == n, "Unknown service")
    return dict(**ident, **cohort), services


def analyze(folder: Path, output: Path | None = None):
    """Recompute all arm, service and stage rows before creating any output."""
    data = json.loads((folder/"physical.json").read_bytes())
    rows = data["rows"]
    require(data["status"] == "PASS" and data["simulation_seconds"] == H and rows
            and len({(r["day"], r["key"], r["arm"]) for r in rows}) == len(rows),
            "Unverified or duplicate windows")
    city = city_profile()
    net = routes(city["hardware"])
    clocks, services, stages = [], [], []
    for r in rows:
        cohort, by_service = _clocks(folder, city, r, net)
        clocks.append(cohort)
        services.extend(by_service)
        stages.extend(_placements(folder, city, r))
    if output is None:
        output = folder
    else:
        output.mkdir(exist_ok=False)
    tables = {"clocks.csv":clocks, "by_service.csv":services, "by_stage.csv":stages}
    require(not any((output/name).exists() for name in tables), "Use a fresh output")
    for name, lines in tables.items():
        table(output/name, lines)
