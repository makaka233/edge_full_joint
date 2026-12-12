"""Offline inter-stage timing, using only verified hosts, clocks and arrivals."""
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from ..configuration import digest
from ..paths import RESULTS
from .city_verify import PARTS, _check_input, _match, _metrics, _mmap
from .environment_b import table
from .environment_b_build import routes
from .environment_b_pair import require
from .environment_b_transfer_audit import decompose


def _read(path):
    return json.loads(path.read_text(encoding="utf8"))


def _payload(hw):
    chains = hw["services"]
    require([k for s in chains for k in s] == list(range(28)) and len(chains) == 10
            and all(2 <= len(s) <= 3 for s in chains), "Unexpected service map")
    data = np.zeros((10, 2))
    for service, chain in enumerate(chains):
        for j, (src, dest) in enumerate(zip(chain, chain[1:])):
            x = hw["input_Mbit"][dest]
            require(np.isfinite(x) and x > 0 and x == hw["output_Mbit"][src],
                    "Mismatched inter-stage message")
            data[service, j] = x
    return data


def _window(batch, tk, node, end, parts, payload, network):
    """Accumulate sums by service and boundary. Time is in milliseconds."""
    sid = batch["service"]
    used = node[:, 1:] > 0
    remote = used & (node[:, 1:] != node[:, :-1])
    started = tk[:, 1:, 1] > 0
    wire = np.where(used, np.where(started, tk[:, 1:, 1], abs(end[:, None]))-tk[:, 1:, 0], 0.)*1000
    require(np.allclose(wire.sum(axis=1), parts["inter"], atol=1.e-7, rtol=0)
            and not wire[~remote].any(), "Inter-stage clock")
    # Never price a first-stage uplink, an undispatched stage, or local handoff.
    src = node[:, :-1].astype(int)-1
    dst = node[:, 1:].astype(int)-1
    full = np.where(remote, network[2][src, dst]*payload[sid]*1000, 0.)
    hops = np.where(remote, network[0][src, dst], 0)
    require((wire[started] >= full[started]-.001).all(), "Below idle transfer time")
    delivered = np.where(started, full, 0.)
    # On an interrupted route only the time until expiry is observable.
    idle = np.where(started, full, np.minimum(wire, full))
    out = dict(arrived=np.bincount(sid, minlength=10),
               timeouts=np.bincount(sid[end < 0], minlength=10),
               e2e=np.bincount(sid, parts["e2e"], minlength=10),
               remote_requests=np.bincount(sid[remote.any(axis=1)], minlength=10))
    for field, arr in dict(dispatched=used, remote=remote, unfinished=remote & ~started,
                           wire=wire, idle=idle, delivered=delivered, full=full, hops=hops).items():
        out[field] = np.column_stack([np.bincount(sid, arr[:, j], minlength=10) for j in (0, 1)])
    return out


def _ratio(x, y):
    return float(x/y) if y else None


def _row(arm, gs, totals, payload, boundary=None):
    """Reduce sums before division, including for the full-day row."""
    b = np.s_[:, :] if boundary is None else boundary
    service = slice(None) if boundary is None else boundary[0]
    n = int(totals["arrived"][service].sum())
    e2e = totals["e2e"][service].sum()
    wire = totals["wire"][b].sum()
    dispatched = int(totals["dispatched"][b].sum())
    remote = int(totals["remote"][b].sum())
    row = dict(arm=arm, gs=gs, arrived=n, timeouts=int(totals["timeouts"][service].sum()),
               penalized_ms=_ratio(e2e, n), inter_ms=_ratio(wire, n), share_pct=_ratio(100*wire, e2e),
               idle_inter_ms=_ratio(totals["idle"][b].sum(), n),
               idle_delivered_ms=_ratio(totals["delivered"][b].sum(), n),
               idle_full_ms=_ratio(totals["full"][b].sum(), n),
               dispatched=dispatched, remote=remote, remote_pct=_ratio(100*remote, dispatched),
               unfinished_remote=int(totals["unfinished"][b].sum()),
               wire_Mbit=_ratio((payload*totals["remote"])[b].sum(), n),
               logical_Mbit=_ratio((payload*totals["arrived"][:, None])[b].sum(), n),
               offered_Mbit_hops=_ratio((payload*totals["hops"])[b].sum(), n))
    if boundary is None:
        row.update(inter1_ms=_ratio(totals["wire"][:, 0].sum(), n),
                   inter2_ms=_ratio(totals["wire"][:, 1].sum(), n),
                   remote_request_pct=_ratio(100*totals["remote_requests"].sum(), n))
    return row


def _check_sources(rows, n, sums, logical, expired):
    for i, label in enumerate(("mobile", "fixed")):
        row = rows[label]
        _match(row, dict(arrived=int(n[i]), timeouts=int(expired[i]),
                         **{f"{key}_ms": _ratio(value, n[i])
                            for key, value in zip(PARTS, sums[i])},
                         penalized_ms=_ratio(sums[i].sum(), n[i]),
                         network_ms=_ratio(sums[i, 1:4].sum(), n[i])), label)
        require(np.isclose(float(row["inter_Mbit"]), logical[i], atol=1.e-6, rtol=1.e-12),
                "Source payload total")


def _arm(folder, name, verified, batch, spans, hw, network, payload, sources):
    end, tk, node = (_mmap(folder/f"{name}_{key}.npy") for key in ("terminal", "ticks", "hosts"))
    require(verified["traced"] and end.shape == batch.shape and end.dtype == np.float64
            and node.shape == (len(batch), 3) and node.dtype == np.uint8
            and tk.shape == (len(batch), 3, 2) and tk.dtype == np.float64
            and sha256(tk).hexdigest() == verified["cpu"]["ticks_sha256"]
            and sha256(node).hexdigest() == verified["cpu"]["hosts_sha256"], "Trace identity")
    logs = list(map(json.loads, (folder/f"{name}.jsonl").read_text(encoding="utf8").splitlines()))
    periods = verified["per_period_ms"]
    require(len(logs) == len(periods) == verified["gs"] == len(spans)-1, "Incomplete periods")
    counts = np.zeros(2, int)
    expired = np.zeros(2, int)
    sums = np.zeros((2, len(PARTS)))
    logical = np.zeros(2)
    daily = {}
    windows = []
    for gs, (sl, log, receipt) in enumerate(zip(spans, logs, periods), 1):
        b, terminal = batch[sl], end[sl]
        duration = abs(terminal)-b["t"]
        require((terminal != 0).all() and (duration >= 0).all()
                and (duration <= 1.50000001).all(), "Terminal clock")
        metrics = _metrics(np.where(terminal < 0, -1., duration))
        _match(log, dict(arm=name, gs=gs, terminal_sha256=sha256(terminal).hexdigest(),
                         **metrics), name)
        parts = decompose(b, tk[sl], node[sl], terminal, hw, network)
        _match(receipt, dict(gs=gs, **{k: float(parts[k].mean()) for k in PARTS}), name)
        source = b["uid"] < 0
        for i in (0, 1):
            mask = source == i
            counts[i] += mask.sum()
            expired[i] += (terminal[mask] < 0).sum()
            sums[i] += [parts[k][mask].sum() for k in PARTS]
            logical[i] += (np.bincount(b["service"][mask], minlength=10) @ payload).sum()
        cells = _window(b, tk[sl], node[sl], terminal, parts, payload, network)
        row = _row(name, gs, cells, payload)
        _match(row, dict(penalized_ms=metrics["penalized_ms"], inter_ms=receipt["inter"]), name)
        windows.append(row)
        for key, value in cells.items():
            daily[key] = daily.get(key, 0)+value
    _check_sources(sources, counts, sums, logical, expired)
    day = _row(name, 0, daily, payload)
    _match(verified, {k: day[k] for k in ("arrived", "timeouts", "penalized_ms")}, name)
    _match(day, dict(inter_ms=float(sums[:, 3].sum()/counts.sum())), name)
    boundaries = []
    for sid, chain in enumerate(hw["services"]):
        for j, (src, dest) in enumerate(zip(chain, chain[1:])):
            row = _row(name, 0, daily, payload, (sid, j))
            row.update(service=sid, boundary=j+1, from_stage=src, to_stage=dest,
                       payload_Mbit=payload[sid, j], all_request_ms=daily["wire"][sid, j]/day["arrived"])
            boundaries.append(row)
    require(len(boundaries) == 18 and
            abs(sum(row["all_request_ms"] for row in boundaries)-day["inter_ms"]) < 1.e-7,
            "Boundary aggregate")
    return [day, *windows], boundaries


def measure(folder, hw, output=None):
    """Return (daily and GS rows, boundary rows). Never overwrite evidence."""
    folder = Path(folder).resolve()
    dest = folder if output is None else Path(output).resolve()
    require(not dest.is_relative_to((RESULTS/"NATIVE7200_CITY_D_20261212").resolve()),
            "Choose a separate output outside the City D archive")
    files = ("inter.csv", "boundaries_inter.csv")
    require(not any((dest/name).exists() for name in files), "Metrics already exist")
    info = _read(folder/"input.json")
    verified = _read(folder/"verified.json")
    scenario = folder.parent/"scenario.json"
    if scenario.is_file():
        actual = _read(scenario)["hardware"]
        for key in ("services", "edges", "link_Mbps_each_direction", "input_Mbit",
                    "output_Mbit", "work_CU", "cpu_CU_s", "work_by_host_CU"):
            require(hw.get(key) == actual.get(key), "Wrong hardware or message table "+key)
    if (folder/"hashes.json").exists():
        seals = _read(folder/"hashes.json")
        for key in ["input.json", "verified.json", "sources.csv",
                    *(f"{a}.jsonl" for a in verified["arms"]),
                    *(f"{a}_terminal.npy" for a in verified["arms"])]:
            require(seals.get(key) == digest(folder/key), "Group seal "+key)
    batch = _mmap(folder/"requests.npy")
    spans = _check_input(batch, info)
    require(verified["status"] == "PASS" and verified["request_sha256"] == info["abi_sha256"]
            and verified["target_requests"] == spans[-1].start
            and verified["tail_requests"] == spans[-1].stop-spans[-1].start, "Unverified group")
    with (folder/"sources.csv").open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    require(verified["arms"] and len(rows) == 2*len(verified["arms"]), "Missing source rows")
    network, payload = routes(hw), _payload(hw)
    inter, boundary = [], []
    for arm, totals in verified["arms"].items():
        sources = {r["source"]: r for r in rows if r["arm"] == arm}
        require(set(sources) == {"mobile", "fixed"}, "Unpaired source split")
        a, b = _arm(folder, arm, totals, batch, spans, hw, network, payload, sources)
        inter.extend(a)
        boundary.extend(b)
    dest.mkdir(exist_ok=True, parents=True)
    table(dest/files[0], inter)
    table(dest/files[1], boundary)
    return inter, boundary
