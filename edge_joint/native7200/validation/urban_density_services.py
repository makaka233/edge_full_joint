"""Read settled urban cold windows only. No policy calls or new physics."""
import csv
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from .environment_b import table
from .environment_b_build import routes
from .environment_b_pair import H, require
from .environment_b_transfer_audit import decompose
from .urban_density_physics import OLD, PHYSICAL_SHA
from .urban_graph_history import RECEIPT_SHA, STUDY, _sealed
from .urban_review import HARDWARE


def _bound(hw, x, chain, arrivals):
    """Relax each mandatory singleton to a dedicated CPU, no other work or transit.

    Equal service times and ordered release/deadline pairs permit earliest-first
    admission. Round optimistically and take max, never sum across stages.
    """
    best, pressure, site, stage = 0, 0., None, None
    for i in chain:
        if x[i].sum() != 1:
            continue
        j = int(x[i].argmax())
        seconds = hw["work_by_host_CU"][i][j] / hw["cpu_CU_s"][j]
        pressure = max(pressure, len(arrivals)*seconds/H)
        duration = math.floor(seconds*1e6)-1
        finish = lost = 0
        for t in arrivals:
            start = max(finish, math.floor(t*1e6)-1)
            if start + duration <= math.ceil((t+1.5)*1e6)+1:
                finish = start + duration
            else:
                lost += 1
        if lost > best:
            best, site, stage = lost, j, i
    return dict(max_sole_pressure=pressure, unavoidable_at_least=best, host=site, stage=stage)


def _services(base, city, row):
    hw, arm, n = city["hardware"], row["arm"], row["arrived"]
    path = base/"physics"/str(row["key"])
    (plan,) = json.loads((path/"plans.json").read_bytes())[arm]
    x = np.unpackbits(np.frombuffer(bytes.fromhex(plan), np.uint8)).reshape(28, 32).astype(bool)
    jobs = np.load(path/"requests.npy", allow_pickle=False)
    ends = np.load(path/f"{arm}_terminal.npy", allow_pickle=False)[:n]
    hosts = np.load(path/f"{arm}_hosts.npy", allow_pickle=False)
    util = json.loads((path/f"{arm}.jsonl").read_bytes())["utilization"]
    for field, arr in (("matrix", x), ("request", jobs), ("terminal", ends), ("hosts", hosts)):
        require(sha256(arr).hexdigest() == row[field+"_sha256"], f"{path} {arm} {field} mismatch")
    require(row["gs"] == 1 and row["changes"] == 0 and np.all(np.diff(jobs["t"]) >= 0)
            and np.count_nonzero(jobs["t"] < H) == n and np.all(ends != 0)
            and np.count_nonzero(ends < 0) == row["timeouts"], "Unsettled or changing layout")
    jobs, hosts = jobs[:n], hosts[:n]
    delay = np.where(ends < 0, 11500., (ends-jobs["t"])*1000)
    require(abs(delay.mean()-row["penalized_ms"]) < 1e-7, "Penalty mismatch")
    for sid, chain in enumerate(hw["services"]):
        which = jobs["service"] == sid
        t = jobs["t"][which]
        actual = int(np.count_nonzero(ends[which] < 0))
        bound = _bound(hw, x, chain, t)
        require(len(t) and bound["unavoidable_at_least"] <= actual, "Invalid service bound")
        info = dict(day=row["day"], arm=arm, service=city["urban"]["services"][sid][0],
                    requests=len(t), timeouts=actual, penalized_ms=float(delay[which].mean()),
                    replicas="/".join(str(x[i].sum()) for i in chain),
                    sole_hosts="/".join(str(x[i].argmax()) if x[i].sum()==1 else "-" for i in chain),
                    dispatched_to="/".join(str(np.count_nonzero(np.bincount(hosts[which, j])[1:]))
                                           for j in range(len(chain))),
                    peak_cpu=max(util[j] for i in chain for j in np.flatnonzero(x[i])))
        cert = dict(day=row["day"], arm=arm, service=sid, requests=len(t), actual=actual, **bound)
        yield info, cert


def _clock(folder, hw, row, routing):
    """Post-hoc clock split for the eight observed, fully completed Q cohorts."""
    arm, n = row["arm"], row["arrived"]
    path = folder/"physics"/str(row["key"])
    jobs = np.load(path/"requests.npy", allow_pickle=False)[:n]
    ticks, hosts, end = [np.load(path/f"{arm}_{f}.npy", allow_pickle=False)
                         for f in ("ticks", "hosts", "terminal")]
    require(sha256(ticks).hexdigest() == row["ticks_sha256"] and (end[:n] > 0).all(),
            "Q clock split requires an unchanged, fully completed cohort")
    parts = decompose(jobs, ticks[:n], hosts[:n], end[:n], hw, routing)
    times = {f:float(parts[f].mean()) for f in ("wireless", "access", "cpu", "inter", "e2e",
                                                "cpu_idle", "inter_idle")}
    for f in ("wireless", "access", "cpu", "inter"):
        require(abs(times[f]-row[f]) < 1e-7, "Clock mismatch")
    return dict(day=row["day"], arm=arm, requests=n, **times,
                cpu_extra=times["cpu"]-times["cpu_idle"], inter_extra=times["inter"]-times["inter_idle"])


def _placements(folder, city, row):
    """Zero-based node identifiers on disk in this table. Native traces use host+1."""
    arm, n = row['arm'], row['arrived']
    path = folder/'physics'/str(row['key'])
    (plan,) = json.loads((path/'plans.json').read_bytes())[arm]
    x = np.unpackbits(np.frombuffer(bytes.fromhex(plan), np.uint8)).reshape(28, 32).astype(bool)
    jobs = np.load(path/'requests.npy', allow_pickle=False)
    hosts = np.load(path/f'{arm}_hosts.npy', allow_pickle=False)
    for field, arr in [('request', jobs), ('matrix', x), ('hosts', hosts)]:
        require(sha256(arr).hexdigest() == row[field+'_sha256'], 'Host attribution identity')
    sites = sorted(map(int, city['urban']['inference_sites']))
    for sid, chain in enumerate(city['hardware']['services']):
        group = hosts[:n][jobs['service'][:n] == sid]
        for j, stage in enumerate(chain):
            dispatch = np.bincount(group[:, j], minlength=33)[1:]
            require(not dispatch[~x[stage]].any(), 'Dispatch outside frozen support')
            yield dict(day=row['day'], arm=arm, service=city['urban']['services'][sid][0],
                       stage=stage, replicas=int(x[stage].sum()),
                       nodes=' '.join(map(str, np.flatnonzero(x[stage]))),
                       requests=len(group), dispatched=int(dispatch.sum()),
                       inference_site_replicas=int(x[stage, sites].sum()),
                       inference_site_dispatches=int(dispatch[sites].sum()),
                       by_node=' '.join(map(str, dispatch)))


def analyze(folder: Path, output: Path | None = None):
    """Write the prior two service tables and paired Q minus M/A/B differences."""
    data = json.loads((folder/"physical.json").read_bytes())
    require(data["status"] == "PASS" and data["simulation_seconds"] == H, "Incomplete replay")
    receipt = json.loads(_sealed(STUDY/"receipt.json", RECEIPT_SHA))
    scenario = f"{HARDWARE}/scenario.json"
    city = json.loads(_sealed(STUDY/scenario, receipt["hashes"][scenario]))
    old = OLD/"physical"
    prior = json.loads(_sealed(old/"physical.json", PHYSICAL_SHA))
    index, stages = {}, []
    for base, rows in ((folder, data["rows"]), (old, data["references"])):
        for r in rows:
            require(base == folder or r in prior["rows"], "Unknown archive control")
            stages.extend(_placements(base, city, r))
            for info, bound in _services(base, city, r):
                key = (r["day"], r["arm"], info["service"])
                require(key not in index, "Repeated service record")
                index[key] = info, bound, r["request_sha256"]
    pairs = []
    for (day, arm, service), (q, bq, stamp) in index.items():
        if "_Q_" not in arm:
            continue
        for control in "MAB":
            other = arm.replace("_Q_", f"_{control}_")
            c, bc, check = index[day, other, service]
            require(stamp == check and q["requests"] == c["requests"], "Unpaired requests")
            pairs.append(dict(day=day, arm=arm, control=other, service=service, requests=q["requests"],
                              delta_timeouts=q["timeouts"]-c["timeouts"],
                              delta_penalized_ms=q["penalized_ms"]-c["penalized_ms"],
                              delta_bound=bq["unavoidable_at_least"]-bc["unavoidable_at_least"]))
    require(len(index) == 340 and len(pairs) == 240, "Incomplete density audit")
    hw = city["hardware"]
    routing = routes(hw)
    clocks = [_clock(folder, hw, r, routing) for r in data["rows"] if "_Q_" in r["arm"]]
    require(len(clocks) == 8 and len(stages) == 34*28, "Incomplete Q clock or deployment split")
    if output is not None:
        output.mkdir(exist_ok=False)
    else:
        output = folder
    table(output/"by_stage.csv", stages)
    table(output/"by_service.csv", [v[0] for v in index.values()])
    table(output/"service_bound.csv", [v[1] for v in index.values()])
    table(output/"service_pairs.csv", pairs)
    table(output/"q_clock_ms.csv", clocks)


def plot(folder: Path, target: Path):
    """Replot the frozen ledger without the DLL, scheduler or local NumPy arrays."""
    from matplotlib import pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.font_manager import FontProperties, fontManager

    require(not target.exists(), "Use a fresh chart name")
    with (folder/"by_stage.csv").open(encoding="utf8") as f:
        stages = list(csv.DictReader(f))
    data = json.loads((folder/"physical.json").read_bytes())
    rows = data["rows"] + data["references"]
    index = {(r["day"], r["arm"]):r for r in rows}
    colors = ["#445a78", "#547fa3", "#cf7740", "#007769"]
    available = {entry.name for entry in fontManager.ttflist}
    family = next((f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "PingFang SC")
                   if f in available), None)
    require(family is not None, "Chinese chart requires a CJK font")
    font = FontProperties(family=family)
    fig = plt.figure(figsize=(13.2, 7.5), facecolor="white")
    grid = fig.add_gridspec(2, 2, left=.12, right=.975, top=.829, bottom=.15, hspace=.59, wspace=.17)
    top = fig.add_subplot(grid[0, :])
    counts, labels = [], []
    for seed in (13, 14):
        for arm in "ABMQ":
            name = f"s{seed}_{arm}_mean"
            profile = [[int(r["replicas"]) for r in stages if r["arm"] == name and int(r["day"]) == day]
                       for day in (23, 26)]
            require(profile[0] == profile[1] and len(profile[0]) == 28, "Different cold counts")
            counts.append(profile[0])
            labels.append(f"{seed}    {arm}     {sum(profile[0]):3d}")
    cmap = ListedColormap(["#9e341f", "#f6d9bd", "#d9efe9", "#8bc8b5", "#3f907d", "#195664"])
    norm = BoundaryNorm([.5, 1.5, 3.5, 5.5, 8.5, 16.5, 32.5], cmap.N)
    top.imshow(counts, cmap=cmap, norm=norm, aspect="auto", interpolation="none")
    for i, row in enumerate(counts):
        for j, value in enumerate(row):
            top.text(j, i, value, color="white" if value == 1 or value > 8 else "#112f3b",
                     fontsize=9, va="center", ha="center")
    top.set_xticks(range(28))
    top.set_yticks(range(8), labels, fontfamily="monospace")
    top.tick_params(length=0, pad=6)
    top.axhline(3.5, color="white", lw=3)
    top.set_title("确定性部署    左侧为初始化、方案、总副本数    ·    各列为阶段编号    ·    红色表示仅有一份副本",
                  loc="left", fontproperties=font, fontsize=12, pad=12)
    for col, mode in enumerate(("mean", "sample")):
        ax = fig.add_subplot(grid[1, col])
        labels = [(13, 23), (13, 26), (14, 23), (14, 26)]
        for j, arm in enumerate("ABMQ"):
            values = [index[d, f"s{s}_{arm}_{mode}"]["penalized_ms"] for s, d in labels]
            bars = ax.bar(np.arange(4)+(j-1.5)*.2, values, .18, color=colors[j], zorder=3)
            ax.bar_label(bars, fmt="%.0f", padding=2+6*(j % 2), fontsize=7)
        ax.axhline(400, lw=1, ls="--", color="#333333", zorder=2)
        ax.set_xticks(range(4), [f"{s} / {d}" for s, d in labels])
        ax.tick_params(length=0, pad=6)
        ax.set_ylim(0, 5000)
        ax.set_title(("均值部署" if col == 0 else "首个预登记采样")+"    ·    全请求惩罚时延（ms）",
                     loc="left", fontproperties=font, fontsize=12)
        ax.grid(axis="y", color="#e2e6ea", zorder=0)
        ax.set_axisbelow(True)
    for ax in fig.axes:
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.text(.035, .95, "相同副本总数下，阶段分配与放置位置仍影响时延", fontsize=18,
             fontproperties=font, color="#103444")
    for j, title in enumerate(["A   原始评分", "B   仅去公共偏移", "M   旧评分匹配 Q 总量", "Q   递减边际计分"]):
        fig.text(.036+j*.23, .902, "■  "+title, color=colors[j], fontproperties=font, fontsize=12)
    fig.text(.12, .064, "横轴为初始化 / 日期序号。虚线为 400 ms。各柱均为独立 7200 秒主窗，冻结相同调度器，未训练。", fontproperties=font, fontsize=11)
    fig.savefig(target, dpi=150)
    plt.close(fig)
