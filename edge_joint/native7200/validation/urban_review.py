"""Recompute two independent days from sealed ledgers, counting real runs once."""
import csv

from ..configuration import digest
from .city_e import read
from .city_e_review import per_arm
from .environment_b import dump, table
from .environment_b_pair import require
from .prototype_report import check_files, difference

HARDWARE = 2026122501
CASES = ((23, 20270211), (26, 20270212))
FULL = ("A", "C1", "C5", "C9")
STATIC = FULL + ("B", "D1", "D5", "D9")


def _contrasts(tag, arms, aliases):
    """The hindsight static winner is used only as an evaluation reference."""
    labels = {k: arms[v] for k, v in aliases.items()}
    for name, choices in (("full", FULL), ("best", STATIC)):
        labels[name] = max((labels[k] for k in choices), key=lambda r: r["reward"])
    for a, b in (("D","best"), ("D","B"), ("C","full"), ("D","C"), ("best","full"), ("D","D1")):
        x, y = labels[a], labels[b]
        if x["completed_ms"] is None or y["completed_ms"] is None:
            result = difference(*(dict(z, p99_completed_ms=float("nan")) for z in (x, y)))
            result["p99_saved_ms"] = completed = None
        else:
            result = difference(x, y)
            completed = y["completed_ms"] - x["completed_ms"]
        yield dict(**tag, pair=a+"_vs_"+b, challenger=x["arm"], reference=y["arm"],
                   arrived=x["arrived"], D_share_pct=labels["D"]["share_pct"],
                   **result, completed_saved_ms=completed,
                   **{k+"_saved_ms": y[k+"_ms"]-x[k+"_ms"]
                      for k in ("cpu", "wireless", "access", "inter", "penalty")},
                   **{"delta_"+k: x[k]-y[k] for k in ("total_cost", "changes", "end_active", "tail_active")})


def _validate(plans, aliases, names):
    require(set(aliases) == set(STATIC) | {"C","D"} and
            set(aliases.values()) == set(plans) == set(names) and len(plans) == len(names),
            "Unknown alias or missing arm")
    for a in STATIC:
        seq = plans[aliases[a]]
        require(len(seq) == 12 and len(set(seq)) == 1, "Moving static control")
    for a in "CD":
        require(plans[aliases[a]] == [plans[aliases[a+str(i)]][0] for i in (1,5,9) for _ in range(4)],
                "Static snapshot differs from executed block")


def _plot(out, periods, primary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with plt.rc_context({"font.family":"Microsoft YaHei", "axes.unicode_minus":False}):
        fig, axes = plt.subplots(2, 2, figsize=(12, 6.6), layout="constrained")
        for col, item in enumerate(primary):
            rows = [r for r in periods if r["key"] == item["key"]]
            d, best = item["challenger"], item["reference"]
            for ax, field, label in zip(axes[:,col], ("reward","penalized_ms"),
                                        ("原始 Reward", "全请求惩罚时延（ms）")):
                def series(arm):
                    return [r[field] for r in rows if r["arm"] == arm]
                steps = range(1,13)
                for arm in sorted({r["arm"] for r in rows}-{d, best}):
                    ax.plot(steps, series(arm), color="#a8b6c5", lw=.9)
                ax.plot(steps, series(best), color="#bd481d", lw=2.4, label="最佳常驻 "+best)
                ax.plot(steps, series(d), color="#075e76", ls="--", marker=".", lw=1.7, label="D")
                ax.set(xticks=range(1,13), ylabel=label)
                ax.grid(alpha=.2)
            axes[0,col].set_title(f"第 {item['day']} 日    需求 {item['key']}")
            axes[0,col].legend(fontsize=9)
            axes[1,col].set_xlabel("GS（每期 2 小时）")
        fig.suptitle("城市留出日逐期实测    灰线为其他实际运行轨迹")
        try:
            with (out/"raw.png").open("xb") as f:
                fig.savefig(f, dpi=150)
        finally:
            plt.close(fig)


def review(src, out):
    receipt = read(src/"receipt.json")
    files = receipt["hashes"]
    check_files(src, files, {f"{HARDWARE}/{k}/hashes.json" for _, k in CASES})
    daily, periods, pairs = [], [], []
    unique = 0
    for day, key in CASES:
        tag = dict(hardware=HARDWARE, day=day, key=key)
        folder = src/str(HARDWARE)/str(key)
        seals = read(folder/"hashes.json")
        check_files(folder, seals, {"input.json","plans.json","execution.json","verified.json","periods.csv"})
        require("aliases.json" in seals or f"{HARDWARE}/{key}/aliases.json" in files, "Unsealed aliases")
        info, plans, aliases, counts, v = [read(folder/(k+".json")) for k in
                                           ("input","plans","aliases","execution","verified")]
        names = counts["arms"]
        _validate(plans, aliases, names)
        require((info["day_offset"], info["key"]) == (day,key) and v["status"] == "PASS"
                and v["request_sha256"] == counts["fingerprint"] == info["abi_sha256"]
                and set(v["arms"]) == set(names) and counts["unique"] == v["target_requests"]
                and counts["requests"] == len(names)*counts["unique"]
                and counts["fresh_gs"] == counts["gs"] == 12*len(names), "Day identity or budget")
        unique += counts["unique"]
        with (folder/"periods.csv").open(encoding="utf8", newline="") as f:
            raw = list(csv.DictReader(f))
        require(len(raw) == counts["gs"], "Missing or extra windows")
        arms = {}
        for name in names:
            group = [r for r in raw if r["arm"] == name]
            summary, detail = per_arm(dict(**tag, arm=name), v["arms"][name], group)
            require(summary["arrived"] == counts["unique"] and [r["arrived"] for r in detail] ==
                    [r["count"] for r in info["records"][:12]], "Arrival counts")
            arms[name] = dict(summary, is_D=name == aliases["D"],
                              aliases="|".join(k for k,vv in aliases.items() if vv == name))
            periods.extend(dict(r, holding=float(s["holding"]), switch=float(s["switch"]),
                                active=s["active"], replicas=s["replicas"], changed_bits=s["changed_bits"])
                           for r,s in zip(detail,group,strict=True))
        daily.extend(arms.values())
        pairs.extend(_contrasts(tag, arms, aliases))
    require(receipt["gs"] == len(periods) and receipt["updates"] == 0, "Unexpected totals")
    primary = [r for r in pairs if r["pair"] == "D_vs_best"]
    scores = sum(r["positive_and_10ms"] for r in primary)
    for name, rows in (("daily",daily),("periods",periods),("contrasts",pairs)):
        table(out/(name+".csv"), rows)
    _plot(out, periods, primary)
    dump(out/"review.json", dict(source=receipt["commit"], run_sha256=digest(src/"receipt.json"),
         physical_gs=len(periods), distinct_target_requests=unique,
         physical_target_requests=sum(x["arrived"] for x in daily), updates=0,
         primary_pass=scores == len(CASES), qualified_groups=scores,
         D_share_pct={str(r["key"]):r["D_share_pct"] for r in primary},
         hashes={p.name:digest(p) for p in sorted(out.iterdir()) if p.is_file()}))
