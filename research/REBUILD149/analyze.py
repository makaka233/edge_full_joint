"""Read completed REBUILD149 observations without loading a simulator or policy."""
import csv
from decimal import Decimal, localcontext
from itertools import combinations, permutations
import json
from pathlib import Path

import numpy as np

ROOT = Path("runs/results/REBUILD149")
RUN = ROOT / "six-pairs"
EDGES = list(combinations(range(4), 2))
PAIRS = ["AB", "AC", "AD", "BC", "BD", "CD"]
OCCUPANCY = np.eye(4)[np.array(EDGES)].sum(1)
MATCH = np.array([[0, 5], [1, 4], [2, 3]])
TOL = 1e-10


def read(name):
    return json.loads((RUN / (str(name)+".json")).read_bytes())


def write_table(name, items):
    with (ROOT / (name+".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=items[0].keys())
        w.writeheader()
        w.writerows(items)


def project(y):
    # Least squares on six edges of K4. Complementary edges have equal residuals.
    # Remove the shared offset first. Work in units of the largest centered
    # observation for the two numerical identities, not for preference tests.
    centered = y-y[0]
    centered = centered - centered.mean()
    scale = max(1., np.max(np.abs(centered)))
    coef = np.linalg.lstsq(OCCUPANCY, centered/scale, rcond=None)[0]
    fitted = OCCUPANCY @ coef
    residual = centered/scale - fitted
    means = centered[MATCH].mean(1)
    np.testing.assert_allclose(residual[MATCH], np.repeat((means/scale)[:, None], 2, 1),
                               atol=1e-13, rtol=0)
    np.testing.assert_allclose(OCCUPANCY.T @ residual, 0, atol=1e-13, rtol=0)
    residual *= scale
    total = np.sum(centered**2)
    error = residual @ residual
    return dict(total=total, squared=error, fraction=None if total < TOL**2 else error/total,
                best=means.argmin(), gap=-means.min(),
                regret=y[fitted.argmin()]-y.min())


def check_interaction(rewards):
    """Six known outcomes only. Check derivatives at the uniform distribution."""
    # Each matching logit is shared by its two complementary pairs. A common
    # shift cancels. The three means therefore carry two independent contrasts.
    center = rewards.mean()
    contrasts = rewards[MATCH].mean(1) - center
    def expectation(logits):
        p = np.exp(logits)
        p /= p.sum()
        return p @ rewards[MATCH].mean(1)
    h = 1e-5
    grad = [(expectation(e*h)-expectation(-e*h))/(2*h) for e in np.eye(3)]
    np.testing.assert_allclose(grad, contrasts/3, rtol=1e-6, atol=1e-10)
    extra = np.zeros(6)
    extra[MATCH] = contrasts[:, None]
    coef = np.linalg.lstsq(OCCUPANCY, rewards, rcond=None)[0]
    np.testing.assert_allclose(OCCUPANCY @ coef + extra, rewards, atol=TOL, rtol=0)
    return np.linalg.norm(grad)


def flips(y):
    matrix = np.zeros((4, 4))
    for (i, j), v in zip(EDGES, y):
        matrix[i, j] = matrix[j, i] = v
    found = []
    for i, j in EDGES:
        k, l = [x for x in range(4) if x not in (i, j)]
        a, b = matrix[i, k]-matrix[j, k], matrix[i, l]-matrix[j, l]
        if a*b < 0:
            found.append((min(abs(a), abs(b)), "ABCD"[i]+"ABCD"[j], a, b))
    return max(found, default=(0., "", 0., 0.))


def crosscheck(items, case):
    """Alternative computation on the logged area and arrivals, in decimal units."""
    with localcontext() as ctx:
        ctx.prec = 45
        values = [Decimal(str(v["area"]))*1000/v["arrivals"] for v in items]
        pairs = {frozenset(k): v for k, v in zip(PAIRS, values)}
        def diff(a, b, partner):
            return pairs[frozenset((a, partner))]-pairs[frozenset((b, partner))]
        margin = max(min(diff(a, b, c), diff(b, a, d)) for a, b, c, d in permutations("ABCD"))
        mean = sum(values)/6
        groups = [(values[i]+values[5-i])/2 for i in range(3)]
        square = 2*sum((v-mean)**2 for v in groups)
        eps = Decimal("1e-8")
        assert abs(max(margin, 0)-Decimal(str(case["flip_ms"]))) < eps
        assert abs(square-Decimal(str(case["t_squared"]))) < eps*max(1, square)
        assert abs(mean-min(groups)-Decimal(str(case["t_gap"]))) < eps
        for t in (0, 1, 10, 50):
            assert (margin > t) == (case["flip_ms"] > t+TOL)


def observations(case):
    rows = read(case["seed"])
    assert len(rows) == 6
    native = np.unpackbits(np.frombuffer(bytes.fromhex(case["packed"]), np.uint8)).reshape(22, 32)
    common, by_time, items = None, {}, []
    for index, r in enumerate(rows):
        assert r["seed"] == case["seed"] and r["rep"] == index
        step, = r["steps"]
        f, a = step["risk"], step["report"]
        assert a["arrived"] == a["completed"]+a["pending"] == r["arrivals"]
        assert f["area"] == r["area"] and np.isclose(a["delay"]+a["age"], r["area"], rtol=1e-8)
        assert a["time"] == r["seconds"] and f["reason"] == r["reason"]
        assert bool(r["reason"]) == (r["status"] == "risk")
        assert r["reason"] or a["time"] == 7200
        assert common is None or common == step["stamp"]
        common = step["stamp"]
        endpoint = a["arrived"], step["fingerprint"]
        assert by_time.setdefault(a["time"], endpoint) == endpoint
        x = np.unpackbits(np.frombuffer(bytes.fromhex(step["packed"]), np.uint8)).reshape(22, 32)
        row = case["row"]
        assert np.array_equal(np.delete(x, row, 0), np.delete(native, row, 0))
        assert sorted(np.flatnonzero(x[row])) == sorted(
            [case["fixed"]]+[case["nodes"][p] for p in EDGES[index]])
        assert index or np.array_equal(native, x)
        items.append(dict(seed=r["seed"], model=case["source"], row=row+1, pair=PAIRS[index],
                          seconds=a["time"], reason=f["reason"], pending=a["pending"],
                          arrivals=a["arrived"], area=f["area"],
                          burden_ms=None if r["reason"] else 1000*r["area"]/r["arrivals"],
                          reward=0 if r["reason"] else 1/(1+r["area"]/880200),
                          cpu=step["cpu"]["busiest"], cpu_busy=step["cpu"]["busy"]/a["time"],
                          link=step["links"]["busiest"], link_busy=step["links"]["busy"]/a["time"]))
    return items


def summary(cases, reward=False):
    if not cases:
        return dict(n=0)
    prefix = "r_" if reward else "t_"
    def col(k):
        return np.array([c[prefix+k] for c in cases], float)
    sq, tot, gap = col("squared"), col("total"), col("gap")
    keep = np.arange(len(sq)) != sq.argmax()
    def ratio(a, b):
        return float(a/b) if b > TOL**2 else None
    out = dict(n=len(cases), pooled=ratio(sq.sum(), tot.sum()),
               excluding_largest=ratio(sq[keep].sum(), tot[keep].sum()),
               median_fraction=float(np.nanmedian(col("fraction"))) if np.any(tot > TOL**2) else None,
               gap_median=float(np.median(gap)), gap_mean=float(gap.mean()),
               gap_p90=float(np.quantile(gap, .9)), gap_mean_trimmed=float(np.sort(gap)[:-1].mean())
               if len(gap) > 1 else None,
               additive_miss=int((col("regret") > TOL).sum()))
    if not reward:
        out.update(reversal={str(t): int(sum(c["flip_ms"] > t+TOL for c in cases)) for t in (0, 1, 10, 50)},
                   range_median_ms=float(np.median([c["range_ms"] for c in cases])),
                   relative_gap_median=float(np.median([c["t_gap"]/c["mean_ms"] for c in cases])),
                   miss_over_10ms=int((col("regret") > 10).sum()),
                   pending_max=max(c["pending"] for c in cases),
                   gap_over_1ms=int((gap > 1).sum()), gap_over_10ms=int((gap > 10).sum()))
    return out


def plot(cases, items, out):
    """Choose the lower median among nonzero reversals in the subsecond panel."""
    import os
    os.environ["MPLCONFIGDIR"] = str((ROOT / "mpl").resolve())
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    plt.rcParams.update({"font.family": ["Microsoft YaHei", "DejaVu Sans"],
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.spines.bottom": False,
                         "axes.unicode_minus": False, "font.size": 10})
    flips_only = sorted((c for c in cases if c["flip_ms"] > TOL and c["max_ms"] < 1000),
                        key=lambda c: (c["flip_ms"], c["seed"]))
    if not flips_only:
        return
    c = flips_only[(len(flips_only)-1)//2]
    ex = {o["pair"]: o["burden_ms"] for o in items if o["seed"] == c["seed"]}
    alt = [a for a in "ABCD" if a not in c["compare"]]
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.4, 5.9), gridspec_kw={"width_ratios": [1, 1.35]})
    fig.subplots_adjust(top=.72, bottom=.25, left=.075, right=.96, wspace=.36)
    fig.text(.055, .91, "REBUILD149    另一个副本的位置会改变选址偏好吗？", fontsize=18, weight="bold")
    fig.text(.055, .835, "同场景、同请求、同一阶段三份副本。固定一份和其他 21 个阶段，比较剩余两份在四个位置上的六种搭配。", fontsize=11)
    teal, brick = "#00716c", "#b34621"
    for a, color in zip(c["compare"], (teal, brick)):
        y = [ex["".join(sorted([a, b]))] for b in alt]
        left.plot([0, 1], y, lw=2.8, marker="o", ms=7, color=color)
        for x, v in enumerate(y):
            left.annotate(f"{a}  {v:.2f}" if not x else f"{v:.2f}  {a}", (x, v),
                          xytext=(10 if x else -10, 0), textcoords="offset points",
                          color=color, ha="left" if x else "right", va="center", weight="bold")
    left.set_xlim(-.55, 1.55)
    left.margins(y=.22)
    left.set_xticks([0, 1], [f"搭配 {a}（节点 {c[a]}）" for a in alt])
    left.set_ylabel("首期每个到达请求分摊的时间（毫秒）")
    left.set_title(f"场景 {c['seed']}    第 {c['row']} 行    固定节点 {c['fixed']}",
                   loc="left", pad=18, weight="bold", fontsize=11)
    left.grid(axis="y", alpha=.18)
    left.text(.5, -.22, "    ".join(f"{a} 为节点 {c[a]}" for a in c["compare"]),
              ha="center", transform=left.transAxes)
    panels = ["full", "below10", "below1"]
    for k, (key, label, color) in enumerate(zip(panels, ["全部走满", "六图均低于 10 秒", "六图均低于 1 秒"],
                                                ["#36485b", "#457eac", teal])):
        v = out["time"][key]
        pos = np.arange(4)+(k-1)*.25
        values = list(v["reversal"].values())
        right.bar(pos, np.array(values)*100/v["n"], width=.23, color=color, label=f"{label}（{v['n']}）")
        for x, a in zip(pos, values):
            right.text(x, 100*a/v["n"]+2, str(a), ha="center", fontsize=9, color=color)
    right.set_title("两种搭配下优劣反转的场景占比", pad=18, weight="bold", fontsize=11)
    right.set_xticks(range(4), ["任意反转", "均超 1 ms", "均超 10 ms", "均超 50 ms"])
    right.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    right.set_ylim(0, 110)
    right.grid(axis="y", alpha=.14)
    right.legend(loc="upper center", bbox_to_anchor=(.5, -.13), frameon=False, ncol=3, fontsize=8)
    fig.text(.055, .05, "左图取六图均低于一秒且发生反转的场景，按反转幅度排序取中间样本。右图柱顶为场景数，各组有重叠。只观察首个两小时，未测长期结清时延。", fontsize=9)
    fig.savefig(ROOT / "interaction.png", dpi=150)
    plt.close(fig)
    out["example"] = dict(seed=c["seed"], pair=c["compare"], ms=ex)


def main():
    status, meta = read("status"), read("protocol")
    assert __debug__ and status["state"] == "done"
    assert len(meta["plan"]) == len({r["seed"] for r in meta["plan"]})
    assert status["completed"] == status["reserved"] == 6*len(meta["plan"])
    assert meta["pairs"] == [list(p) for p in EDGES]
    # SHA-256 of the retired pairs.py at d431fe78, indexed in runs/archive/PATH_INDEX.csv.
    assert meta["version"]["audit"] == "b45a55f85ea981325af7e1effcc5b73b9728c8b420aae5fe44c359e4af15b477"
    cases, raw = [], []
    for c in meta["plan"]:
        o = observations(c)
        raw.extend(o)
        risk = sum(bool(v["reason"]) for v in o)
        item = dict(seed=c["seed"], source=c["source"], row=c["row"]+1, fixed=c["fixed"],
                    **dict(zip("ABCD", c["nodes"])), risks=risk, pending=max(v["pending"] for v in o))
        # Use negative reward because project() uses minimization throughout.
        rewards = np.array([v["reward"] for v in o])
        item["uniform_grad"] = check_interaction(rewards)
        rr = project(-rewards)
        item.update({"r_"+k: v for k, v in rr.items()})
        if not risk:
            y = np.array([v["burden_ms"] for v in o])
            item.update({"t_"+k: v for k, v in project(y).items()})
            margin, pair, a, b = flips(y)
            item.update(min_ms=y.min(), max_ms=y.max(), mean_ms=y.mean(), range_ms=np.ptp(y), flip_ms=margin,
                        compare=pair, difference1=a, difference2=b)
            crosscheck(o, item)
        cases.append(item)
    full = [c for c in cases if not c["risks"]]
    fast = [c for c in full if c["max_ms"] < 1000]
    groups = dict(full=full, below10=[c for c in full if c["max_ms"] < 10000], below1=fast)
    for m in (148101, 148102):
        groups[str(m)] = [c for c in full if c["source"] == m]
    out = dict(version=meta["version"]["commit"], run=status, laws=meta["laws"],
               sources=meta["counts"], risks=sum(c["risks"] for c in cases),
               mixed_risk=sum(0 < c["risks"] < 6 for c in cases),
               reward=summary(cases, True), time={k: summary(g) for k, g in groups.items()})
    keys = dict.fromkeys(k for c in cases for k in c)
    write_table("contexts", [keys | c for c in cases])
    write_table("placements", raw)
    plot(full, raw, out)
    text = json.dumps(out, indent=2, allow_nan=False)
    (ROOT/"summary.json").write_text(text, encoding="utf8")
    print(text)


if __name__ == "__main__":
    main()
