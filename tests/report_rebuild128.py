"""Rebuild the published REBUILD128 tables from local records only."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training.adaptive_run import periods, quality
from training.agent_d_run import compare, sha
from training.deployment_feedback import outcome
from training.placement_run import ROOT, ORIGINS, read, software
from training.placement_study import TEST


def table(out, headers, rows):
    out.extend(["", "|"+"|".join(map(str, headers))+"|", "|"+"---|"*len(headers)])
    for row in rows:
        assert len(row) == len(headers)
        out.append("|"+"|".join(map(str, row))+"|")
    out.append("")


def old_pairs(out, meta):
    data = read(ROOT/"old.json")
    pairs = defaultdict(list)
    all_models = defaultdict(list)
    for c in data["checks"]:
        x = c["result"]
        assert not x["reason"] and abs(x["area"]/x["n"]-x["d"]) < 1e-9
        key = c["seed"], c["period"]
        pairs[c["model"], key].append(x["d"])
        all_models[key].append(x)
    assert len(pairs) == 116 and len(all_models) == 58
    assert all(len(v) == 2 for v in pairs.values())
    assert all(len(v) == 4 and len({(x["fingerprint"], x["n"]) for x in v}) == 1
               for v in all_models.values())
    assert data["digest"] == meta["old"]["digest"]
    assert max(c["error"] for c in data["checks"]) == meta["old"]["error"] < 1e-8
    out.extend(["## 旧断点上的重复抽样", "",
                "沿用 127 的独立场景。表中单位为断点，每个模型每处两张图。末列属于仅一次达标的子集。"])
    rows = []
    for m in ORIGINS:
        v = [ds for (model, _), ds in pairs.items() if model == m]
        rows.append([m, len(v), sum(max(x)<1 for x in v),
                     sum(min(x)<1<=max(x) for x in v), sum(min(x)>=1 for x in v),
                     sum(min(x)<1 and max(x)>=10 for x in v)])
    table(out, ["初始化","断点","都达标","仅一次","都未达标","达标与严重并存"], rows)
    out.append("下列为至少一次未达标的断点。各格列出该生成器两次单期分摊秒数，顺序与抽样顺序一致。")
    table(out, ["场景","已运行期数",*ORIGINS],
          [[k[0], k[1], *[" / ".join(f"{d:.5f}" for d in pairs[m, k]) for m in ORIGINS]]
           for k in sorted(all_models) if max(x["d"] for x in all_models[k]) >= 1])
    out.append(f'复算 {len(data["checks"])} 张图，整图对数概率最大绝对误差 {meta["old"]["error"]:.3g}。'
               f'127 原始数据合并 SHA-256 `{data["digest"]}`。')


def verify(data, seeds, h):
    rows = data["rows"]
    assert [r["seed"] for r in rows] == seeds
    for r in rows:
        z = outcome(r["steps"], h)
        assert z.failure is not None and (r["status"], r["f"], r["n"], r["area"], r["pending"]) == (
            z.status, z.failure, z.arrivals, z.area, z.pending)
        assert all(s["lp"] <= 1e-9 and np.isfinite(s["lp"]) for s in r["steps"])
    assert quality(rows) == data["metrics"]
    return rows


def good(d):
    return d is not None and d < 1


def totals(rows):
    per = [periods(r) for r in rows]
    later = [x for p in per for x in p[1:]]
    q = quality(rows)
    return [len(rows), q["first"], f"{sum(map(good,later))}/{len(later)}", q["continuous"],
            q["severe"], q["failed"], max(r["pending"] for r in rows)]


def training(out, paths):
    out.extend(["", "## 三期训练", "",
                "首期、连续三期、严重和停算列按轨迹计。后续达标按实际调用数计，包含触发停算的调用。"
                "最大在途取每条轨迹结束或停算时的数值。梯度列为历史和接入网络合计梯度范数大于 1e-12 的批数。"])
    records, summary, calls, errors, updates = {}, [], 0, [], 0
    totals_by_model, stopped = [], []
    for m in ORIGINS:
        blocks = []
        for j in range(24):
            path = ROOT/str(m)/f"train-{j+1:03d}.json"
            paths.append(path)
            data = read(path)
            a = 128790001+8*j
            rows = verify(data, list(range(a, a+8)), 3)
            records[m,j] = rows
            calls += sum(len(r["steps"]) for r in rows)
            stats = data["stats"]
            errors.append(stats["error"])
            updates += stats["updated"]
            blocks.append(stats)
            if (j+1)%8 == 0:
                part = [r for t in range(j-7, j+1) for r in records[m,t]]
                summary.append([m, f"{j-6}–{j+1}", *totals(part),
                                sum(b["history_grad"]>1e-12 for b in blocks[-8:]),
                                sum(b["norms"][2]>1e-12 for b in blocks[-8:])])
        all_rows = [r for t in range(24) for r in records[m,t]]
        q = quality(all_rows)
        totals_by_model.append([m, q["continuous"], q["severe"], q["failed"], q["high"],
                                *(sum(b["norms"][i]>1e-12 for b in blocks) for i in range(3))])
        for r in all_rows:
            if r["f"]:
                d = periods(r)[0]
                stopped.append([m, r["seed"], len(r["steps"]), "停" if d is None else f"{d:.4f}",
                                r["steps"][0]["report"]["pending"], r["pending"]])
    for j in range(24):
        compare(*(records[m,j] for m in ORIGINS))
    table(out, ["初始化","批次","轨迹","首期达标","后续达标","连续三期","严重","停算","最大在途","历史梯度","达标数梯度"], summary)
    out.append("达标数梯度同样按范数大于 1e-12 计。该列为零时仍可能有时延或风险梯度。")
    out.append("每组共 192 条训练轨迹，末三列按 24 个批次中各方向归一化前梯度范数大于 1e-12 的批数计。")
    table(out, ["初始化","连续三期","严重","停算","走满且末期在途至少 73,350","停算梯度","时延梯度","达标数梯度"], totals_by_model)
    out.append("训练中触发风险停算的全部轨迹如下。")
    table(out, ["初始化","场景","停算期","首期分摊秒数","首期末在途","停算时在途"], stopped)
    return calls, max(errors), updates


def verdict(a, b, c):
    return (not c["new"] and b["severe"] <= a["severe"]
            and b["continuous"] > a["continuous"]
            and c["time"][0] is not None and c["time"][1] < c["time"][0])


def times(rows):
    if not rows:
        return ["—"]*4
    reports = [r["steps"][-1]["report"] for r in rows]
    return [f'{sum(r["delay"] for r in reports)/sum(r["completed"] for r in reports):.6f}',
            f'{sum(r["area"] for r in rows)/sum(r["n"] for r in rows):.6f}',
            f'{np.median([r["area"]/r["n"] for r in rows]):.6f}',
            sum(r["pending"] for r in rows)]


def per_scene(row):
    seq = ["停" if d is None else f"{d:.4f}" for d in periods(row)]
    return [" · ".join(seq), *(times([row])[:2] if not row["f"] else ["—", "—"]), row["pending"]]


def exposure(rows):
    """Tail contribution is a partition of observed time, not causal attribution."""
    all_steps = 0
    same = 0
    large = 0
    severe_after_good = 0
    total = extreme = 0.
    for row in rows:
        ds = periods(row)
        steps = row["steps"]
        all_steps += len(steps)
        same += sum(a["packed"] == b["packed"] for a,b in zip(steps, steps[1:]))
        severe_after_good += sum(good(d) and (n is None or n >= 10) for d,n in zip(ds, ds[1:]))
        if row["f"]:
            continue
        total += row["area"]
        last = 0.
        for d, step in zip(ds, steps):
            area = step["risk"]["area"]
            if d is not None and d >= 10:
                large += 1
                extreme += area-last
            last = area
    return [all_steps, same, severe_after_good, large, f"{100*extreme/total:.2f}%" if total else "—"]


def evaluation(out, meta, paths):
    out.extend(["", "## 六期独立检验", "",
                "初始和末批都由外部逐期调用。后续达标分母为实际发起的第 2 至 6 次调用。"
                "停算计入严重，未运行的期不填值。最大在途取结束或停算时的数值。"])
    scores, means, results, records, details = [], [], [], {}, []
    calls, error = 0, 0.
    for m in ORIGINS:
        for j in (0, 24):
            path = ROOT/str(m)/f"eval-{j:03d}.json"
            paths.append(path)
            data = read(path)
            assert data["step"] == j
            rows = records[m,j] = verify(data, TEST, 6)
            scores.append([m, j, *totals(rows)])
            calls += sum(len(r["steps"]) for r in rows)
            error = max(error, data["error"])
            full = [r for r in rows if not r["f"]]
            means.append([m, j, "该版走满", len(full), *times(full)])
            for r in rows:
                d = periods(r)
                idx = next((i for i,x in enumerate(d) if x is None or x >= 10), None)
                if idx is not None:
                    prev = r["steps"][idx-1]["report"] if idx else dict(pending=0,delay=0,completed=0)
                    after = r["steps"][idx]["report"]
                    count = after["completed"]-prev["completed"]
                    mean = (after["delay"]-prev["delay"])/count if count else None
                    details.append([m,j,r["seed"],idx+1,prev["pending"],after["pending"],
                                    "停" if d[idx] is None else f"{d[idx]:.5f}",
                                    "—" if mean is None or d[idx] is None else f"{mean:.5f}",
                                    max(s["report"]["pending"] for s in r["steps"])])
        a, b = records[m,0], records[m,24]
        c = compare(a,b)
        assert c == meta["eval"][str(m)]
        for j, group in ((0,a),(24,b)):
            common = [r for x,y,r in zip(a,b,group) if not x["f"] and not y["f"]]
            means.append([m,j,"共同走满",len(common),*times(common)])
        ok = verdict(quality(a),quality(b),c)
        results.append([m, len(c["new"]),len(c["fixed"]),c["same"],c["improved"],
                        sum(quality([x])["continuous"] and not quality([y])["continuous"] for x,y in zip(a,b)),
                        sum(quality([y])["continuous"] and not quality([x])["continuous"] for x,y in zip(a,b)),
                        "通过" if ok else "未通过"])
    for j in (0,24):
        compare(*(records[m,j] for m in ORIGINS))
    table(out, ["初始化","批次","轨迹","首期达标","后续达标","连续六期","严重","停算","最大在途"], scores)
    out.append("已完成均值以完成请求数加权，分摊均值以到达请求数加权，时延单位为秒。中位数按场景的六期分摊值计算。末列是这些场景结束时的在途请求数之和。")
    table(out, ["初始化","批次","样本","场景数","已完成均值","分摊均值","分摊中位数","期末在途合计"], means)
    out.append("同场景配对。降低按共同走满的场景中分摊时延严格降低计，失去和新增均指连续六期达标。判定按预先约定的四项条件。")
    table(out, ["初始化","新增停算","解除停算","共同走满","降低","失去达标","新增达标","判定"], results)
    out.extend(["## 补充描述", "",
                "相邻同图为整张矩阵一致的相邻期对数。达标后严重指前一期达标、下一期达到 10 秒或停算的次数。"
                "最后两列仅在各版自身走满六期的场景内统计，分别为达到 10 秒的期数及这些期的已发生时延增量占比。"
                "包含遗留请求的影响，不用于判定通过。"])
    table(out, ["初始化","批次","调用","相邻同图","达标后严重","达到 10 秒的期数","时延占比"],
          [[m,j,*exposure(rows)] for (m,j),rows in records.items()])
    out.extend(["## 严重轨迹首次达到严重标准时的在途变化", "",
                "列出每条严重轨迹第一次达到 10 秒或停算的期。最大值只在各期末或停算点取，不代表期内峰值。"])
    table(out, ["初始化","批次","场景","首次严重期","期初在途","本期结束在途","本期分摊秒数","本期完成请求平均秒数","最大在途"], details)
    out.extend(["## 逐场景核对", "", "每行从空起点开始。分期值为当期已发生时延增量除以当期到达数。停算行保留停算时在途数，不填全窗均值。"])
    for m in ORIGINS:
        out.append(f"### 初始化 {m}")
        table(out, ["场景","批次","各期分摊秒数","已完成均值","分摊均值","结束在途"],
              [[seed,j,*per_scene(records[m,j][i])] for i,seed in enumerate(TEST) for j in (0,24)])
    return calls, error


def main():
    if not __debug__:
        raise RuntimeError("enable assertions")
    meta = read(ROOT/"manifest.json")
    assert meta["done"] and meta["software"] == software()
    assert meta["entry"] == sha(Path("training/placement_study.py"))
    out = ["# REBUILD128　统计证据", "", f'运行提交 `{meta["sha"]}`。'
           "统计判据见[预先冻结的协议](PROTOCOL.md)。本表由[离线脚本](../../tests/report_rebuild128.py)生成。", ""]
    paths = [ROOT/"manifest.json",ROOT/"old.json"]
    old_pairs(out, meta)
    train, err, updates = training(out, paths)
    test, err2 = evaluation(out, meta, paths)
    assert train+test == meta["calls"] <= 1536
    assert max(err, err2) < 1e-8 and updates == meta["updates"] <= 48
    assert meta["value_steps"] == 480 and meta["seconds"] < 2700 and meta["size"] < 500000000
    out.extend(["## 运行校验", "",
                f'训练推进 {train} 次，独立检验 {test} 次。策略更新 {updates} 次，价值更新 {meta["value_steps"]} 次。'
                f'两部分整图对数概率复算最大绝对误差分别为 {err:.3g}、{err2:.3g}。'
                f'从实验入口计时 {meta["seconds"]:.1f} 秒，末次清单记录 {meta["size"]} 字节。', "",
                "首批已观测完整期的分摊时延方差按模型顺序为 "+"、".join(f"{v:.8f}" for v in meta["first_variance"])+" 平方秒。"])
    checkpoints = [ROOT/str(m)/f"policy-{j:03d}.pt" for m in ORIGINS for j in (0,24)]
    for m in ORIGINS:
        latest = read(ROOT/str(m)/"latest.json")
        assert latest["file"] == "policy-024.pt" and latest["sha"] == sha(ROOT/str(m)/latest["file"])
    table(out, ["文件","SHA-256"], [[p.relative_to(ROOT).as_posix(),f"`{sha(p)}`"] for p in checkpoints])
    lines = sorted(f"{p.relative_to(ROOT).as_posix()} {sha(p)}\n" for p in paths)
    digest = sha256("".join(lines).encode()).hexdigest()
    out.append(f"清单、旧图复核、48 个训练批和 4 个检验文件共 {len(lines)} 个 JSON。"
               "逐行写相对路径、空格、文件 SHA-256 和换行符 LF，路径分隔符为正斜杠，按行排序并拼接。"
               f"合并 SHA-256 为 `{digest}`。")
    Path("research/REBUILD128/EVIDENCE.md").write_bytes(("\n".join(out)+"\n").encode("utf8"))


if __name__ == "__main__":
    main()
