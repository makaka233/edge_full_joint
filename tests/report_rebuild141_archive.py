"""REBUILD141 pre-study. Read only the recorded paths, no forward pass or simulation."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from report_rebuild140 import ROOT, TEST, SEEDS, prev, unpack, table, check_archive, reward

OUT = Path("research/REBUILD141")
PRIOR = "c4e1c7a4b1fc013dd801fe971422dc886d7c24c3cc0000a8b879b8e2de947f22"


def conditional(paths):
    a = np.asarray([step for t in paths for step in t["steps"] if step[0]>1])
    n,p,chosen = a.T
    assert np.all((p>0)&(p<1)) and np.isin(chosen,[0,1]).all()
    entropy = -(p*np.log2(p)+(1-p)*np.log2(1-p))
    return [len(p),f"{entropy.mean():.4f}",100*(np.maximum(p,1-p)>=.99).mean(),
            100*(np.maximum(p,1-p)>=.999).mean(),100*chosen.mean(),
            f"{(p*(1-p)).mean():.4f}"]


def prefix(before,after):
    differences = []
    for left,right in zip(before["steps"],after["steps"],strict=True):
        assert left[0]==right[0]
        if left[0]==1:
            continue
        p,q = left[1],right[1]
        d = abs(p-q)
        differences.append([d,int((p-.5)*(q-.5)<0),int(left[2]!=right[2])])
        if left[2]!=right[2]:
            break
    return differences


def train(records):
    rows,weights = [],[]
    for m in SEEDS:
        full = [d["runs"][str(m)] for d in records]
        diffs = []
        for start in range(0,32,8):
            part = full[start:start+8]
            paths = [tr for run in part for tr in run["paths"]]
            samples = [r for run in part for r in run["rows"]]
            assert len(samples)==len(paths)==128
            layouts = np.stack([unpack(t["layers"][-1]) for t in paths])
            assert all(t["layers"][-1]==r["steps"][0]["packed"] for t,r in zip(paths,samples))
            distance = np.sum(layouts[::2]!=layouts[1::2],axis=(1,2))/2
            assert np.array_equal(layouts[::2].sum(2),layouts[1::2].sum(2))
            diff = np.abs(np.diff(np.array(list(map(reward,samples))).reshape(-1,2),axis=1)).ravel()
            np.testing.assert_allclose(diff.reshape(8,8).mean(1),[a["learning"]["adv"] for a in part])
            diffs.extend(diff)
            rows.append([m,f"{start+1}–{start+8}",*conditional(paths),
                         distance.mean(),int((distance==0).sum()),f"{np.median(diff):.5f}"])
        d = np.array(diffs)
        weights.append([m,len(d),f"{np.median(d):.5f}",f"{d.mean():.5f}",100*np.sort(d)[-13:].sum()/d.sum(),
                        int((d==0).sum()),int(sum(r["learning"]["norms"][1]>1 for r in full))])
    return rows,weights


def compare(test):
    rows,shifts,rare = [],[],[]
    for m in SEEDS:
        paths = [[e["paths"][f"{m}-{name}"] for e in test] for name in ("flow","trained")]
        for name,group in zip(("冻结","续训"),paths):
            rows.append([m,name,*conditional(group)])
        pairs = list(zip(*paths))
        common = np.array([s for l,r in pairs for s in prefix(l,r)])
        differences = [int(l["layers"][-1]!=r["layers"][-1]) for l,r in pairs]
        shifts.append([m,len(common),f"{100*common[:,0].mean():.4f}",
                       f"{100*np.quantile(common[:,0],.95):.4f}",int(common[:,1].sum()),
                       int(common[:,2].sum()),sum(differences),len(differences)-sum(differences)])
        for l,r in pairs:
            assert l["rep"]==r["rep"]==2
        for e,(l,r) in zip(test,pairs):
            a,b = (e["rows"][f"{m}-{tag}"] for tag in ("flow","trained"))
            if a["f"] or a["area"]>=10*a["n"]:
                dif = np.array(prefix(l,r))
                rare.append([a["seed"],m,1000*a["area"]/a["n"],1000*b["area"]/b["n"],
                             int(dif[:,2].sum()),100*max(dif[:,0])])
    return rows,shifts,rare


def main():
    check_archive()
    meta = prev.read(ROOT/"manifest.json")
    files = [p for p in ROOT.rglob("*") if p.suffix in (".pt",".json",".npz") and p.name!="manifest.json"]
    assert meta["done"] and meta["digest"]==PRIOR==prev.digest(ROOT,files)
    data = [prev.read(ROOT/f"train-{i:02}.json") for i in range(1,33)]
    test = [prev.read(ROOT/f"test/{s}.json") for s in TEST]
    early = []
    for m in SEEDS:
        h = prev.read(ROOT.parent/f"REBUILD139/{m}-flow/training.json")
        assert h["updates"]==960 and h["done"] and len(h["history"])==16
        for j in (0,3,7,11,15):
            loss,flow,_,hit = h["history"][j][:4]
            early.append([m,j+1,(j+1)*60,f"{-loss:.6f}",f"{flow:.4f}",hit*100])
    learn,weights = train(data)
    hold,change,rare = compare(test)
    head = "编号 分组 可选步 条件熵 99%以上 99.9%以上 接受率% 平均斜率"
    lines = [
        "# REBUILD141　既有策略是否迅速收敛",
        "只复算 139 与 140 已存记录。没有新增模型前向、环境推进或训练。"
        "时间口径均为实测两小时分摊，独立场景数为 192。三个编号共享场景。",
        "## 学习起点",
        "139 使用 480 个旧场景，每遍 60 次更新，16 遍共 960 次。"
        "各遍数值为一遍内各批更新前的均值，记录的是训练样本上的期望回报增益、流量误差和选快概率。"
        "未在同一未见集测过全部时点。不能从这些点推断首次泛化时间。",
        table("编号 遍 累计更新 期望增益 流量误差 选快%",early),
        "## 续训时每个提议有多确定",
        "对有替代项的节点对，令 p 为网络接受给定合法提议的概率。条件熵为 "
        "−p log₂ p−(1−p) log₂(1−p)，单位比特。最大值为 1。两列高概率占比按 max(p,1−p) 统计，单位为百分比。"
        "接受率为实际选择替代分配的比例。平均斜率为 p(1−p) 均值，只对应 sigmoid 对其输入的导数，不能当作完整参数梯度。"
        "这里不包含提议抽样和配对顺序的不确定性。训练同场景两条路径独立配对、提议及抽样，"
        "两张终图相差的副本数为矩阵差异单元数的一半。各段训练场景不同。",
        table(head+" 相差副本 同图对 回报差中位数",learn),
        "## 训练回报差的集中程度",
        "每组 256 对，两条路径回报差取绝对值。最大 13 对约占样本 5%。"
        "最后一列为 32 批中注意力参数组裁剪前梯度范数超过 1 的批数，含流量辅助损失。回报差占比并非梯度贡献占比。",
        table("编号 对 中位数 均值 最大13对占比% 零差对 注意力超限批",weights),
        "## 同一批独立场景的起止对比",
        table(head,hold),
        "固定同一配对与随机数，只比较分叉前至首次不同选择为止有替代项的共同步骤。"
        "均值和 P95 为接受概率绝对变化，单位为百分点。翻转指跨过 50% 的可比步骤。"
        "首次分叉按轨迹计。路径越早分叉，可比步越少，不能解释为全部状态的策略差异。",
        table("编号 可比步 均值 P95 翻转 首次分叉 终图改变 终图相同",change),
        "## 全部冻结流量组严重样本",
        "最后一列为可比前缀上最大的接受概率变化，单位为百分点。没有对未执行的替代图补算时延。",
        table("场景 编号 冻结ms 续训ms 分叉 最大变化",rare),
        f"140 记录摘要 `{PRIOR}`。计算方式见 [140 证据](../REBUILD140/EVIDENCE.md)。"]
    OUT.mkdir(exist_ok=True)
    (OUT/"ARCHIVE.md").write_text("\n\n".join(lines)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
