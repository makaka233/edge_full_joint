"""REBUILD138. Paired policy, directional and generalization checks from stored outputs."""
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from report_rebuild137 import rank,by_scene,perf,comparison,mix,sensitivity,precision,table
from training.placement_visibility import (REPLAY,DATA,FRESH,OLD,MODELS,ROOT,read,sha,
                                            digest,archive,match)
from training.placement_terminal import choices,reward,TRAIN
from training.placement_readout import ARMS

OUT = Path("research/REBUILD138")
BATCHES = [("首批",FRESH[:96]),("追加一",FRESH[96:192]),("追加二",FRESH[192:288]),
           ("追加三",FRESH[288:]),("追加合计",FRESH[96:]),("合并",FRESH)]


def samples(seeds):
    data = []
    for s in seeds:
        f = OLD/f"{s}.json" if s in TRAIN or s in REPLAY else DATA/f"{s}-0.json"
        group = read(f)
        assert group["seed"]==s and len(group["rows"])==5
        vals = []
        for r in group["rows"]:
            match([group["rows"][0]],[r])
            rep = r["steps"][0]["report"]
            vals.append([r["f"],int(r["f"] or r["area"]>=r["n"]*10),rep["completed"],
                         rep["delay"]*1000,r["n"],r["area"]*1000,r["pending"],reward(r)])
        data.append([[vals[0],b] for b in vals[1:]])
    stop,bad,done,delay,n,area,pending,ret = np.moveaxis(np.array(data,float),-1,0)
    full = ~stop.any(-1)
    ms = area/n
    low = full & (ms<1000).all(-1)
    refs,u = map(np.array,zip(*(choices(s) for s in seeds)))
    return NS(seeds=seeds,stop=stop,bad=bad,done=done,delay=delay,n=n,area=area,
              pending=pending,ret=ret,full=full,ms=ms,gap=ms[...,0]-ms[...,1],low=low,refs=refs,u=u)


def predictions(t,records):
    by_seed = {r["seed"]:r for r in records}
    assert len(by_seed)==len(records)
    def get(field):
        return np.array([by_seed[s][field] for s in t.seeds])
    assert np.array_equal(get("ref"),t.refs) and np.array_equal(get("u"),t.u)
    z,p = [get(k).transpose(0,2,1) for k in ("z","p")]
    assert np.isfinite(z).all() and np.all((p>0)&(p<1))
    np.testing.assert_allclose(p,1/(1+np.exp(-z)),rtol=1e-12,atol=1e-14)
    draw = get("selected")
    assert (draw==(t.u<np.where(t.refs,p[...,1],p[...,0]))).all()
    return NS(p=p,z=z,expected=p.mean(-1),draw=draw)


def old_tests():
    learning,probes = [],[]
    t = samples(REPLAY)
    train = samples(TRAIN[:96])
    for m in MODELS:
        for arm in ARMS:
            folder = (OLD if arm=="eight" else ROOT)/f"{m}-{arm}"
            for epoch in range(1,5):
                records = read(folder/f"eval-{epoch}.json")
                a = predictions(t,records)
                learning.append([m,arm,epoch*96,*rank(t,a,t.low)[6:9],
                                 precision(by_scene(t,a.expected,.5,t.low).gain),
                                 precision(by_scene(t,a.expected,.5,t.full).gain)])
            train_data = records if arm=="eight" else read(folder/"train.json")
            b = predictions(train,train_data)
            learning.append([m,arm,"训练前96",*rank(train,b,train.low)[6:9],
                             precision(by_scene(train,b.expected,.5,train.low).gain),
                             precision(by_scene(train,b.expected,.5,train.full).gain)])
            for s,j in ((137791068,1),(137791068,3),(137791076,1),(137791076,2),(137791030,3)):
                idx = REPLAY.index(s)
                probes.append([s,j,m,arm,*np.round(t.ms[idx,j-1],3),
                               *(100*a.p[idx,j-1]),100*a.expected[idx,j-1]])
    return learning,sorted(probes)


def contributions(t,p,q):
    delta = (p-q)*t.n[...,0]*t.gap
    denom = t.n[...,0][t.full].sum()
    crossed = t.full&(t.bad[...,0]!=t.bad[...,1])
    joint = t.full&t.bad.all(-1)
    rest = t.full&~(crossed|joint|t.low)
    part = [delta[x].sum()/denom for x in (t.low,rest,joint,crossed)]
    assert abs(sum(part)-by_scene(t,p,q,t.full).gain)<1.e-8
    return part


def stats(t,m,arm,a):
    w = t.n[...,0]
    low,full = t.low,t.full
    rows = []
    for subset,use in (("全",full),("低",low)):
        z = rank(t,a,use)
        cap = np.sum(np.abs(t.gap[use])*w[use])/(2*w[use].sum())
        gain = by_scene(t,a.expected,.5,use)
        se = sensitivity(t,a,use)
        confidence = 100*np.abs(a.expected-.5)[use].mean()
        switched = int(((a.z.prod(-1)<0)&use).sum())
        rows.append([m,arm,subset,z[0],z[6],z[7],z[8],z[9],z[10],confidence,
                     precision(cap),precision(gain.gain),se[5],se[6],se[7],switched])
    return rows


def reference_effect(a):
    # A common physical orientation B minus A is used in both input conditions.
    common = a.z.mean(2)
    direction = (a.z[:,:,1]-a.z[:,:,0])/2
    reconstruct = np.stack((common-direction,common+direction),axis=-1)
    np.testing.assert_allclose(a.z,reconstruct,atol=1.e-13)
    keep = (a.z[:,:,0]<0)&(a.z[:,:,1]>0)
    change = (a.z[:,:,0]>0)&(a.z[:,:,1]<0)
    ratio = np.sum(direction**2)/np.sum(common**2+direction**2)
    return [a.expected.size,int(keep.sum()),int(change.sum()),int((keep|change).sum()),
            precision(ratio*100),precision(100*np.abs(a.p[:,:,1]-a.p[:,:,0]).mean())]


def paired_actions(t,a):
    hit = np.where(t.gap>0,a.expected,1-a.expected)
    severe_change = (t.bad[...,0]!=t.bad[...,1])&t.full
    zero = (t.u<.5).astype(float)
    changed = a.draw!=zero
    # The uniform mixture is exactly the reported expectation over references.
    np.testing.assert_allclose(a.expected,(a.p[:,:,0]+a.p[:,:,1])/2)
    np.testing.assert_allclose(1-a.expected,((1-a.p[:,:,1])+(1-a.p[:,:,0]))/2)
    return [int(changed.sum()),int((changed&severe_change).sum()),
            int(severe_change.sum()),round(100*hit[severe_change].mean(),4) if severe_change.any() else None]


def fresh_tests():
    records = {(m,arm):read(ROOT/f"{m}-{arm}.json") for m in MODELS for arm in ARMS}
    assert all([r["seed"] for r in data]==FRESH for data in records.values())
    ranks,metrics,pair,impact,counts,cases,refs,actions = [],[],[],[],[],[],[],[]
    for name,seeds in BATCHES:
        t = samples(seeds)
        cross = (t.bad[...,0]!=t.bad[...,1])
        counts.append([name,len(seeds),int(t.full.sum()),int(t.low.sum()),int(cross.sum()),
                       int(cross.any(1).sum()),int(t.bad.all(-1).sum()),
                       int((t.stop[:,0,0].sum()+t.stop[:,:,1].sum()))])
        zero = (t.u<.5).astype(float)
        baselines = dict(期望=.5,抽样=zero)
        for mode,q in baselines.items():
            metrics.append([name,"共用","等概率",mode,*map(precision,perf(t,q))])
        metrics.append([name,"共用","全选A","固定",*map(precision,perf(t,0.))])
        for m in MODELS:
            policies = {arm:predictions(t,records[m,arm]) for arm in ARMS}
            for arm,a in policies.items():
                refs.append([name,m,arm,*reference_effect(a)])
                actions.append([name,m,arm,*paired_actions(t,a)])
                ranks.extend([[name,*row] for row in stats(t,m,arm,a)])
                for mode,q in baselines.items():
                    p = a.expected if mode=="期望" else a.draw
                    metrics.append([name,m,arm,mode,*map(precision,perf(t,p))])
                    baselines_for_mode = {"等概率":q}
                    if arm=="position":
                        b = policies["eight"]
                        baselines_for_mode["eight"] = b.expected if mode=="期望" else b.draw
                    for ref,v in baselines_for_mode.items():
                        pair.append([name,m,arm,mode,ref,*comparison(t,p,v)])
                    if mode=="期望":
                        impact.append([name,m,arm,*map(precision,contributions(t,p,q))])
            if name=="合并":
                for i,j in np.argwhere(cross):
                    if t.full[i,j]:
                        cases.append([seeds[i],j+1,m,*np.round(t.ms[i,j],3),
                                      *[100*policies[k].expected[i,j] for k in ARMS]])
    return counts,ranks,metrics,pair,impact,cases,refs,actions


def main():
    archive()
    m = read(ROOT/"manifest.json")
    data = read(ROOT/"measured.json")
    fit = read(ROOT/"fit.json")
    assert m["done"] and fit["done"] and data["done"]
    assert m["calls"]==data["calls"]==3840 and m["updates"]==fit["updates"]<=768
    assert m["forwards"]==35712 and m["seconds"]<3300 and m["size"]<600_000_000
    assert data["digest"]==digest(DATA,DATA.iterdir())
    assert fit["entry"]==sha(Path("training/placement_readout.py"))
    hist = [np.asarray(read(ROOT/f"{k}-position/learning.json")) for k in MODELS]
    assert all(a.shape==(384,4) and np.isfinite(a).all() for a in hist)
    assert sum(np.sum(a[:,2]>0) for a in hist)==m["updates"]
    learning,probes = old_tests()
    counts,ranks,metrics,pair,impact,cases,refs,actions = fresh_tests()
    files = [p for p in ROOT.rglob("*") if p.suffix in (".pt",".json",".npz")
             and "zig-local" not in p.parts and "zig-global" not in p.parts]
    sections = ["# REBUILD138　位置学习与独立检验",
                f"测量 `{data['sha']}`，训练 `{fit['sha']}`，冻结检验 `{m['sha']}`。"
                "eight 为 137 归档的八维交互，position 为直接读取每对阶段、节点的联合表示。"
                "时延均为毫秒，正的节省表示更快。A 是起图，B 是一次交换，参考输入和物理 A/B 方向分开。"
                "全部执行首装两小时，完成均值只覆盖已完成者，分摊均值另含在途已历时间。",
                "## 独立检验范围",
                "首批 138791001–096，其后三批依次为 097–192、193–288、289–384。每个场景只有一个共同起图。"
                "低指双方走满且分摊均低于一秒，严重指停算或走满分摊至少十秒，跨严重指仅一方严重。",
                table("集合 场景 走满对 低对 跨严重对 跨严重场景 双严重对 停算图",counts),
                "## 排序、概率及可节省时延",
                "严格判对要求分差超过 1e−9 且方向正确。均衡给 A 快与 B 快两类各半权重。"
                "选快按两种参考输入各半。偏离是平均选 B 概率距 50% 的绝对百分点数。上限假定每对总选快方，"
                "期望节省相对于等概率，标准误按删一场景计算。比例为节省占上限百分数。"
                "参考效应为输入 B 相对输入 A 选 B 的概率变化，单位百分点。反转为更换输入后分差变号的对数。",
                table("集合 组 读出 范围 对 判对% 均衡% 选快% A快时% B快时% 偏离 上限 期望省 标准误 比例% 参考效应 反转",ranks),
                "## 补充诊断　参考图是否改变同一对的排序",
                "看到第一组旧场景结果后追加。固定 B 减 A 的物理方向，令两种输入分差的平均为 c、B 输入减 A 输入的半差为 h。"
                "参考占比为 h 的平方和除以 c、h 平方和之和。跟随表示两次都偏向输入的图，背离表示两次都偏向另一图。"
                "两种情况均会使排序翻转。概率差是两种输入时选 B 概率差的绝对值按对平均，单位为百分点。",
                table("集合 组 读出 对 跟随 背离 反转 参考占比% 概率差",refs),
                "## 补充诊断　一次抽样实际改变了哪些选择",
                "相对同随机数等概率抽样，统计动作改变的对数，其中跨严重的改变次数，"
                "以及全部跨严重且均走满的配对中平均选快概率。最后一列用两种输入各半的策略期望。",
                table("集合 组 读出 动作变 跨严重变 跨严重数 跨严重选快%",actions),
                "## 按请求合并的结果",
                "期望按概率加权各自分子分母后相除，严重与停算为期望次数。抽样按每对预定参考和随机数选一次。"
                "完成、分摊及平均在途只统计双方走满对。全选 A 时按四对复用，不重复运行。",
                table("集合 组 读出 方式 停算 严重 完成 分摊 低分摊 平均在途",metrics),
                "## 成对比较与删一场景",
                "右侧对照作基准。严重与停算增加为正，时延节省为正。按场景内分摊均值计胜负平。上下界为每次去掉一个完整场景后重算的范围。"
                "抽样比较共用随机数。",
                table("集合 组 读出 方式 对照 停算增 严重增 完成省 分摊省 胜负平 完成下 完成上 分摊下 分摊上 低省 低胜负平 低下 低上",pair),
                "## 按严重程度解释期望变化",
                "四列为各自对全体期望分摊节省的贡献，共同分母，基准为等概率。其他指都不严重但至少一方达到一秒。",
                table("集合 组 读出 低 其他 双严重 跨严重",impact),
                "## 新场景中全部跨严重且双方走满的交换",
                "末两列为选择 B 的平均概率，B 可能更慢。每个模型编号单列。",
                table("场景 交换 组 A B eight% position%",cases),
                "## 旧样本诊断",
                "各批次取 137 的 96 个旧检验场景，末批另查训练前 96 个场景。前三项百分率只看低子集。",
                table("组 读出 批次 判对% 均衡% 选快% 低省 全省",learning),
                "旧关键交换。末三列为输入 A、输入 B 及各半时选 B 的概率。",
                table("场景 对 组 读出 A B A入% B入% 平均%",probes),
                "## 存档",
                f"实测库 SHA-256 `{data['engine']}`，{len(files)} 份 JSON、NPZ、PT（不含编译缓存）"
                f"按正斜杠相对路径排序，每行路径、空格、文件 SHA-256、LF，合并 SHA-256 `{digest(ROOT,files)}`。"]
    (OUT/"EVIDENCE.md").write_text("\n\n".join(sections)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
