"""Read saved outputs only. Paired resampling of whole independent scenes."""
from pathlib import Path
from types import SimpleNamespace as NS
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from report_rebuild138 import predictions, by_scene, perf, contributions, mix, table
from report_rebuild138_physics import checked, contributions as components
from training.placement_flow import ROOT, DATA, TEST, REPRO, archive, prev
from training.placement_flow_fit import SEEDS, ARMS, choices, reward, targets, read_catalog

OUT = Path("research/REBUILD139")
NAMES = {"eight":"旧八维","return":"仅回报","flow":"流量","sharing":"流量与共享"}
GROUP = {"eight":prev.MODELS,**{a:SEEDS for a in ARMS}}


def load():
    archive()
    m = prev.read(ROOT/"manifest.json")
    meta = prev.read(ROOT/"measured.json")
    assert m["done"] and m["calls"]==1935 and m["updates"]==8640 and m["forwards"]==369427
    assert meta["digest"]==prev.digest(DATA,DATA.iterdir()) and meta["engine"]==prev.sha(prev.LIB)
    assert meta["sha"]==m["measured"] and m["seconds"]<6000
    cat = read_catalog(prev.configure())
    values,labels,parts,errors = [],[],[],[]
    for s in REPRO+TEST:
        d = prev.read(DATA/f"{s}-0.json")
        with np.load(DATA/f"{s}-0.npz") as f:
            c = {k:f[k] for k in f.files}
        errors.append(checked(d,c,s,0))
        if s in REPRO:
            assert d==prev.read(prev.DATA/f"{s}-0.json")
            with np.load(prev.DATA/f"{s}-0.npz") as ref:
                assert all(np.array_equal(c[k],ref[k]) for k in c)
            continue
        a = []
        for r in d["rows"]:
            rep = r["steps"][0]["report"]
            a.append([r["f"],int(r["f"] or r["area"]>=10*r["n"]),rep["completed"],
                      rep["delay"]*1000,r["n"],r["area"]*1000,r["pending"],reward(r)])
        values.append([[a[0],v] for v in a[1:]])
        labels.append(targets(d,c,cat.links[:,2])[1:])
        parts.append([components(c,j,d["rows"][0]["n"]) for j in range(1,5)])
    stop,bad,done,delay,n,area,pending,ret = np.moveaxis(np.array(values,float),-1,0)
    full = ~stop.any(-1)
    assert np.array_equal(n[...,0][full],n[...,1][full])
    ms = area/n
    gap = ms[...,0]-ms[...,1]
    np.testing.assert_allclose(np.sum(parts,-1)[full],gap[full],atol=1e-4,rtol=1e-7)
    low = full&(ms<1000).all(-1)
    cross = full&(bad[...,0]!=bad[...,1])
    refs,u = map(np.array,zip(*(choices(s) for s in TEST)))
    return NS(seeds=TEST,full=full,gap=gap,low=low,cross=cross,n=n,stop=stop,bad=bad,ret=ret,
              done=done,delay=delay,area=area,pending=pending,ms=ms,refs=refs,u=u,
              labels=list(map(np.array,zip(*labels))),parts=np.array(parts),error=max(errors))


def check_models(t):
    grouped,learn,errs = {},[],[]
    for arm,seeds in GROUP.items():
        group = []
        for seed in seeds:
            k = f"{seed}-{arm}"
            data = prev.read(ROOT/f"{k}.json")
            assert [r["seed"] for r in data]==TEST
            a = predictions(t,data)
            group.append(a)
            if arm=="eight":
                continue
            rec = prev.read(ROOT/k/"training.json")
            assert rec["done"] and rec["updates"]==960 and rec["forwards"]==38400
            assert rec["file"]==prev.sha(ROOT/k/"policy.pt")
            assert rec["initial"]==prev.read(ROOT/f"{seed}-return/training.json")["initial"]
            h = np.array(rec["history"])
            assert h.shape==(16,8) and np.isfinite(h).all()
            for i in (0,3,7,11,15):
                learn.append([NAMES[arm],seed,i+1,*[f"{v:.6g}" for v in h[i]]])
            with np.load(ROOT/k/"predict.npz") as f:
                s = f["scores"].astype(float)
                z = 12*np.tanh((s[:,1:]-s[:,:1])/12)
                for j in range(2):
                    np.testing.assert_allclose(z,a.z[...,j],atol=1e-12,rtol=1e-12)
                pred = [f[name] for name in ("dispatch","load","shared","extra")]
            for name,yhat,y in zip(("派发","负载","共享","额外"),pred,t.labels):
                if name=="派发":
                    errs.append([NAMES[arm],seed,name,*accuracy(t,yhat,y)])
                else:
                    for suf,sl in [("CPU",slice(32)),("链路",slice(32,None))]:
                        errs.append([NAMES[arm],seed,name+suf,*accuracy(t,yhat[:,:,sl],y[:,:,sl])])
        grouped[arm] = group
    return grouped,learn,errs


def accuracy(t,pred,y):
    # Exclude censored observations from the equal-duration telemetry comparison.
    pred,y = [v.astype(float).reshape(len(TEST),5,-1) for v in (pred,y)]
    valid = np.concatenate([~t.stop[:,:1,0].astype(bool),~t.stop[:,:,1].astype(bool)],1)
    actual,forecast = [(v[:,1:]-v[:,:1])[t.full] for v in (y,pred)]
    scale = np.square(actual).sum()
    rmse = np.mean(np.square((pred-y)[valid]))**.5
    delta = np.mean(np.square(actual-forecast))**.5
    ratio = 100*(1-np.square(actual-forecast).sum()/scale)
    largest = np.abs(actual).argmax(1)
    i = np.arange(len(largest))
    nz = actual[i,largest]!=0
    sign = 100*(actual[i,largest]*forecast[i,largest]>0)[nz].mean()
    loc = 100*(np.abs(forecast).argmax(1)==largest)[nz].mean()
    return [f"{v:.6g}" for v in (rmse,delta,ratio,sign,loc)]


def bootstrap(t,model):
    names = list(model)
    draws = np.random.default_rng(139).multinomial(len(TEST),np.ones(len(TEST))/len(TEST),
                                                   size=10000).astype(float)
    weights = t.full*t.n[...,0]
    low = t.low*t.n[...,0]
    hit = t.full&(t.gap!=0)
    vs = [(k,"随机") for k in names if k!="随机"]+[
        ("流量与共享","仅回报"),("流量与共享","流量"),("流量与共享","旧八维"),("流量","仅回报")]
    def interval(a,b):
        num,den = a.sum(1),b.sum(1)
        lo,hi = np.quantile((draws@num)/(draws@den),[.025,.975])
        return f"{num.sum()/den.sum():+.4f} [{lo:+.4f}, {hi:+.4f}]"
    rows = []
    for left,right in vs:
        d = model[left]-model[right]
        rows.append([left,right,interval(100*hit*d*np.sign(t.gap),hit),
                     interval(d*weights*t.gap,weights),interval(d*low*t.gap,low),
                     interval(100*d*(t.bad[...,0]-t.bad[...,1]),np.ones_like(t.full))])
    return rows


def aggregate(t,p,mask):
    use = mask&(t.gap!=0)
    return 100*(.5+((p-.5)*np.sign(t.gap))[use].mean()) if use.any() else None


def inspect(t,grouped):
    model,rank,metrics,parts = {},[],[],[]
    uniform = np.full_like(t.gap,.5)
    def one(name,seed,p,draw):
        for mode,pi in [("期望",p),("单抽",draw)]:
            metrics.append([name,seed,mode,*perf(t,pi)])
        w = by_scene(t,p,.5,t.full)
        b = by_scene(t,p,.5,t.low)
        valid = t.full&(t.gap!=0)
        agree = .5+.5*np.sign((p-.5)*t.gap)
        balanced = 50*sum(agree[valid&(sign*t.gap>0)].mean() for sign in (-1,1))
        rank.append([name,seed,100*agree[valid].mean(),balanced,
                     *[aggregate(t,p,k) for k in (t.full,t.low,t.cross)],w.wins,
                     w.gain,w.lo,w.hi,b.gain,b.lo,b.hi])
        effect = (p-.5)*t.n[...,0]*t.full
        physical = (t.parts*effect[...,None]).sum((0,1))/t.n[...,0][t.full].sum()
        assert abs(physical.sum()-w.gain)<1e-4
        parts.append([name,seed,*contributions(t,p,.5),*physical])
    model["随机"] = uniform
    one("随机","—",uniform,t.u<.5)
    for arm,g in grouped.items():
        name = NAMES[arm]
        for seed,a in zip(GROUP[arm],g):
            one(name,seed,a.expected,a.draw)
        model[name] = np.mean([a.expected for a in g],0)
        one(name,"均值",model[name],np.mean([a.draw for a in g],0))
    return model,rank,metrics,parts

def special(t,model):
    cross,split = [],[]
    for i,j in zip(*np.where(t.cross)):
        k = np.abs(t.parts[i,j]).argmax()
        label = ["CPU忙","CPU额外","链路忙","链路额外","无线"][k]
        cross.append([TEST[i],j+1,*t.ms[i,j],label,t.parts[i,j,k],
                      *[100*(p[i,j] if t.gap[i,j]>0 else 1-p[i,j])
                        for name,p in model.items() if name!="随机"]])
    for desc,mask in ([(f"顺序{j+1}",t.full&(np.arange(len(TEST))[:,None]//96==j)) for j in range(4)]
                      +[("全部",t.full),("普通",t.low),("跨严重",t.cross),
                        ("双严重",t.full&t.bad.all(-1)),("其他",t.full&~(t.low|t.bad.any(-1)))]):
        if not mask.any():
            continue
        w = t.n[...,0]*mask
        cap = (.5*w*np.abs(t.gap)).sum()/w.sum()
        for name,p in model.items():
            split.append([desc,name,mask.sum(),mask.any(1).sum(),cap,aggregate(t,p,mask),
                          by_scene(t,p,.5,mask).gain,100*abs(p[mask]-.5).mean(),
                          mix(t.bad,p)[mask].sum()])
    return cross,split


def main():
    t = load()
    group,learn,errs = check_models(t)
    model,ranking,metrics,parts = inspect(t,group)
    intervals = bootstrap(t,model)
    cross,split = special(t,model)
    ordinary = []
    for arm,items in group.items():
        for seed,a in zip(GROUP[arm],items):
            p = a.expected
            hit = .5+(p-.5)*np.sign(t.gap)
            record = [NAMES[arm],seed]
            for mask in (t.low,t.low&(t.gap<0),t.low&(t.gap>0)):
                use = mask&(t.gap!=0)
                record.extend([use.sum(),100*hit[use].mean()])
            use = t.low&(t.gap!=0)
            record.extend([100*(.5+.5*np.sign(hit[use]-.5)).mean(),
                           100*abs(hit[use]-.5).mean(),100*((a.draw[use]-.5)*t.gap[use]>0).mean()])
            ordinary.append(record)
    files = [p for p in ROOT.rglob("*") if p.suffix in (".pt",".json",".npz")]
    lines = [
        "# REBUILD139 独立检验及训练证据",
        f"384 个独立新场景、1920 张不同场景内的候选图、1536 对。双方走满 {t.full.sum()} 对，"
        f"低于一秒 {t.low.sum()} 对，双方严重 {(t.full&t.bad.all(-1)).sum()} 对，"
        f"跨严重 {t.cross.sum()} 对来自 {t.cross.any(1).sum()} 个场景。"
        f"含复核的最大驻留守恒绝对误差 {t.error:.6g} 请求秒。时延单位均为毫秒。",
        "## 位置排序和时延节省",
        "新策略把两张图分开计分，旧策略先对两参考的概率等权平均。各初始化均值指平均概率下的表现，"
        "不会在实际运行时同时调用多组网络。判对按概率较大的一方计，概率相同计半，均衡为 A 快与 B 快两类分别求均值后等权平均。"
        "选快为选中较快图的期望概率。以上排除时延相同对。场景胜负平与节省相对等概率，"
        "每次删除一个完整场景所得最小和最大值列在节省之后。",
        table("方案 初始化 判对% 均衡% 选快% 普通选快% 跨严重选快% 胜负平 全省 最小 最大 普通省 最小 最大",ranking),
        "## 成对区间",
        "左相对右。各组先在初始化间等权平均。按场景重抽 10000 次，每次重算分母，取 2.5% 和 97.5% 分位数。"
        "选快增加及严重减少均以百分点计。时延只比较双方走满，普通要求双方均低于一秒。正值有利于左侧。"
        "没有重抽训练场景或初始化，不包含重训不确定性。",
        table("方案 对照 选快增加 全体节省 普通节省 严重减少",intervals),
        "## 补充复核　是否只偏向起图或换址图",
        "事后按普通子集的实测快方分开，选快均为期望概率。判对按概率较大一方，持平计半。"
        "偏离为选择 B 的概率与 50% 的平均绝对差，单位为百分点。单抽命中使用固定共同随机数。",
        table("方案 初始化 普通对 选快% A快对 选A% B快对 选B% 判对% 偏离 单抽命中%",ordinary),
        "## 按请求合并与一次抽样",
        "期望为概率加权分子除以概率加权分母。单抽只用事先确定的共同随机数。均值行的单抽为各次单抽指示变量等权合并。"
        "停算和严重按全部 1536 对计次数。时延和平均期末在途只在双方走满时计算。完成按完成数，分摊按到达数。",
        table("方案 初始化 方式 停算 严重 完成 分摊 普通分摊 平均在途",metrics),
        "## 节省分解",
        "前四列按样本类型、后五列按实测驻留分解，各自之和等于全部分摊节省。"
        "共享额外时间是驻留积分减忙碌时间。其他为双方都不严重且至少一方达到一秒。",
        table("方案 初始化 普通 其他 双严重 跨严重 CPU忙 CPU额外 链路忙 链路额外 无线",parts),
        "## 按固定编号和时延分类",
        "顺序每 96 个场景一组。上限指逐对事后选快相对等概率可节省的毫秒，只适用于本候选集。"
        "偏离为选择 B 的概率与 50% 的平均绝对差，以百分点计。分母限制在各子集内。",
        table("子集 方案 对 场景 上限 选快% 节省 偏离 严重",split),
        "## 跨严重的全部走满配对",
        "主项是 A 减 B 实测时延中绝对值最大的组成部分。最后四列为选快概率百分比，按初始化平均。",
        table("场景 对 A B 主项 差值 旧八维 仅回报 流量 流量与共享",cross),
        "## 冻结模型的物理预测误差",
        "每图等权。绝对和变化两列为均方根误差。派发每秒计数，负载为工作量除以容量和窗口长，"
        "共享为并发时间占比，额外为 log(1+每秒共享额外时间)。"
        "改善为相对恒预测零变化的均方误差降低比例。负值表示更差。"
        "方向和定位两列取每对实测绝对变化最大的位置，检验预测在该位置的方向，以及预测绝对变化最大位置是否与之相同。"
        "无变化对不计。仅回报组的全部中间变量及流量组的共享相关变量没有对应监督，数值不能作物理量使用。",
        table("方案 初始化 物理量 绝对 变化 改善% 方向% 定位%",errs),
        "## 训练轨迹",
        "每遍使用更新前各批当前模型的均值，不能当作固定模型检验。策略列是相对等概率的期望回报增益取负，"
        "其余两项为辅助误差，未启用的也记录。选快为概率。最后四列是裁剪前参数组梯度范数。",
        table("方案 初始化 遍 策略 流量误差 共享误差 选快 接入 注意力 共享 评分",learn),
        "## 存档",
        f"原始结果 {len(files)} 个 JSON、NPZ 和 PT。正斜杠相对路径排序，逐行拼接路径、空格、文件 SHA-256 与 LF。"
        f"整体 SHA-256 为 `{prev.digest(ROOT,files)}`。"]
    (OUT/"EVIDENCE.md").write_text("\n\n".join(lines)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
