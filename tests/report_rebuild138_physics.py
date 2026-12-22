"""Read the paired counter archive. All indices in the published report are one-based."""
from pathlib import Path
from collections import Counter
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from training.environment import read_catalog,load_library
from training.placement_visibility import (DATA,REPLAY,ROOT,FRESH,OLD,archive,digest,stream,
                                           read,sha,match,unpack,validate_pair,LIB,outcome)
from report_rebuild138_archive import table

OUT = Path("research/REBUILD138")
CASES = [(137791068,1),(137791068,3),(137791076,1),(137791076,2),(137791030,3)]


def load(seed,i):
    p = DATA/f"{seed}-{i}"
    d = read(p.with_suffix(".json"))
    with np.load(p.with_suffix(".npz")) as f:
        r = {k:f[k] for k in f.files}
    return d,r


def checked(d,r,seed,i):
    assert (seed,stream(seed,i))==(d["seed"],d["flow"])
    a = d["rows"][0]
    x = unpack(a["base"])
    assert len(d["rows"])==5
    for j,row in enumerate(d["rows"]):
        match([a],[row])
        step = row["steps"][0]
        z = outcome([step],1)
        assert (z.failure,z.area,z.arrivals,z.pending)==(row["f"],row["area"],row["n"],row["pending"])
        assert step["exogenous"]==d["stamp"] and sum(r["arrivals"][j])==z.arrivals
        y = unpack(step["packed"])
        if j:
            validate_pair(x,y,np.array(d["caps"]))
        else:
            assert np.array_equal(x,y)
        assert not r["dispatch"][j][y==0].any()
    busy,stay,shared = [r[k] for k in ("busy","residence","shared")]
    assert (busy>=-1.e-6).all() and (stay>=busy-1.e-6).all() and (shared<=busy+1.e-6).all()
    area = np.array([v["area"] for v in d["rows"]])
    np.testing.assert_allclose(stay.sum(1)+r["radio"],area,rtol=1e-8,atol=1e-4)
    if not any(row["f"] for row in d["rows"]):
        np.testing.assert_allclose(r["radio"],r["radio"][0],rtol=1e-10,atol=1e-5)
        assert (r["arrivals"]==r["arrivals"][0]).all()
    return abs(stay.sum(1)+r["radio"]-area).max()


def location(cat,k):
    if k<32:
        return f"CPU {k+1}"
    u,v,c = cat.links[k-32]
    return f"{int(u)+1}→{int(v)+1} ({int(c)})"


def contributions(r,j,n):
    busy = r["busy"]
    extra = r["residence"]-busy
    diff = lambda a:(a[0]-a[j])*1000/n
    return np.array([diff(busy[:,:32]).sum(),diff(extra[:,:32]).sum(),
                     diff(busy[:,32:]).sum(),diff(extra[:,32:]).sum(),diff(r["radio"])])


def bottleneck(d,r,j,cat):
    k = int(np.argmax(r["residence"][0]-r["residence"][j]))
    counts = r["dispatch"][:,:,k] if k<32 else r["hops"][:,:,k-32]
    work = np.array(d["visible"][1])[:,0 if k<32 else 1]*(1 if k<32 else 100)
    cap = d["visible"][0][k][0]*30 if k<32 else cat.links[k-32,2]
    amount = counts*work
    h = int(np.argmax(amount[0]-amount[j]))
    out = []
    for a in (0,j):
        n = d["rows"][a]["n"]
        out.append([location(cat,k),round(float(cap),3),int(h+1),int(counts[a,h]),
                    round(amount[a,h]/cap,3),round(amount[a].sum()/cap,3),
                    round(r["busy"][a,k],3),round(r["shared"][a,k],3),
                    round(1000*r["residence"][a,k]/n,3)])
    return out

def observability(ms,n):
    """Per-scene repeated arrivals; pair differences in ms, weight by requests."""
    gap = ms[:,:,:1]-ms[:,:,1:]
    common = np.isfinite(gap).all(1)
    low = (ms[:,:,:1]<1000).all(1)&(ms[:,:,1:]<1000).all(1)
    w = np.broadcast_to(n[:,:,None],gap.shape)
    lines = []
    for key,valid in (("全",common),("四流低",low&common),("其余",~low&common)):
        if not valid.any():
            continue
        a = np.moveaxis(gap,1,-1)[valid]
        count = np.moveaxis(w,1,-1)[valid]
        plus,minus = (a>0).sum(1),(a<0).sum(1)
        flipped = (plus>0)&(minus>0)
        assert np.all(plus+minus==4)
        upper = (np.maximum(plus,minus)/4).mean()
        per_flow = np.sum(np.abs(a)*count)*.5/count.sum()
        fixed = np.abs((a*count).sum(1)).sum()*.5/count.sum()
        assert fixed<=per_flow+1e-8
        # Each time infer the preferred action from the other three demand draws.
        residual = (a*count).sum(1,keepdims=True)-a*count
        signed = np.sign(residual)
        leave = (signed*a*count).sum()*.5/count.sum()
        lines.append([key,len(a),flipped.sum(),(plus==2).sum(),round(100*upper,3),
                      round(100*(signed*a>0).mean(),3),
                      *[f"{v:.5f}" for v in (per_flow,fixed,per_flow-fixed,leave)]])
    return lines


def trace(d,r,j,cat):
    # Actual CPU dispatch vectors for the chain whose entries change the most
    # on the largest decreasing resource. Node numbers are one-based.
    pair = bottleneck(d,r,j,cat)
    stage = int(pair[0][2])-1
    tag = cat.stages[stage,0]
    lines = []
    for idx in np.flatnonzero(cat.stages[:,0]==tag):
        f = r["dispatch"][:,idx]
        dest = int(np.argmax(np.abs(f[0]-f[j])))
        lines.append([d["seed"],j,idx+1,dest+1,int(f[0,dest]),int(f[j,dest]),
                      int(f[0].sum()),int(f[j].sum())])
    return lines


def physical_rows(seeds,reps,cat):
    labels = ("计算服务","计算共享","有线服务","有线共享","无线")
    evidence,resources,flow,changes,detail,crossings = [],[],[],[],[],[]
    ms,n,max_err,stops = [],[],0.,0
    for s in seeds:
        ref = read(OLD/f"{s}.json") if s in REPLAY else None
        fingerprints = set()
        now,counts = [],[]
        for i in range(reps):
            d,r = load(s,i)
            max_err = max(max_err,checked(d,r,s,i))
            if ref:
                assert all(ref[k]==d[k] for k in ("visible","stamp","caps","seed"))
                assert [a["steps"][0]["packed"] for a in d["rows"]]==[
                    a["steps"][0]["packed"] for a in ref["rows"]]
                if not i:
                    assert ref["rows"]==d["rows"]
            rows = d["rows"]
            fingerprints.add(rows[0]["steps"][0]["fingerprint"])
            stops += sum(bool(x["f"]) for x in rows)
            arrivals = rows[0]["n"]
            counts.append(arrivals)
            times = [1000*x["area"]/x["n"] if not x["f"] else np.nan for x in rows]
            now.append(times)
            for j in range(1,5):
                if not np.isfinite(times[0]+times[j]):
                    continue
                c = contributions(r,j,arrivals)
                gap = times[0]-times[j]
                assert abs(c.sum()-gap)<1.e-4
                x,y = [unpack(rows[idx]["steps"][0]["packed"]) for idx in (0,j)]
                changed_stage = (x!=y).any(1)
                dispatch = r["dispatch"]
                hops = r["hops"]
                d_cpu = np.abs(dispatch[0]-dispatch[j]).sum(1)
                d_hop = np.abs(hops[0]-hops[j]).sum(1)
                changes.append([gap,max(times[0],times[j]),min(times[0],times[j]),
                                *c,float(d_cpu[~changed_stage].sum()),float(d_hop[~changed_stage].sum())])
                if (times[0]>=10000)!=(times[j]>=10000):
                    # Order by measured latency for this diagnostic only.
                    a,b = (0,j) if gap>0 else (j,0)
                    dominant = int(np.argmax(r["residence"][a]-r["residence"][b]))
                    counts_on = (dispatch[:,:,dominant] if dominant<32 else hops[:,:,dominant-32])
                    units = np.array(d["visible"][1])[:,0 if dominant<32 else 1]
                    cap = d["visible"][0][dominant][0]*30 if dominant<32 else cat.links[dominant-32,2]
                    offered = counts_on*units*(1 if dominant<32 else 100)/cap
                    h = int((offered[a]-offered[b]).argmax())
                    u = np.flatnonzero(changed_stage)
                    same = [q for q in u if cat.stages[q,0]==cat.stages[h,0]]
                    rel = ("直接" if h in u else "其他业务" if not same else
                           "同业务下游" if h>same[0] else "同业务上游")
                    crossings.append([s,j,i,"A" if a==0 else "B",round(times[a],3),round(times[b],3),
                                      "/".join(map(str,u+1)),location(cat,dominant),h+1,rel,
                                      float(offered[a].sum()),float(offered[b].sum()),
                                      int(counts_on[a,h]),int(counts_on[b,h])])
                if (s,j) in CASES:
                    evidence.append([s,j,i,round(times[0],3),round(times[j],3),
                                     rows[0]["pending"],rows[j]["pending"],*[round(v,3) for v in c]])
                    for key,line in zip("AB",bottleneck(d,r,j,cat)):
                        resources.append([s,j,i,key,*line])
                    if not i:
                        flow.extend(trace(d,r,j,cat))
        assert len(fingerprints)==reps
        ms.append(now)
        n.append(counts)
    data = np.array(changes)
    gap,large,small = data[:,:3].T
    for name,keep in (("走满",large>=0),("双方低",large<1000),
                      ("跨严重",(small<10000)&(large>=10000)),("差至少100ms",abs(gap)>=100)):
        if keep.any():
            a = data[keep]
            mode = np.argmax(np.abs(a[:,3:8]),axis=1)
            detail.append([name,len(a),*[int((mode==i).sum()) for i in range(len(labels))],
                           int((a[:,8]>0).sum()),int((a[:,9]>0).sum()),
                           int(np.median(a[:,8])),int(np.median(a[:,9]))])
    return np.array(ms),np.array(n),detail,evidence,resources,flow,max_err,stops,crossings


def main():
    m = read(ROOT/"measured.json")
    assert m["done"] and m["digest"]==digest(DATA,DATA.iterdir()) and m["engine"]==sha(LIB)
    archive()
    cat = read_catalog(load_library(LIB))
    ms,n,stats,examples,resources,dispatch,err,stop,cross = physical_rows(REPLAY,4,cat)
    _,_,stats2,_,_,_,err2,stop2,cross2 = physical_rows(FRESH,1,cat)
    rows = []
    for k,s in enumerate(REPLAY):
        for j in range(1,5):
            values = ms[k,:,0]-ms[k,:,j]
            rows.append([s,j,*[round(x,4) if np.isfinite(x) else "截断" for x in values]])
    groups = []
    for name,cases in (("旧四流",cross),("首批", [r for r in cross2 if r[0] in FRESH[:96]]),
                       ("追加", [r for r in cross2 if r[0] in FRESH[96:]]),("新合计",cross2)):
        c = Counter(r[9] for r in cases)
        groups.append([name,len(cases),len({r[0] for r in cases}),len({(r[0],r[1]) for r in cases}),
                       sum(not r[7].startswith("CPU") for r in cases),
                       *[c[k] for k in ("直接","同业务下游","同业务上游","其他业务")],
                       sum(r[10]>7200 for r in cases),sum(r[11]>7200 for r in cases)])
    blocks = ["# REBUILD138　固定观测的四流对照与实际资源使用",
              f"初次提交 `{m.get('original',m['sha'])}`，测量完成提交 `{m['sha']}`。旧流逐项复现。旧场景四流共停算 {stop} 张，新场景停算 {stop2} 张。"
              f"全部 3840 张图的 CPU、有线及无线驻留总和与已发生时延的最大绝对差为 {max(err,err2):.6g} 请求秒。"
              "表内时延与节省均为毫秒。每个起图与四张独立交换图比较，同一场景的重复不算独立场景。",
              "## 同一首装观测可否确定快慢",
              "只纳入四条流都能比较的交换。四流低要求八个值均低于一秒。翻转指两种快慢方向都出现过。"
              "多数上限是相同观测下固定猜测在这四条流内能选快的最高比例。"
              "逐流上限允许每条流分别事后选更快的动作。固定上限只能在四条流合计后对同一个交换选一个动作。"
              "差额是样本中知道未来流量的价值。留一流用另外三条流的请求加权差判断方向，在剩下一条流上核查。"
              "节省均相对等概率。以上诊断不提供给策略。",
              table("子集 对 翻转 二比二 多数上限% 留一流选快% 逐流上限 固定上限 差额 留一流节省",observability(ms,n)),
              "## 驻留差的分解",
              "在每个资源上取忙碌时间作为服务时间，驻留减忙碌给出共享增加的请求时间。"
              "比较每对的五部分分摊差，按绝对值最大的一项计数。未改行派发和实际链路进入次数按阶段、资源分别计算差的绝对值再求和。"
              "它们为计数向量的距离，可以重复计算同一个请求，不能解释成改变路径的请求个数。",
              table("样本 范围 对 计算服务 计算共享 有线服务 有线共享 无线 未改行派发变 未改行链路变 派发差中位 链路差中位",
                    [["旧四流",*x] for x in stats]+[["新场景",*x] for x in stats2]),
              "## 旧反例及双方低于一秒时差距最大的一对",
              "流 0 为原序。A 减 B 各项为正表示交换后更快。各项分别四舍五入。",
              table("场景 对 流 A分摊 B分摊 A在途 B在途 计算服务 计算共享 有线服务 有线共享 无线",examples),
              "## 上述配对中驻留下降最多的单个资源",
              "资源编号、节点和阶段均从 1 开始。链路括号内为 Mbps。每个配对选驻留下降最多的资源，"
              "在其上列派发工作量或实际进入链路的数据量下降最多的阶段。次数为 CPU 派发或实际进入链路次数。"
              "阶段秒和合计秒按首期帧的工作量除以算力或消息量除以带宽，表示按满速消化这些工作所需的秒数，包含未结清工作。"
              "忙碌、共享为实际秒数，驻留按到达数分摊为毫秒。资源使用来自运行后观测。",
              table("场景 对 流 图 资源 容量 阶段 次数 阶段秒 合计秒 忙碌 共享 驻留",resources),
              "## 原流实际派发变化",
              "逐阶段列出上述业务中派发量绝对变化最大的节点，及该阶段在全网的派发量。",
              table("场景 对 阶段 节点 A派发 B派发 A总派发 B总派发",dispatch),
              "## 跨严重界线的全部配对",
              "先按数量汇总。交换按场景和交换编号去重。其余计数按各次测量。链路列为驻留下降最多的资源属于有向链路的次数。"
              "末两列是该资源合计提交工作按满速所需时间超过 7200 秒的次数。各项在展示舍入前计算。",
              table("集合 对 场景 交换 链路 直接 下游 上游 其他业务 慢超 快超",groups),
              "先按实测快慢定方向，找驻留下降最多的资源，再找该资源上提交工作量下降最多的阶段。"
              "按阶段所属业务与阶段顺序确定关系。慢秒、快秒是两图各自全部工作在该资源满速所需的时间。"
              "次数列只列指定阶段。对链路按实际进入传输的次数统计，CPU 取派发量。不能据此确认单个阶段改变的独立因果效应。",
              table("场景 对 流 慢方 慢分摊 快分摊 交换行 资源 阶段 关系 慢秒 快秒 慢次数 快次数",
                    [[*v[:10],round(v[10],2),round(v[11],2),*v[12:]] for v in cross+cross2]),
              "## 同一观测下的四次差值",
              "起图减换后分摊，正为换后快。每四行属于同一场景。",
              table("场景 对 原流 流1 流2 流3",rows)]
    (OUT/"PHYSICS.md").write_text("\n\n".join(blocks)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
