"""REBUILD138: arithmetic on the REBUILD137 archive. No simulator or model calls."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json

import numpy as np

OLD = Path("runs/results/REBUILD137")
OUT = Path("research/REBUILD138")
DIGEST = "25866a1f3404d5f61361adacf2e1e67995367c4c010287d0a55f241282734e35"


def read(p):
    return json.loads(p.read_bytes())


def matrix(r):
    buf = bytes.fromhex(r["steps"][0]["packed"])
    return np.unpackbits(np.frombuffer(buf,np.uint8)).reshape(22,32)


def forest(edges):
    """An undirected multigraph. A repeated edge is a cycle of length two."""
    parent = {}

    def root(i):
        while i in parent:
            i = parent[i]
        return i

    for u,v in edges:
        a,b = root(u),root(v)
        if a==b:
            return False
        parent[a] = b
    return True


def table(header,lines):
    h = header.split()
    assert all(len(x)==len(h) for x in lines)
    return "\n".join("|"+"|".join(map(str,x))+"|" for x in [h,["---"]*len(h),*lines])


def decode(seed):
    d = read(OLD/f"{seed}.json")
    assert d["seed"]==seed and len(d["rows"])==5
    a,*others = d["rows"]
    x = matrix(a)
    assert np.max(np.abs(d["visible"][2]))==0
    assert not np.any(np.asarray(d["visible"][0])[:,3:])
    assert not np.any(d["visible"][3])
    vals = []
    for j,b in enumerate(others,1):
        y = matrix(b)
        assert not a["f"] and not b["f"] and a["n"]==b["n"]
        sa,sb = a["steps"][0],b["steps"][0]
        assert sa["fingerprint"]==sb["fingerprint"] and sa["exogenous"]==sb["exogenous"]
        diff = y.astype(int)-x
        assert not diff.sum(0).any() and not diff.sum(1).any() and np.count_nonzero(diff)==4
        (i,u),(k,v) = np.argwhere(diff==-1)
        assert diff[i,v]==diff[k,u]==1
        da,db = [r["area"]/r["n"] for r in (a,b)]
        vals.append(dict(seed=seed,j=j,stages=(int(i+1),int(k+1)),nodes=(int(u+1),int(v+1)),
                         da=da,db=db,n=a["n"],cross=(da>=10)!=(db>=10),
                         low=max(da,db)<1,abs_r=abs(1/(1+da)-1/(1+db)),
                         copies=(int(x[i].sum()),int(x[k].sum())),
                         unique=int(((x[:,u]+x[:,v])*(x.sum(1)==1)).sum()),
                         join=(int(x[14]@x[15]),int(y[14]@y[15])),
                         pending=(a["pending"],b["pending"])))
    return vals


def main():
    files = sorted([*OLD.rglob("*.json"),*OLD.rglob("*.pt")])
    raw = "".join(f"{p.relative_to(OLD).as_posix()} {sha256(p.read_bytes()).hexdigest()}\n" for p in files)
    assert sha256(raw.encode()).hexdigest()==DIGEST
    meta = read(OLD/"manifest.json")
    assert meta["done"]
    parts = ["# REBUILD138　既有记录的结构和覆盖核查",
             f"只读 137 存档。合并摘要 `{DIGEST}`。编号从 1 开始，时间单位为秒。"
             "四次交换均与同一场景的 A 比较。按两个被交换阶段和两个相应节点分别建无向多重图，重边视为二环。"
             "首装的 CPU 残留、在途工作、链路和时钟输入均为零。"]
    forest_rows,coverage,details = [],[],[]
    witnesses = set()
    for label,seeds in (("训练",range(137790001,137790385)),("检验",range(137791001,137791097))):
        groups = [decode(s) for s in seeds]
        freq = Counter(tuple(forest([v[k] for v in g]) for k in ("stages","nodes")) for g in groups)
        forest_rows.append([label,len(seeds),freq[True,True],freq[True,False],freq[False,True],freq[False,False]])
        records = [v for g in groups for v in g]
        if label=="检验":
            novel = sum((v["stages"],tuple(sorted(v["nodes"]))) not in witnesses for v in records)
            parts.append(f"384 个检验交换中有 {novel} 个在训练中没有同时遇到相同的无序阶段对和无序节点对。")
        if label=="训练":
            for v in records:
                witnesses.add((v["stages"],tuple(sorted(v["nodes"]))))
        for i in range(23):
            subset = [v for v in records if not i or i in v["stages"]]
            high = [v for v in subset if v["cross"]]
            coverage.append([label,i or "全部",len(subset),len(set(v["seed"] for v in subset)),
                             sum(v["low"] for v in subset),len(high),len(set(v["seed"] for v in high)),
                             f'{max(v["abs_r"] for v in subset):.6f}'])
        for v in records:
            if not (v["cross"] or (v["seed"],v["j"]) in ((137790209,2),(137790372,2))):
                continue
            row = lambda name:"/".join(map(str,v[name]))
            details.append([label,v["seed"],v["j"],row("stages"),row("nodes"),row("copies"),v["unique"],
                            row("join"),f'{v["da"]:.6f}',f'{v["db"]:.6f}',row("pending"),f'{v["abs_r"]:.6f}'])
    assert not any(r[-1] for r in forest_rows)
    parts.extend(["## 每组四对的约束结构",table("集合 场景 两图无环 仅阶段无环 仅节点无环 两图有环",forest_rows),
                  "## 每个阶段的反馈覆盖",
                  "低表示 A、B 分摊都低于一秒，跨表示只有一方分摊至少十秒。每对计入两个阶段，不能直接加总。",
                  table("集合 行 交换数 场景数 低 跨 跨场景 最大绝对回报差",coverage),
                  "## 全部跨界记录及正文的两个训练反例",
                  "节点为交换前两行各自独占的节点。唯一为两端承载的全网唯一副本数。共置为 A/B 第 15 与 16 行共同位置个数。",
                  table("集合 场景 次序 两行 节点 副本数 唯一 共置 A分摊 B分摊 在途A/B 回报差绝对值",details)])
    cases = [v for v in records if v["cross"]]
    learning,impact = [],[]
    t = np.array([v["da"]-v["db"] for v in records])
    w = np.array([v["n"] for v in records])
    crossed = np.array([v["cross"] for v in records])
    for model in (12401,12402):
        for arm in ("one","eight","eight_sign"):
            history = []
            for e in range(5):
                rows = read(OLD/f"{model}-{arm}"/f"eval-{e}.json")[:len(groups)]
                assert [r["seed"] for r in rows]==list(seeds)
                p = np.array([r["p"] for r in rows]).mean(1).ravel()
                assert (p>0).all() and (p<1).all()
                history.append(p)
                terms = 1000*w*t*(p-.5)/w.sum()
                total = np.sum(terms)
                err = abs(1000*np.average(t*(p-.5),weights=w)-total)
                assert err<1e-9
                impact.append([model,arm,e*96,*(f"{z:.5f}" for z in (
                    terms[crossed].sum(),terms[~crossed].sum(),total))])
            for v,ps in zip(cases,np.array(history)[:,crossed].T):
                assert v["da"]>v["db"]
                seen = (v["stages"],tuple(sorted(v["nodes"]))) in witnesses
                learning.append([model,arm,v["seed"],v["j"],int(seen),*[f"{100*x:.3f}" for x in ps]])
    parts.extend(["## 既有权重在四个关键交换中的历史输出",
                  "仅复算已存输出。曾见表示训练中相同无序阶段对和相同无序节点对曾一起出现，未要求其他位置相同。"
                  "四个案例中 B 都更快。按两种参考各半列选中 B 的概率，单位为百分比。批次 0 为未训练。",
                  table("组 策略 场景 次序 曾见 0 96 192 288 384",learning),
                  "## 哪些配对贡献了全体检验时延的变化",
                  "相对等概率的期望节省，毫秒。每对计算起图分摊减换后分摊，乘选 B 概率减 0.5，再乘该对请求数占全部配对请求数的比例。"
                  "四对与其余 380 对按共同分母相加，不把同一场景的分支视作独立场景。",
                  table("组 策略 批次 跨界四对 其余380对 全样本",impact)])
    (OUT/"ARCHIVE.md").write_text("\n\n".join(parts)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
