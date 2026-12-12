# 独立复算及绘图

在项目根目录执行下面代码即可复核本次归档。只读取已发布记录时可以核对窗口数据及费用，逐请求终态、边界在途数量和分位数复核还需要本机 NPY 文件。此复核针对本次零超时结果，出现超时会报错。图片用独占写入，重绘时将 first_day.png 改成新文件名。使用 Windows 微软雅黑。

```python
from pathlib import Path
import csv, json, hashlib, os
import numpy as np

root=Path("runs/results/NATIVE7200_ENV_B_PHYSICS_20261212")
out=root/"final"
def read(p):
    return json.loads(p.read_text(encoding="utf8"))
def sha(b):
    return hashlib.sha256(b).hexdigest()
def rows(p):
    return list(csv.DictReader((out/p).open(encoding="utf8")))
def close(a,b):
    np.testing.assert_allclose(float(a),float(b),rtol=0,atol=1e-8)
summary,periods=rows("summary.csv"),rows("periods.csv")
assert len(summary)==8 and len(periods)==96
layouts=read(out/"layouts.json")
hw=read(Path("runs/results/NATIVE7200_ENV_B_20261212/verified/hardware_2026121201.json"))
def cost(mask):
    return 2/32*sum((mask.T@hw[f"stage_{r}_GiB"]/hw[f"{r}_GiB"]).sum() for r in ("ram","ssd"))
for k in ("20261113","20261117"):
    src=root/"paired"/k if k=="20261113" else out/k
    hashes=read(out/"first_source.json" if k=="20261113" else out/"receipt.json")["hashes"]
    for name,h in hashes.items():
        path=(src if k=="20261113" else out)/name
        if path.exists():
            assert sha(path.read_bytes())==h, path
    batch=read(src/"input.json")
    tape=None
    if (src/"requests.npy").exists():
        tape=np.load(src/"requests.npy",allow_pickle=False)
        assert sha(tape)==batch["abi_sha256"]
    for name,codes in layouts.items():
        s,=[r for r in summary if r["demand"]==k and r["arm"]==name]
        assert s["request_sha256"]==batch["abi_sha256"]
        path=[r for r in periods if r["demand"]==k and r["arm"]==name]
        log=[json.loads(line) for line in (src/(name+".jsonl")).read_text().splitlines()]
        if tape is not None:
            end=np.load(src/(name+"_terminal.npy"),allow_pickle=False)
            limit=batch["records"][-1]["first"]
            assert not (end[:limit]<=0).any()
            dt=(end[:limit]-tape["t"][:limit])*1000
            close(dt.mean(),s["completed_ms"])
            close(np.quantile(dt,.99),s["p99_completed_ms"])
        assert len(path)==len(log)==len(codes)==12
        assert sum(int(g["arrived"]) for g in path)==int(s["arrived"])==int(s["completed"])
        for idx,(g,record,code) in enumerate(zip(path,log,codes)):
            assert int(g["gs"])==idx+1
            assert all(str(v)==g[field] for field,v in record.items() if field in g)
            x=np.unpackbits(np.frombuffer(bytes.fromhex(code),dtype=np.uint8)).reshape(28,32).astype(bool)
            if not idx: old=x
            assert x.any(1).all() and (old!=x).sum()==int(g["changed_bits"])
            close(cost(x)*.08,g["holding"])
            close((cost(x&~old)+.25*cost(old&~x))*.04,g["switch"])
            old=x
            a=batch["records"][idx]
            assert int(g["arrived"])==a["count"]==int(g["completed"])
            if tape is not None:
                sl=slice(a["first"],a["first"]+a["count"])
                assert sha(end[sl])==g["terminal_sha256"]
                close(dt[sl].mean(),g["penalized_ms"])
                close(np.quantile(dt[sl],.99),g["p99_completed_ms"])
                assert (end[:sl.stop]>(idx+1)*7200).sum()==int(g["active"])
            close(g["reward_raw"],-.01*float(g["penalized_ms"])-float(g["holding"])-float(g["switch"]))
        for item,total in (("reward_raw","reward"),("holding","holding"),("switch","switch")):
            close(sum(float(g[item]) for g in path),s[total])
    print(k,"PASS","including local per-request records" if tape is not None else "published records only")

os.environ["MPLCONFIGDIR"]=str((root/"mpl-cache").resolve())
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"Microsoft YaHei","axes.unicode_minus":False,
                     "font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.edgecolor":"#bdc8d1","text.color":"#19374a","axes.labelcolor":"#19374a"})
fig,axes=plt.subplots(3,2,figsize=(12,8.4),sharex=True,sharey="row")
fig.subplots_adjust(left=.095,right=.975,top=.822,bottom=.112,hspace=.25,wspace=.10)
fig.text(.054,.944,"环境 B   |   首日部署对照",fontsize=18,weight="bold")
fig.text(.054,.903,"每条轨迹连续运行 24 小时，按到达期结算。竖虚线为 10:00，只有定时切换组更换部署。",fontsize=11)
styles=[("base","#294866","o","基础静态 · 140"),("office","#008378","s","办公静态 · 140"),
        ("thin","#b95024","^","缩减静态 · 112"),("switch","#7345b9","x","定时切换 · 140")]
for col,k in enumerate(["20261113","20261117"]):
    def series(a,field):
        return np.array([float(r[field]) for r in periods if r["arm"]==a and r["demand"]==k])
    axes[0,col].set_title("需求键  "+k,loc="left",weight="bold",color="#19374a")
    for j,field in enumerate(["reward_raw","penalized_ms","reward_raw"]):
        ax=axes[j,col]
        ax.grid(axis="y",color="#dee4e9",lw=.8)
        ax.axvline(5.5,color="#647c8e",ls="--",lw=1)
        if j==2: ax.axhline(0,color="#9facb6",lw=.9)
        for name,color,m,label in styles:
            y=series(name,field)
            if j==2:
                if name not in ("office","switch"): continue
                y=(y-series("base",field)).cumsum()
            ax.plot(range(1,13),y,color=color,marker=m,ms=5 if name=="switch" else 4,
                    lw=1.6,ls="--" if name=="switch" else "-",label=label,
                    markerfacecolor="white" if name!="switch" else color)
        ax.set_xticks(range(1,13))
        ax.margins(y=.13)
        ax.tick_params(length=0,pad=6,colors="#334e60")
    axes[-1,col].set_xlabel("GS  ·  每期 2 小时")
for ax,lab in zip(axes[:,0],["原始 Reward","平均惩罚 E2E（ms）","相对基础静态的累计净回报差"]):
    ax.set_ylabel(lab,labelpad=9)
fig.legend(*axes[0,0].get_legend_handles_labels(),ncol=4,loc="upper center",bbox_to_anchor=(.5,.90),frameon=False)
fig.text(.054,.024,"上两行保留全部原值，三条 140 副本曲线局部重叠。下行仅比较同副本数的方案，正值表示优于基础静态。",color="#485d6f")
with (root/"first_day.png").open("xb") as f:
    fig.savefig(f,format="png",dpi=165)
plt.close(fig)
```
