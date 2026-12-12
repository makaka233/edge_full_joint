# 在 Windows 根目录复核固定资源连续性

物理运行提交 `55cb19c49989ca69f0dc6b3bd3ec27effa4ce49a`。后续仅修订命令预览、说明、报告及证据。需本项目的便携 Zig、Python 与 NumPy，复核图另需 Matplotlib 和微软雅黑。用 PowerShell 从仓库根目录运行。已有记录会阻止同名输出，重放时把命令与下文 Python 中的 NATIVE7200_ENV_B_CONTINUITY_20261212 一起换成新的结果目录名，历史两轮目录保持原样。不要清理旧证据。仅复算已提交原始数据时，把两个代码块中的 `root/"review"` 一并改为未占用的子目录名，例如 `root/"review_again"`。

## 运行命令

```powershell
python -B -m scripts.native_7200s env-b --demand-key 20261113 --layout tests/fixtures/native7200/environment_b_layout.json --steps 3 --output runs/results/NATIVE7200_ENV_B_CONTINUITY_20261212/full13
python -B -m scripts.native_7200s env-b --demand-key 20261113 --layout tests/fixtures/native7200/environment_b_layout.json --steps 1 --output runs/results/NATIVE7200_ENV_B_CONTINUITY_20261212/prefix13
python -B -m scripts.native_7200s env-b --resume runs/results/NATIVE7200_ENV_B_CONTINUITY_20261212/prefix13 --steps 2 --output runs/results/NATIVE7200_ENV_B_CONTINUITY_20261212/resume13
python -B -m scripts.native_7200s env-b --demand-key 20261117 --layout tests/fixtures/native7200/environment_b_layout.json --steps 3 --output runs/results/NATIVE7200_ENV_B_CONTINUITY_20261212/full17
```

负对照分别预期退出 1、2，均无输出目录。回归的 basetemp 应选全新路径。

```powershell
python -B -m scripts.native_7200s env-b --resume runs/results/NATIVE7200_ENV_B_CONTINUITY_20261212/prefix13 --demand-key 20261117 --steps 1 --output runs/results/NATIVE7200_ENV_B_CONTINUITY_20261212/reject0
python -B -m scripts.native_7200s env-b --resume runs/results/NATIVE7200_ENV_B_CONTINUITY_20261212/prefix13 --hardware-key 2026121202 --steps 1 --output runs/results/NATIVE7200_ENV_B_CONTINUITY_20261212/reject1
python -B -m pytest -p no:cacheprovider -q tests/native7200/test_environment_b.py tests/native7200/test_environment_b_pair.py tests/native7200/test_environment_b_transfer.py tests/native7200/test_environment_b_fork.py tests/native7200/test_fixed_environment_b.py tests/native7200/test_configuration.py tests/native7200/test_config_audit.py tests/native7200/test_migration_boundaries.py --basetemp=runs/results/NATIVE7200_ENV_B_CONTINUITY_20261212/tmp
```

完整本地断点包括 checkpoint.json、engine.chk、cohort.npz。仓库提交断点摘要和资源采样，跨机器重放先重建 prefix13。原始运行的 commit 由 identity.json 记录，使用与旧版不同的运行标识时，按实际源码清单、配置、需求、编译器和 NumPy 身份核验。不要在不同构建间复制原生二进制状态。

## 证据复算

下列两条命令分别运行本文的核对代码和绘图代码。只读取已生成的物理输出及历史配对结果，不消耗新物理 GS。

```powershell
python -B -c "from pathlib import Path; exec(Path('research/NATIVE7200_ENV_B_CONTINUITY_20261212/REPRODUCE.md').read_text(encoding='utf8').split(chr(96)*3+'python')[1].split(chr(96)*3)[0])"
python -B -c "from pathlib import Path; exec(Path('research/NATIVE7200_ENV_B_CONTINUITY_20261212/REPRODUCE.md').read_text(encoding='utf8').split(chr(96)*3+'python')[2].split(chr(96)*3)[0])"
```

```python
from pathlib import Path
import csv, hashlib, json
import numpy as np
from edge_joint.native7200.environment_b import SPEC, Demand, H, capacity, read, table, dump, digest

root=Path("runs/results/NATIVE7200_ENV_B_CONTINUITY_20261212")
prev=Path("runs/results/NATIVE7200_ENV_B_20261212/verified")
transfer=Path("runs/results/NATIVE7200_ENV_B_TRANSFER_20261212/analysis")
spec=read(SPEC)
hw=spec["hardware"]
assert hw==read(prev/"hardware_2026121201.json")
folder=root/"review"
folder.mkdir()
def rows(p):
    with p.open(encoding="utf8") as f:
        return list(csv.DictReader(f))
def vec(r,f):
    return np.array([float(x[f]) for x in r])
def longest(a):
    edges=np.diff(np.r_[0,np.asarray(a,int),0])
    return int(np.max(np.flatnonzero(edges==-1)-np.flatnonzero(edges==1),initial=0))
def check(a,b):
    np.testing.assert_allclose(a,b,atol=1e-8,rtol=0)
cpu=np.array(hw["cpu_CU_s"]).reshape(4,8).sum(1)
work=np.array([sum(hw["work_CU"][k] for k in s) for s in hw["services"]])
pressure=[]
report={}
for key in spec["demand_keys"]:
    dem=Demand(spec,key)
    old=rows(prev/f"trace_{key}.csv")
    avg=[]
    for p in range(dem.steps):
        cohort=dem.interval(p)
        points=[]
        for i in range(4):
            t=p*H+i*1800
            v,active,away=dem.snapshot(cohort,t)
            v=v.reshape(4,8,10).sum(1)
            check([t,active,away,v.sum(),*v.sum(1),*v.sum(0)],[float(z) for z in old[p*4+i].values()])
            points.append(v)
        avg.append(np.mean(points,axis=0))
    avg=np.array(avg)
    load=avg@work
    regional=load/cpu
    total=load.sum(1)/cpu.sum()
    normalized=avg/avg.sum((1,2),keepdims=True)
    joint=.5*np.abs(np.diff(normalized,axis=0)).sum((1,2))
    shift=.5*np.abs(np.diff(normalized.sum(2),axis=0)).sum(1)
    mix=.5*np.abs(np.diff(normalized.sum(1),axis=0)).sum(1)
    for j in range(len(load)):
        pressure.append(dict(key=key,gs=j+1,day=j//12,start_hour=j%12*2,
            total_ratio=total[j],**dict(zip(hw["regions"],regional[j])),
            region_tv=shift[j-1] if j else None,service_tv=mix[j-1] if j else None,
            joint_tv=joint[j-1] if j else None))
    report[key]=dict(global_min_mean_max=[total.min(),total.mean(),total.max()],
        regional_max=regional.max(0).tolist(),over_local=(regional>1).sum(0).tolist(),
        peak_region_periods=np.bincount(regional.argmax(1),minlength=4).tolist(),
        longest_over_h=[2*longest(col>1) for col in regional.T],
        region_tv_mean=shift.mean(),service_tv_mean=mix.mean(),joint_tv_mean=joint.mean(),
        joint_tv_p95=np.quantile(joint,.95))
table(folder/"pressure.csv",pressure)
archive=transfer/"windows.csv"
assert digest(archive)==read(transfer/"audit.json")["hashes"][archive.name]
archive_rows=rows(archive)
static=["base","office","chain"]
ranks=[]
for key in spec["demand_keys"]:
    for day in (0,2,5):
        group=[w for w in archive_rows if int(w["hardware"])==hw["key"] and int(w["day"])==day and int(w["demand"])==key]
        rewards={}
        for a in static+["clock"]:
            arm=[w for w in group if w["arm"]==a]
            check(vec(arm,"gs"),range(1,13))
            rewards[a]=vec(arm,"reward")
        delta=rewards["chain"]-np.maximum(rewards["base"],rewards["office"])
        ranks.append(dict(key=key,day=day,chain_wins=int((delta>0).sum()),
            longest_loss_h=2*longest(delta<0),min_gap=delta.min(),max_gap=delta.max(),
            **{a:r.sum() for a,r in rewards.items()}))
table(folder/"ranks.csv",ranks)
print(report,ranks)
dump(folder/"supply.json",dict(hardware=hw["key"],cpu_by_region=cpu.tolist(),demand=report,
    previous_windows_sha256=digest(archive),configuration_sha256=digest(SPEC)))

totals={}
for name in ("full13","prefix13","resume13","full17"):
    d=root/name
    assert read(d/"hardware.json")==hw
    rec=read(d/"receipt.json")
    periods=rows(d/"periods.csv")
    assert rec["periods_sha256"]==digest(d/"periods.csv")
    assert rec["target_requests"]==rec["settled"]==sum(int(w["arrived"]) for w in periods)
    state=read(d/"checkpoint.json")
    assert rec["boundary_s"]==len(periods)*H and len(state["periods"])==len(periods)
    for w in periods:
        assert int(w["completed"])+int(w["timeouts"])==int(w["arrived"])
        check(float(w["reward_raw"]),-float(w["penalized_ms"])/100-float(w["holding"])-float(w["switch"]))
    samples=[]
    for f in sorted(d.glob("resources_*.npy")):
        v=np.load(f)
        ix=int(f.stem[-4:])-1
        assert v.shape==(24,168,5)
        np.testing.assert_array_equal(v[:,:,0],np.broadcast_to(capacity(hw),(24,168)))
        assert hashlib.sha256(v).hexdigest()==periods[ix]["samples_sha256"]
        if name in ("prefix13","resume13"):
            np.testing.assert_array_equal(v,np.load(root/"full13"/f.name))
        samples.append(v)
    arr=np.concatenate(samples)
    assert len(samples)==dict(full13=3,full17=3,prefix13=1,resume13=2)[name]
    varying=(np.ptp(arr[:,:,2],axis=0)>0)
    totals[name]=dict(executed_steps=len(samples),executed_requests=sum(int(w["arrived"]) for w in periods[-len(samples):]),
        active_before_tail=int(periods[-1]["active"]),timeouts=sum(int(w["timeouts"]) for w in periods),
        varied_rate_cpu=int(varying[:32].sum()),varied_rate_wire=int(varying[32:136].sum()),
        max_work_error=max(vec(periods,"work_error")),max_capacity_error=max(vec(periods,"capacity_error")),
        periods_sha256=rec["periods_sha256"])
assert totals["full13"]["periods_sha256"]==totals["resume13"]["periods_sha256"]
assert read(root/"resume13"/"identity.json")["resume_sha256"]==digest(root/"prefix13"/"checkpoint.json")
assert digest(root/"resume13"/"checkpoint.json")==digest(root/"full13"/"checkpoint.json")
chain=[w for w in archive_rows if int(w["hardware"])==hw["key"] and w["arm"]=="chain"]
assert len(chain)==72
summary=dict(weighted_cross_share=np.average(vec(chain,"cross"),weights=vec(chain,"transitions")),
             **{f:np.average(vec(chain,f),weights=vec(chain,"n")) for f in ("inter","inter_idle","cpu","cpu_idle","e2e")})
dump(folder/"continuity.json",dict(runs=totals,previous_chain=summary))
print(totals,summary)

```

```python
from pathlib import Path
import os, csv, hashlib, json
import numpy as np
root=Path("runs/results/NATIVE7200_ENV_B_CONTINUITY_20261212")
folder=root/"review"
os.environ["MPLCONFIGDIR"]=str(root/"mpl-cache")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"Microsoft YaHei","axes.unicode_minus":False,"axes.spines.top":False,"axes.spines.right":False})
def rows(p):
    with p.open(encoding="utf8") as f:
        return list(csv.DictReader(f))
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
for f in ("checkpoint.json","periods.csv"):
    assert digest(root/"full13"/f)==digest(root/"resume13"/f)
transfer=Path("runs/results/NATIVE7200_ENV_B_TRANSFER_20261212/analysis")
fork=Path("runs/results/NATIVE7200_ENV_B_FORK_20261212/analysis")
def archive(d,file):
    assert digest(d/file)==json.loads((d/"audit.json").read_text(encoding="utf8"))["hashes"][file]
    return [r for r in rows(d/file) if r["hardware"]=="2026121201"]
w=archive(transfer,"windows.csv")
curves=archive(fork,"curves.csv")
pressure=rows(folder/"pressure.csv")
fig,axes=plt.subplots(3,2,figsize=(11,9),layout="constrained",sharey="row")
colors=["#2063ab","#cf562c","#008474","#7847aa"]
deltas=[]
for col,key in enumerate(["20261113","20261117"]):
    top,mid,bottom=axes[:,col]
    first=[r for r in pressure if r["key"]==key and int(r["day"])<7]
    for i,(name,title) in enumerate(zip(["residential","office","commercial","mixed"],["住宅","办公","商业","混合"])):
        top.plot(np.arange(84)/12,[float(r[name])*100 for r in first],color=colors[i],lw=1.5,label=title)
    top.set_title("需求 "+key+"    |    首周源区计算需求 / 区域算力",loc="left")
    top.set(xlabel="天（从 0 起）",xlim=(0,7),ylim=(0,90))
    for i,day in enumerate(["0","2","5"]):
        group=[r for r in w if r["day"]==day and r["demand"]==key]
        def reward(a):
            data=[r for r in group if r["arm"]==a]
            assert [int(r["gs"]) for r in data]==list(range(1,13))
            return np.array([float(r["reward"]) for r in data])
        gap=reward("chain")-np.maximum(reward("office"),reward("base"))
        deltas.extend(gap)
        mid.plot(np.arange(2,25,2),gap,marker="o",ms=3.5,color=colors[i],label="D"+day)
    mid.set_title("共址布局相对另两张静态布局中较好者的单期净差",loc="left")
    mid.set(xlabel="各独立日内的期末小时",xticks=range(2,25,2))
    for i,day in enumerate(["2","12"]):
        data=[r for r in curves if r["day"]==day and r["demand"]==key]
        assert [int(r["hours"]) for r in data]==list(range(2,49,2))
        bottom.plot(np.arange(2,49,2),[float(r["vs_keep"]) for r in data],color=colors[1+2*i],marker="o",ms=3,label="D"+day)
    bottom.set_title("同状态分叉，单副本换位相对 KEEP 的累计净差",loc="left")
    bottom.set(xlabel="换位后小时",xticks=[2,8,16,24,32,40,48])
    for ax in (top,mid,bottom):
        ax.grid(axis="y",alpha=.18)
        ax.axhline(0,color="#333333",lw=.75)
        ax.legend(ncol=4,fontsize=9,frameon=False,loc="upper right" if ax is top else "lower left" if ax is bottom else "upper left")
for ax,title in zip(axes[:,0],["源区负荷估计（%）","单期 Reward 差","累计 Reward 差"]):
    ax.set_ylabel(title)
fig.suptitle("固定硬件 01    |    热点变化与重部署收益",fontweight="bold",fontsize=16)
fig.savefig(folder/"opportunity.png",dpi=155)
print(len(deltas),sum(x>0 for x in deltas),sum(max(-x,0) for x in deltas))

```
