# 同状态分叉复现与字段说明

## 在 Windows 根目录重放

与本机执行相同的参数，改用新的输出目录。第一条需要上轮封存的环境输入、日 2 原始 chain 终态摘要、本地便携 Zig 及只读 S。第二条读取第一条输出的全部本地逐请求数组和检查点，校验分叉身份、动作归属、费用、每期时延分解、原始回报及多时域结果。不要把只含小文件的 Git 归档当成完整模型。

```powershell
python -B -m scripts.native_7200s pair-env-b --fork --output runs/results/NATIVE7200_ENV_B_FORK_20261212/repeat
python -B -m scripts.native_7200s pair-env-b --fork-audit runs/results/NATIVE7200_ENV_B_FORK_20261212/repeat --output runs/results/NATIVE7200_ENV_B_FORK_20261212/repeat_analysis
python -B -m pytest -p no:cacheprovider -q tests/native7200/test_environment_b.py tests/native7200/test_environment_b_pair.py tests/native7200/test_environment_b_transfer.py tests/native7200/test_environment_b_fork.py tests/native7200/test_configuration.py tests/native7200/test_config_audit.py tests/native7200/test_migration_boundaries.py --basetemp=runs/results/NATIVE7200_ENV_B_FORK_20261212/tmp_repeat
```

- 计分请求按唯一到达期结算，末尾仍注入真实背景到达并推进 1.50001 秒。所有 29 期结束时记录 active，末端未到截止期的在途请求不能直接解释为丢弃。每条路径完整汇总见各子目录 summary.csv。
- analysis/windows.csv 展开三条路径，共 696 行。KEEP、MOVE 前五期物理上仅执行一次，分支动作后终止的跨界请求可能使到达期计分不同。物理总执行量排除重复前缀。EARLY 从零时启用选定的新布局，前缀独立。三个方案均不读取其他分支正在执行的资源状态。
- horizons.csv 从 10 点开始统计后续到达请求，报告各段累计回报及费用、按请求计时和完整段的完成 P99。curves.csv 对三条路径分别从零点累加至同一时刻后求差。故前者直接相减与 vs_keep 之间还差 prefix_delta，后者已含该项。vs_best_static 为相对于原布局与事后选定新布局中当时累计回报较高者的差。delay_gain 的量纲为回报，正值有利。extra_holding 是换位减保持。switch_cost 是从原布局切到新布局的一次费用。
- cases.csv 汇总 48 小时的曲线差、迁移位置及回本时刻。first_h 是第一次累计严格为正的两小时观测点，sustained_h 是从此直到观测结束均为正的最早观测点。若为 48，仅在末点满足，不能声称此后一直有效。空值表示未观察到。positive_windows 是 24 个动作后窗口中逐期回报较好的次数。时延列为 MOVE 减 KEEP 的毫秒差，负值有利，cpu_idle 与 inter_idle 沿实际执行路径按空载能力计算。services.csv 在动作后按被移动阶段所属服务与其余服务分别汇总；其余服务也共享物理资源。
- 每个状态文件夹下 fork.chk、requests.npy、*_terminal.npy、*_ticks.npy 和 *_hosts.npy 的 SHA256 见 hashes.json。主机编码为节点号加一，零为尚未派发。时间数组记录每个请求、每个阶段的派发与 CPU 入队秒数。终态符号表示正常或超时。检查点只在相同场景表和引擎下恢复。环境中 CPU、有线队列和无线快照保留在原始 JSONL，每 300 秒一次。

## 使用 Git 证据自行核对和绘图

脚本只使用已发布小文件。已归档的两张图片以独占写入保护，重绘请将下列文件名改为新的名称。脚本不加载模型，不执行物理仿真。

```powershell
python -B -c "from pathlib import Path; exec(Path('research/NATIVE7200_ENV_B_FORK_20261212/REPRODUCE.md').read_text(encoding='utf8').split(chr(96)*3+'python')[1].split(chr(96)*3)[0])"
```

```python
from pathlib import Path
import csv, hashlib, json, os
import numpy as np

root=Path("runs/results/NATIVE7200_ENV_B_FORK_20261212")
raw=root/"physical"
report=root/"analysis"
def load(p):
    return json.loads(p.read_text(encoding="utf8"))
def verify(p,h):
    assert hashlib.sha256(p.read_bytes()).hexdigest()==h,p
def rows(p):
    with p.open(encoding="utf8") as f:
        return list(csv.DictReader(f))
for f,h in load(raw/"receipt.json")["hashes"].items():
    verify(raw/f,h)
    for name,value in load(raw/f).items():
        if not name.endswith((".chk",".npy")):
            verify((raw/f).parent/name,value)
for f,h in load(report/"audit.json")["hashes"].items():
    verify(report/f,h)
cases=rows(report/"cases.csv")
windows=rows(report/"windows.csv")
curves=rows(report/"curves.csv")
horizons=rows(report/"horizons.csv")
assert (len(cases),len(windows),len(curves),len(horizons))==(8,696,192,120)
def group(table,r):
    return [t for t in table if all(t[k]==r[k] for k in ("hardware","day","demand"))]
def array(series,k):
    return np.array([float(x[k]) for x in series])
def check(x,y):
    np.testing.assert_allclose(x,y,rtol=0,atol=1e-7)
def paths(case):
    return {a:[w for w in group(windows,case) if w["arm"]==a] for a in ("keep","move","early")}
for case in cases:
    series=paths(case)
    cumulative={}
    source=raw/case["hardware"]/("day"+case["day"])/case["demand"]
    for arm,data in series.items():
        assert len(data)==29
        native=[json.loads(r) for r in (source/(arm+".jsonl")).read_text().splitlines()]
        for k in ("reward_raw","arrived","penalized_ms","holding","switch","timeouts","active"):
            check(array(native,k),array(data,k))
        check(array(data,"penalized_ms"),sum(array(data,k) for k in ("cpu","access","inter","wireless","penalty")))
        check(array(data,"reward_raw"),-.01*array(data,"penalized_ms")-array(data,"switch")-array(data,"holding"))
        cumulative[arm]=np.cumsum(array(data,"reward_raw"))[5:]
    result=group(curves,case)
    check(array(result,"hours"),np.arange(2,49,2))
    for other in ("keep","early"):
        check(array(result,"vs_"+other),cumulative["move"]-cumulative[other])
    check(array(result,"vs_best_static"),np.minimum(array(result,"vs_keep"),array(result,"vs_early")))
    check(array(result,"vs_keep"),array(result,"delay_gain")-array(result,"extra_holding")-array(result,"switch_cost"))
    for row in group(horizons,case):
        records=series[row["arm"]][5:5+int(row["hours"])//2]
        check(float(row["penalized_ms"]),np.average(array(records,"penalized_ms"),weights=array(records,"arrived")))
        check(float(row["reward"]),array(records,"reward_raw").sum())
    check(float(case["vs_best_static"]),array(result,"vs_best_static")[-1])
print("PASS: 8 checkpoints, 192 horizons, 696 path rows including shared prefix")

os.environ["MPLCONFIGDIR"]=str((root/"mpl-cache").resolve())
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"Microsoft YaHei","axes.unicode_minus":False,
    "font.size":10,"axes.spines.top":False,"axes.spines.right":False,
    "axes.edgecolor":"#bbc7d1","text.color":"#19374a","axes.labelcolor":"#19374a",
    "xtick.color":"#3c5366","ytick.color":"#3c5366"})
def title(r):
    return "硬件 "+r["hardware"][-2:]+"   ·   D"+r["day"]+"   ·   需求 "+r["demand"][-2:]
def save(fig,name):
    with (root/name).open("xb") as f:
        fig.savefig(f,format="png",dpi=135)
    plt.close(fig)
fig,axes=plt.subplots(4,2,figsize=(12,12.5))
fig.subplots_adjust(left=.09,right=.965,top=.875,bottom=.09,hspace=.52,wspace=.25)
fig.text(.06,.95,"从共址布局换位一次，48 小时内是否回本？",fontsize=18,weight="bold")
fig.text(.06,.919,"两条曲线均高于零，表示切换在这一观察点同时超过两个静态对照。各图纵轴独立。")
for ax,case in zip(axes.flat,cases):
    data=group(curves,case)
    ax.grid(axis="y",color="#e5ebf0")
    ax.axhline(0,color="#435567",lw=.9)
    for k,color,lab,ls in [("vs_keep","#087d75","相对保持原布局","-"),("vs_early","#bf5a27","相对开局即用新布局","--")]:
        ax.plot(array(data,"hours"),array(data,k),lw=1.8,color=color,label=lab,ls=ls,marker="o",ms=2.6)
    ax.set_title(title(case),loc="left",weight="bold")
    ax.set_xticks([2,8,16,24,32,40,48])
    ax.set_ylabel("累计回报差")
    ax.margins(y=.13)
for ax in axes[-1]: ax.set_xlabel("换位后经过的仿真小时")
fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.5,.914),ncol=2,frameon=False)
fig.text(.06,.026,"按到达期结算，自各自零时累加，保留跨界请求差和实际费用。开局即用新布局仅作离线比较。")
save(fig,"recovery.png")

fig,axes=plt.subplots(8,2,figsize=(13,16))
fig.subplots_adjust(left=.135,right=.97,top=.905,bottom=.065,hspace=.29,wspace=.18)
fig.text(.05,.958,"8 个物理状态的原始 Reward 和平均惩罚时延",fontsize=18,weight="bold")
for i,case in enumerate(cases):
    for j,(field,lab) in enumerate([("reward_raw","原始 Reward"),("penalized_ms","平均惩罚 E2E（ms）")]):
        ax=axes[i,j]
        ax.axvspan(1,5.5,color="#edf1f6")
        ax.grid(axis="y",color="#e3e9ee")
        for (arm,path),name,c,ls in zip(paths(case).items(),["保持原布局","10 点换位","开局即用新布局"],
                ["#294866","#008378","#c56425"],["-","--",":"]):
            ax.plot(range(1,30),array(path,field),color=c,ls=ls,lw=1.7,label=name)
        if i==0: ax.set_title(lab,loc="left",weight="bold")
        if j==0: ax.set_ylabel(title(case).replace("   ·   ","\n"),rotation=0,labelpad=34,va="center")
        ax.set_xticks([1,5,9,13,17,21,25,29])
        if i<7: ax.tick_params(labelbottom=False)
        else: ax.set_xlabel("GS  ·  每期 2 小时")
fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.5,.948),ncol=3,frameon=False)
fig.text(.05,.019,"阴影为切换前 5 期。每行独立启动，前两条路径共享前缀。原值无平滑，部分曲线重合。")
save(fig,"raw.png")
```
