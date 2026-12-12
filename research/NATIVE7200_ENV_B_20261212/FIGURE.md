# 外生需求图复现

Windows 环境，使用项目根目录、Matplotlib 与微软雅黑。图仅显示原始半小时采样点。若目标已存在，新建文件模式会拒绝覆盖。请在复算时使用独立文件名。

```python
from pathlib import Path
import os, json
import numpy as np
root=Path("runs/results/NATIVE7200_ENV_B_20261212")
os.environ["MPLCONFIGDIR"]=str((root/"mpl-cache").resolve())
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
p=root/"verified"
hw=json.loads((p/"hardware_2026121201.json").read_text())
work=np.array([sum(hw["work_CU"][i] for i in chain) for chain in hw["services"]])
plt.rcParams.update({"font.family":"Microsoft YaHei","font.size":10,"axes.spines.top":False,
                     "axes.spines.right":False,"axes.edgecolor":"#97a9bc","text.color":"#162d46",
                     "xtick.color":"#465970","ytick.color":"#465970","axes.labelcolor":"#465970"})
fig,ax=plt.subplots(3,1,figsize=(12.2,8.6),gridspec_kw={"height_ratios":[1,1,1.2]})
fig.subplots_adjust(top=.864,hspace=.62,left=.081,right=.97,bottom=.113)
fig.text(.08,.946,"环境 B    |    外生需求与计算量",weight="bold",size=19)
fig.text(.08,.905,"两条 56 天需求，间隔 30 分钟取样    /    阴影为周末    /    未执行调度、排队或训练",size=11,color="#456078")
for i,(key,color) in enumerate([(20261113,"#156f91"),(20261117,"#a74c20")]):
    v=np.loadtxt(p/f"trace_{key}.csv",delimiter=",",skiprows=1)
    t=v[:,0]/86400
    ratio=v[:,8:]@work/sum(hw["cpu_CU_s"])
    a=ax[i]
    for k in range(8):
        a.axvspan(7*k+5,7*k+7,color="#eaf0f6",zorder=0)
    a.plot(t,ratio,lw=.85,c=color)
    a.set(xlim=(0,56),ylim=(0,.48),xticks=np.arange(0,57,7),yticks=[0,.1,.2,.3,.4])
    a.yaxis.set_major_formatter(PercentFormatter(1,0))
    a.set_title(f"需求键 {key}    ·    全网请求计算量 / CPU 容量",loc="left",fontsize=11,weight="bold")
    a.set_title(f"均值 {ratio.mean():.2%}     峰值 {ratio.max():.2%}",loc="right",fontsize=10,color=color)
    a.set_ylabel("计算量占比")
    a.grid(axis="y",alpha=.24)
    a.set_xlabel("相对时间（天）",loc="right")
a=ax[2]
for j,(name,color) in enumerate(zip(["居住区","办公区","商业区","综合区"],["#156f91","#ac4e28","#358460","#6956a2"])):
    a.plot(v[:336,0]/3600,v[:336,4+j],c=color,label=name,lw=1.6)
a.set(xlim=(0,168),ylim=(0,None),xticks=np.arange(0,169,24),ylabel="请求 / 秒")
a.set_xlabel("相对时间（小时）",loc="right")
a.set_title("需求键 20261117    ·    第一周各区域的请求强度",loc="left",fontsize=11,weight="bold")
a.legend(loc="lower center",ncol=4,frameon=False,bbox_to_anchor=(.78,1.0),fontsize=9)
a.grid(alpha=.24)
fig.text(.08,.028,"上图采用条件期望计算量，不能替代实际 CPU 利用率或 E2E。下图为区域来源强度，全部保留原采样点。",size=10,color="#456078")
with (root/"demand.png").open("xb") as f:
    fig.savefig(f,dpi=148,format="png")
```
