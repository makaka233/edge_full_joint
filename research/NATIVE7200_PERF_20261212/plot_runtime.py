"""Plot the paired raw timings without loading any checkpoint."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

folder = Path("runs/results/NATIVE7200_PERF_20261212")
rows = [json.loads((folder/tag/"timing.jsonl").read_text().splitlines()[-1])
        for tag in ("baseline","optimized")]
assert rows[0]["traffic"] == rows[1]["traffic"] and rows[0]["seconds"] == rows[1]["seconds"] == 7200
plt.rcParams.update({"font.family":"Microsoft YaHei","font.size":11})
fig,axes = plt.subplots(1,2,figsize=(11,4.2),gridspec_kw={"width_ratios":[1,1.15]})
fig.subplots_adjust(left=.12,right=.98,top=.73,bottom=.16,wspace=.43)
fig.text(.025,.9,f"7200 秒物理窗口  |  单窗耗时从 {rows[0]['total_s']:.2f} 秒降至 {rows[1]['total_s']:.2f} 秒",fontsize=17,weight="bold")
fig.text(.025,.81,f"种子 {rows[0]['seed']}   /   {rows[0]['requests']:,} 个主窗请求   /   每版各测一次   /   单位为秒，两图横轴刻度不同",color="#45566a")
for ax,fields,labels,limit in [
    (axes[0],["total_s","inference_s"],["完整流程","调度前向"],52),
    (axes[1],["generate_s","other_dispatch_s","physical_events_s","inject_s"],
     ["请求生成","其余派发","物理事件","请求注入"],3.45)]:
    for i,(row,c,label) in enumerate(zip(rows,["#8297ae","#007b76"],["基线","优化后"])):
        bars=ax.barh([k+i*.35 for k in range(len(fields))],[row[k] for k in fields],
                     color=c,label=label,height=.30)
        ax.bar_label(bars,fmt="%.3f",padding=3,fontsize=9)
    ax.set_yticks([k+.175 for k in range(len(fields))],labels)
    ax.invert_yaxis()
    ax.set_xlim(0,limit)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    ax.set_axisbelow(True)
    ax.grid(axis="x",alpha=.25)
axes[0].legend(loc="lower right",frameon=False)
fig.text(.025,.035,"完整流程包括学习、检查点和诊断开销。物理事件按推进耗时扣除全部派发计时估算。",fontsize=9,color="#45566a")
fig.savefig(folder/"runtime.png",dpi=160)
