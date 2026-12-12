"""Render saved performance measurements without starting any simulation."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path('runs/results')/Path(__file__).parent.name
v=json.loads((root/'verification.log').read_text())
logs=[json.loads(line) for line in (root/'parallel/memory.jsonl').read_text().splitlines()]
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':10})
fig,axes=plt.subplots(1,3,figsize=(12,4.5),gridspec_kw={'width_ratios':[1,1,1.75]})
fig.subplots_adjust(left=.065,right=.975,top=.73,bottom=.19,wspace=.34)
fig.text(.035,.90,'工程性能终轮   /   单进程峰值工作集与五进程吞吐',fontsize=16,weight='bold')
fig.text(.035,.81,'左侧两图为种子 13 的 12 期连续运行，右图为种子 13 至 17 同时从零运行到第 8 期。',color='#43586c')
for ax,title,key in zip(axes[:2],['峰值工作集（MiB）','网络前向总耗时（秒）'],['peak_mib','forward']):
    values=[r[key] for r in v['baseline'].values()]+[v['serial'][key]]
    bars=ax.bar(['旧版 a','旧版 b','本轮'],values,width=.68,color=['#8597ac','#8597ac','#007b76'])
    ax.bar_label(bars,fmt='%.0f' if key=='peak_mib' else '%.2f',padding=3)
    ax.set_ylim(0,max(values)*1.24)
    ax.set_title(title,loc='left',fontsize=11)
ax=axes[2]
ts=[q['elapsed'] for q in logs]
ws=[q['sum_ws']/2**30 for q in logs]
ax.plot(ts,ws,color='#007b76',lw=1.6)
ax.fill_between(ts,ws,color='#007b76',alpha=.09)
ax.set_ylim(0,max(ws)*1.24)
ax.set_title('并行工作集之和（GiB，每 0.1 秒采样）',loc='left',fontsize=11)
ax.set_xlabel('批次经过时间（秒）')
ax.text(ts[ws.index(max(ws))],max(ws)+.12,f'峰值 {max(ws):.2f}',ha='right')
for ax in axes:
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',alpha=.20)
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=5)
fig.text(.035,.04,'工作集之和可能重复计算共享页，也可能漏掉采样间隔内的尖峰。并行批次包含进程启动、训练、检查点写入和退出。',fontsize=9,color='#43586c')
fig.savefig(root/'performance.png',dpi=145)
