"""Read only the paired timing logs. No model or native build required."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path("runs/results") / Path(__file__).parent.name
runs = [[json.loads(s) for s in (root/tag/'timing.jsonl').read_text().splitlines()]
        for tag in ('baseline','optimized')]
a,b = (r[-1] for r in runs)
assert a['traffic']==b['traffic'] and a['dispatch_hash64']==b['dispatch_hash64']
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':10})
fig,(left,right) = plt.subplots(1,2,figsize=(11,4.6))
fig.subplots_adjust(left=.13,right=.965,top=.73,bottom=.19,wspace=.44)
fig.text(.035,.90,'调度计算优化   /   连续三个 7200 秒窗口',weight='bold',fontsize=17)
fig.text(.035,.815,f"种子 13    ·    {a['requests']:,} 个主窗请求    ·    含学习与保存的总耗时  {a['total_s']:.2f} → {b['total_s']:.2f} 秒",color='#445166',fontsize=11)
for i,(r,c,name) in enumerate([(a,'#748ba5','第一轮版本'),(b,'#027d72','第二轮版本')]):
    offset = -.18 if not i else .18
    steps = [0]+[q['advance_s'] for q in r['boundaries']]
    times = [y-x for x,y in zip(steps,steps[1:])]
    items = [r[k] for k in ('nonfinal_s','final_s','heuristic_s')]
    for ax,vals in ((left,items),(right,times)):
        bars=ax.barh([n+offset for n in range(3)],vals,height=.31,color=c,label=name)
        ax.bar_label(bars,fmt='%.3f',padding=3,fontsize=9)
for ax,title,ticks,limit in [
    (left,'三期派发分项，含尾窗（秒）',['非末阶段特征','末阶段特征','启发式分支'],5.9),
    (right,'各期 C++ 推进，不含尾窗（秒）',['GS 1','GS 2','GS 3'],8.4)]:
    ax.set_title(title,fontsize=11,loc='left')
    ax.set_yticks(range(3),ticks)
    ax.invert_yaxis()
    ax.set_xlim(0,limit)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    ax.grid(axis='x',alpha=.24)
    ax.set_axisbelow(True)
left.legend(loc='lower right',frameon=False)
fig.text(.035,.045,'第一轮版本第二期出现额外耗时，未删减。每版各一条连续轨迹，图中耗时不代表长期均值。',fontsize=10,color='#445166')
fig.savefig(root/'dispatch.png',dpi=145)
