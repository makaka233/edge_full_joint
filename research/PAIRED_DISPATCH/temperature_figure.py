"""Plot full-episode, matched-request interventions on S learning and its temperature."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties,fontManager
import numpy as np


def render(src,output):
    path='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
    if Path(path).is_file():
        fontManager.addfont(path)
        plt.rcParams['font.family']=FontProperties(fname=path).get_name()
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':False})
    fig,axs=plt.subplots(1,2,figsize=(10.1,4.7))
    fields=('s0_original_temperature','s32_original_temperature','s32_greedy')
    for col,(metric,axis) in enumerate((('mean_ms','惩罚端到端时延（ms）'),('reward','平均原始 Reward'))):
        ax=axs[col]
        for case,color in (('923','#176381'),('924','#a64c2c')):
            records=[json.loads(p.read_text()) for p in sorted(src.glob(f'*_{case}.json'))]
            assert len(records)==2
            raw=np.array([[r[k][metric] for k in fields] for r in records])
            y=raw.mean(axis=0)
            for row in raw:
                ax.scatter([0,1,2],row,color=color,alpha=.36,s=36)
            ax.plot(range(3),y,'-o',color=color,lw=2.5,ms=5,label=f'需求 {case}')
            for i,z in enumerate(y):
                ax.annotate((f'{z:.1f}' if metric=='mean_ms' else f'{z:.2f}'),(i,z),xytext=(0,10),
                            textcoords='offset points',ha='center',fontsize=9,color=color)
        ax.set_ylabel(axis)
        ax.set_xticks([0,1,2],['初始 S\n温度 0.5','32 GS 的 S\n温度 0.5','同一 32 GS 的 S\n温度 0'])
        ax.set_xlim(-.20,2.20)
        ax.margins(y=.20)
        ax.grid(axis='y',alpha=.22)
    fig.suptitle('学习调度参数与降低探索温度各带来多少收益',ha='left',x=.075,y=.98,fontsize=16,weight='bold')
    fig.text(.075,.875,'D/T 固定在 32 GS；每个模型完整执行相同的 168 窗。线为两个种子的均值，淡点为各种子。',fontsize=10)
    fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False)
    fig.tight_layout(rect=(.01,.12,.99,.835),w_pad=2.)
    fig.savefig(output,dpi=170)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    render(a.source,a.output)
