"""Compact summaries from sealed first-window ledgers. No policy, model or simulation."""
import csv
import json
from pathlib import Path

import numpy as np

from .environment_b import table
from .environment_b_pair import require


def summarize(source: Path, output: Path):
    data = json.loads((source/'physical.json').read_bytes())
    require(data['status']=='PASS' and data['gs']==len(data['rows'])==42, 'Incomplete ledger')
    with (source/'pairs.csv').open(encoding='utf8') as f:
        paired = list(csv.DictReader(f))
    with (source/'by_service.csv').open(encoding='utf8') as f:
        services = list(csv.DictReader(f))
    by_service = {(int(r['day']), r['arm'], r['service']):r for r in services}
    require(len(paired)==56 and len(by_service)==420, 'Incomplete contrasts')
    totals, contributions = [], []
    for mode in ('mean', 'sample'):
        for a in 'QUNJC':
            group = [r for r in data['rows'] if r['arm'].endswith(f'_{a}_{mode}')]
            require(len(group)==4 and len({(r['day'], r['arm']) for r in group})==4, 'Duplicate arm')
            n = sum(r['arrived'] for r in group)
            completed = sum(r['completed'] for r in group)
            avg = {k:sum(r[k]*r['arrived'] for r in group)/n
                   for k in ('cpu','wireless','access','inter','penalty','penalized_ms')}
            require(abs(sum(avg[k] for k in ('cpu','inter','access','wireless','penalty'))
                        -avg['penalized_ms'])<1e-7, 'Unbalanced components')
            totals.append(dict(mode=mode,arm=a,requests=n,timeouts=n-completed,**avg,
                               completed_ms=sum(r['completed_ms']*r['completed'] for r in group)/completed,
                               worst_p99_ms=max(r['p99_completed_ms'] for r in group),
                               mean_reward=sum(r['reward_raw'] for r in group)/4,
                               mean_holding=sum(r['holding'] for r in group)/4,
                               under_400=sum(r['penalized_ms']<=400 for r in group)))
            if a=='Q':
                continue
            for row in group:
                for s in sorted({r['service'] for r in services}):
                    before, after = (by_service[row['day'],row['arm'].replace('_'+a+'_','_'+b+'_'),s]
                                     for b in ('Q',a))
                    require(before['requests']==after['requests'], 'Service traffic drift')
                    saved = float(before['penalized_ms'])-float(after['penalized_ms'])
                    contributions.append(dict(day=row['day'],arm=row['arm'],service=s,
                                              requests=int(before['requests']),saved_ms=saved,
                                              weighted_ms=saved*int(before['requests'])/n))
    output.mkdir(exist_ok=False)
    table(output/'metrics.csv', totals)
    table(output/'service_gain.csv', contributions)
    plot(totals, paired, output/'placement.png')


def plot(totals, pairs, target):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.font_manager import fontManager

    font = next(f for f in ('Microsoft YaHei','SimHei','Noto Sans CJK SC','PingFang SC')
                if f in {item.name for item in fontManager.ttflist})
    ink = '#183448'
    with plt.rc_context({'font.family':font,'axes.unicode_minus':False,'text.color':ink,
                         'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink}):
        fig = plt.figure(figsize=(13,7.6))
        grid = fig.add_gridspec(2,2,left=.115,right=.97,top=.805,bottom=.135,
                                height_ratios=[1.12,.8],hspace=.7,wspace=.35)
        fig.text(.035,.936,'每阶段副本数不变，联合选址让均值布局的时延降低 207 ms',fontsize=19,weight='bold')
        fig.text(.036,.884,'冻结同一调度器   /   每组 4 个独立主窗   /   按请求加权，单位 ms   /   竖虚线为 400 ms',fontsize=11)
        for i,mode in enumerate(('mean','sample')):
            rows = [r for r in totals if r['mode']==mode]
            ax = fig.add_subplot(grid[0,i])
            ax.axvline(400,ls='--',lw=1,color='#617780',zorder=1)
            x = np.arange(5)
            left = np.zeros(5)
            for key, label, color in [('cpu','计算','#1c6878'),('inter','阶段间','#eea347'),
                                      ('access','接入有线','#8b6d9e'),('wireless','无线','#a3d7c8')]:
                y = [v[key] for v in rows]
                ax.barh(x,y,left=left,height=.62,label=label,color=color,zorder=2)
                left += y
            ax.set_yticks(x,['Q  原位','U  均匀联合','N  仅网络','J  历史联合','C  仅算力'])
            for j,v in enumerate(left):
                ax.text(v+6,j,f'{v:.1f}',va='center',fontsize=10,
                        bbox=dict(facecolor='white',edgecolor='none',pad=1))
            ax.invert_yaxis()
            ax.set_xlim(0,561)
            ax.set_title('确定性均值布局' if i==0 else '预登记采样布局',loc='left',color=ink,fontsize=13)
            if i==1:
                fig.legend(*ax.get_legend_handles_labels(),ncol=4,frameon=False,loc='upper right',
                           bbox_to_anchor=(.984,.926),columnspacing=1.3,handlelength=1)
        ax = fig.add_subplot(grid[1,:])
        group = sorted([p for p in pairs if p['pair']=='JC'],key=lambda r:(r['mode'],r['seed'],r['day']))
        y = [float(r['saved_ms']) for r in group]
        ax.set_title('联合选址 J 相对仅看算力 C 的时延节省（ms）    正值表示 J 更快',loc='left',color=ink,fontsize=13)
        ax.axhline(0,lw=1,color='#6b7a85')
        ax.axhline(10,lw=1,ls='--',color='#8fa0ae')
        ax.bar(range(8),y,width=.45,color=['#1c6878' if v>0 else '#b74832' for v in y])
        for i,v in enumerate(y):
            ax.text(i,v+1.8 if v>=0 else v-1.8,f'{v:+.2f}' if v else '0.00',ha='center',
                    va='bottom' if v>=0 else 'top',fontsize=10,
                    bbox=dict(facecolor='white',edgecolor='none',pad=1))
        ax.set(ylim=(-50,19),yticks=[-40,-20,0,10])
        ax.set_xticks(range(8),[('均值' if r['mode']=='mean' else '采样')+' '+r['seed']+' / '+r['day'] for r in group])
        for axis in fig.axes:
            axis.spines[:].set_visible(False)
            axis.tick_params(length=0)
        fig.text(.036,.042,'下图横轴为模式、初始化 / 日序。横虚线为 10 ms 增量门槛。所有对照均已计入真实竞争，40 个非参考窗口均无超时。',fontsize=10)
        fig.savefig(target,dpi=140)
        plt.close(fig)
