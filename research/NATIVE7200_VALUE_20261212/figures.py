"""Raw matched curves and cumulative net Reward relative to the best static run."""
import argparse
import csv
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np


def plot(root):
    with (root/'summary.csv').open() as stream:
        rows=list(csv.DictReader(stream))
    names={'initial':'初始布局','final':'训练末布局','g8':'位置优化 224','g12':'位置优化 336',
           'g16':'位置优化 448','cpu12':'算力排序 336','current':'当前需求规则',
           'learned':'冻结 D/T','offline':'离线动态回放'}
    if 'Microsoft YaHei' in {f.name for f in font_manager.fontManager.ttflist}:
        plt.rcParams['font.family']='Microsoft YaHei'
    plt.rcParams['axes.unicode_minus']=False
    colors=['#263645','#498059','#b85220','#0e76bd']
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,
                         'grid.alpha':.24,'axes.axisbelow':True,'font.size':10})
    for seed in (13,14):
        batch=[x for x in rows if x['seed']==str(seed)]
        top=batch[0]['best_static']
        labels=[top,'current','learned','offline']
        path=root/str(seed)
        def records(k):
            return [json.loads(s) for s in (path/(k+'.jsonl')).read_text().splitlines()]
        inputs=records('input')
        data={k:records(k) for k in names}
        t=np.arange(1,169)
        def y(k,col):
            return np.array([row[col] for row in data[k]])
        fig,axes=plt.subplots(4,1,figsize=(13,10),sharex=True,layout='constrained',
                               gridspec_kw={'height_ratios':[.65,1,1,1]})
        fig.suptitle(f'固定 S  ·  模型 {seed}  /  需求 {seed+908}     |     168 个连续物理周期',fontsize=15)
        axes[0].plot(t,[r['arrivals']/7200 for r in inputs],color='#485c73')
        axes[0].set_ylabel('请求 / 秒')
        for j,(k,c) in enumerate(zip(labels,colors)):
            name=('最强静态 · ' if not j else '')+names[k]
            style=dict(lw=[2,1.25,1.2,1.25][j],color=c,ls='--' if k=='offline' else '-',label=name)
            axes[1].plot(t,y(k,'reward_raw'),**style)
            axes[2].plot(t,y(k,'e2e_penalized_ms'),**style)
            axes[3].plot(t,y(k,'replicas'),**style)
        axes[1].legend(ncol=4,loc='lower left',bbox_to_anchor=(0,1),frameon=False)
        for ax,text in zip(axes[1:],['原始 Reward','惩罚 E2E (ms)','实际副本数']):
            ax.set_ylabel(text)
        axes[-1].set(xlim=(1,168),xticks=[1]+list(range(12,169,12)),xlabel='物理周期（1 GS = 7200 秒）')
        fig.savefig(root/f'raw_{seed}.png',dpi=145)
        plt.close(fig)
        fig,axes=plt.subplots(2,1,figsize=(12,7),layout='constrained')
        fig.suptitle(f'相对最强静态的累计净 Reward   ·   模型 {seed}   /   需求 {seed+908}',fontsize=14)
        for k,c in zip(labels,colors):
            delta=y(k,'reward_raw')-y(top,'reward_raw')
            axes[0].plot(t,np.cumsum(delta),label=names[k],lw=1.8,color=c)
        axes[0].legend(ncol=4,frameon=False)
        axes[0].set(xlim=(1,168),ylabel='累计差值',xlabel='物理周期')
        off=data['offline']
        axes[1].plot(t,np.cumsum(y('offline','reward_raw')-y(top,'reward_raw')),color=colors[-1])
        axes[1].axhline(0,color='#333333',lw=.8)
        for j,x in enumerate(off):
            if x['added']+x['removed']:
                axes[1].axvline(j+1,color='#556879',alpha=.23,lw=.8)
        axes[1].set(xlim=(1,168),ylabel='离线动态累计差值',xlabel='物理周期（竖线为实际换布局）')
        fig.savefig(root/f'gain_{seed}.png',dpi=145)
        plt.close(fig)
        fig,axes=plt.subplots(3,1,figsize=(13,9),layout='constrained',sharex=True)
        for k in names:
            if k in labels[1:]:
                continue
            for idx,field in enumerate(('reward_raw','e2e_penalized_ms','timed_out')):
                axes[idx].plot(t,y(k,field),label=names[k],lw=1.1)
        axes[0].legend(ncol=3,loc='lower left',bbox_to_anchor=(0,1),frameon=False)
        for ax,label in zip(axes,['原始 Reward','惩罚 E2E (ms)','超时请求数']):
            ax.set_ylabel(label)
        axes[-1].set(xlim=(1,168),xlabel='物理周期')
        fig.suptitle(f'六组静态布局  ·  模型 {seed}  /  需求 {seed+908}',fontsize=14)
        fig.savefig(root/f'static_{seed}.png',dpi=145)
        plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('runs/results')/Path(__file__).parent.name)
    plot(parser.parse_args().root)
