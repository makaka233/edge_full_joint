"""Summarize onset, switch attribution and frozen raw operating performance."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, fontManager
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
from .onset import POINTS, PROTOCOL


def read(path):
    return json.loads(path.read_text())


def evidence(root, output):
    table=[]
    for arm in ('cold','off'):
        for result in (root/'onset'/arm/'frozen').glob('*/summary.json'):
            r=read(result)
            table.append(dict(r,arm=arm if r['arm']=='native' else 'rule'))
    df=pd.DataFrame(table).sort_values(['case','arm','seed','gs'])
    assert len(df)==42 and not df.duplicated(['case','arm','seed','gs']).any()
    assert (df.groupby('case')[['external','trace','requests']].nunique()==1).all().all()
    df.to_csv(output/'early_fixed.csv',index=False)
    crossings=[]
    for (case,arm,seed),r in df[df.arm!='rule'].groupby(['case','arm','seed']):
        ref=df[(df.case==case)&(df.arm=='rule')].iloc[0]
        r=r.sort_values('gs')
        assert tuple(r.gs)==POINTS
        d=dict(case=case,arm=arm,seed=seed,reference_ms=ref.mean_ms)
        for pct in (2,5):
            limit=ref.mean_ms*(1.+pct/100)
            d['first_stays_within_'+str(pct)+'pct']=next((int(pt) for pt in POINTS if
                (r.loc[r.gs>=pt,'mean_ms']<=limit).all()),None)
        d.update(reward_change_0_32=r.iloc[-1].reward-r.iloc[0].reward,
                 mean_ms_reduction_0_32=r.iloc[0].mean_ms-r.iloc[-1].mean_ms,
                 mean_ms_at_0=r.iloc[0].mean_ms,mean_ms_at_32=r.iloc[-1].mean_ms)
        crossings.append(d)
    pd.DataFrame(crossings).to_csv(output/'common_thresholds.csv',index=False)
    paths=[]
    for path in sorted((root/'early').glob('*.json')):
        v=read(path)
        for metric in ('mean_ms','reward'):
            a,b,c=[v[k][metric] for k in ('s0_original_temperature','s32_original_temperature','s32_greedy')]
            paths.append(dict(case=v['case'],seed=v['seed'],metric=metric,initial=a,
                learned_fixed_temperature=b,learned_greedy=c,weight_change=b-a,
                temperature_change=c-b,temperature_share=(c-b)/(c-a)))
    pd.DataFrame(paths).to_csv(output/'temperature_path.csv',index=False)
    exposure=[]
    for arm in ('cold','off'):
        for seed in PROTOCOL['seeds']:
            receipt=read(root/'onset'/arm/'training'/str(seed)/'verified.json')
            assert receipt['endpoints_checked']==[0,32]
            exposure.extend(dict(**v,arm=arm,seed=seed) for v in receipt['exposure'])
    pd.DataFrame(exposure).to_csv(output/'scheduler_exposure.csv',index=False)
    return df


def plot(df,output):
    fontpath='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
    if Path(fontpath).exists():
        fontManager.addfont(fontpath)
        plt.rcParams['font.family']=FontProperties(fname=fontpath).get_name()
    plt.rcParams.update({'axes.unicode_minus':False,'font.size':10,'axes.spines.right':False,
                         'axes.spines.top':False,'figure.facecolor':'white'})
    fig,axes=plt.subplots(2,2,figsize=(10.4,6.3))
    color={'cold':'#176381','off':'#be572d'}
    for col,case in enumerate(('923','924')):
        ref=df[(df.case==case)&(df.arm=='rule')].iloc[0]
        for row,metric in enumerate(('reward','mean_ms')):
            ax=axes[row,col]
            for arm,name in (('cold','开'),('off','关')):
                for seed,marker,style in ((20261113,'o','-'),(20261117,'s','--')):
                    data=df[(df.arm==arm)&(df.case==case)&(df.seed==seed)].sort_values('gs')
                    if row: data=data[data.gs>=8]
                    ax.plot(data.gs,data[metric],style,marker=marker,color=color[arm],lw=1.9,ms=4.2,
                            label=f'冷启动{name} · 种子{str(seed)[-2:]}')
            ax.axhline(ref[metric],color='#444',ls=':',lw=1.3,label='零训练物理规则')
            ax.grid(axis='y',alpha=.24)
            ax.set_xticks(POINTS if row==0 else POINTS[1:])
            if row==0:
                ax.set_yscale('symlog',linthresh=3,linscale=1.2)
                low,high=ax.get_ylim()
                ticks=[z for z in (-1000,-500,-300,-100,-30,-10,-5,-3,-2,-1) if low<=z<=high]
                ax.set_yticks(ticks)
                ax.yaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:g}'))
                ax.set_title(f'固定需求 {case}',loc='left',weight='bold',fontsize=13)
            else:
                ax.axhline(ref.mean_ms*1.05,color='#777',ls='-.',lw=.9,label='物理规则时延 +5%')
                ax.set_xlabel('训练窗口（GS）')
            if not col:
                ax.set_ylabel('平均原始 Reward（对称对数刻度）' if not row else '惩罚端到端时延（ms）')
    handles,labels=axes[1,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.015),ncol=3,frameon=False)
    fig.suptitle('相同请求上的前 32 GS',x=.085,y=.99,ha='left',fontsize=17,weight='bold')
    fig.text(.085,.93,'每点冻结执行相同的 16 个物理窗。下排单独显示第 8 至 32 GS，保留各个训练种子的原始评价。',size=10,color='#444')
    fig.tight_layout(rect=(.012,.13,.995,.905),w_pad=2.,h_pad=1.8)
    fig.savefig(output/'cold-onset.png',dpi=160)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    a.output.mkdir(exist_ok=True,parents=True)
    plot(evidence(a.root,a.output),a.output)
