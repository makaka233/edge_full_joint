"""Read-only verification and figure for the four-way RETAIN contrast."""
from pathlib import Path
from hashlib import sha256
import argparse
import csv
import json

import numpy as np

from .paired_runs import folder


def load(source):
    root=folder(source)
    read=lambda name:json.loads((root/name).read_bytes())
    design=read('design.json')
    summary=read('summary.json')
    u,v=design['updates']
    assert design['levels']==[[0,0],[0,1],[1,0],[1,1]]
    rows=[]
    for index in design['systems']:
        group=read(f'{index}.json')
        assert len({(a['requests'],a['hash']) for a in group})==1
        assert [(x['actor'],x['sensors']) for x in group]==[(u,u),(u,v),(v,u),(v,v)]
        rows.append(group)
    col=lambda k:np.array([[r[k] for r in case] for case in rows])
    n=col('requests')
    y=col('total')/n
    np.testing.assert_allclose(y,col('delay'))
    np.testing.assert_allclose(col('costs').sum((2,3)),col('total'),rtol=2.e-8)
    np.testing.assert_allclose(summary['means_s'],np.average(y,axis=0,weights=n[:,0]))
    peak=col('backlog')
    d=col('elapsed_physical')-24*3600
    mask=((peak<=10000)&(d<=900))[:,[0,3]].all(1)
    strict=mask&(peak[:,[0,3]]<=20).all(1)
    point=summary['comparison']['all']
    flags=[np.ones(len(y),bool),mask,strict]
    for key,ok in zip(('all','both','strict'),flags):
        segment=point[key]['total']
        assert int(ok.sum())==segment['systems'] and n[ok,0].sum()==segment['requests']
        np.testing.assert_allclose(np.average(y[ok],axis=0,weights=n[ok,0])[[0,3]],segment['means'])
        assert ((y[:,0]>y[:,3])&ok).sum()==segment['wins']
    return design,summary,n,y,peak,d,flags,root


def render(out,source):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import fontManager
    from matplotlib.ticker import FixedLocator,FuncFormatter
    mpl.rcParams['font.sans-serif']=['Microsoft YaHei','Noto Sans CJK SC','SimHei','DejaVu Sans']
    mpl.rcParams['axes.unicode_minus']=False
    if not any(f.name in mpl.rcParams['font.sans-serif'][:3] for f in fontManager.ttflist):
        raise RuntimeError('need a Chinese sans-serif font')
    data,summary,n,y,peak,drain,flags,root=load(source)
    u,v=data['updates']
    out.mkdir()
    with (out/'systems.csv').open('x',encoding='utf8',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['index','requests','policy','physics','mean_s','peak','settle_s','both_stable','both_le20'])
        for j,index in enumerate(data['systems']):
            for i,(a,b) in enumerate(data['levels']):
                writer.writerow([index,n[j,i],data['updates'][a],data['updates'][b],y[j,i],peak[j,i],
                                 drain[j,i],int(flags[1][j]),int(flags[2][j])])

    ink='#132D44'
    muted='#4A6278'
    green='#00776C'
    orange='#B55023'
    blue='#416BAB'
    colors=[orange,blue,green]
    fig=plt.figure(figsize=(13.9,8.4),facecolor='white')
    def note(x,y,s,size=11,color=ink,bold=False,**kw):
        fig.text(x,y,s,fontsize=size,color=color,weight='bold' if bold else 'normal',**kw)
    note(.058,.938,f'REBUILD192    /    H6     •     第 {u} 次与第 {v} 次更新的独立对照',18,bold=True)
    note(.058,.89,f"{len(y)} 个新系统，每组 {n[:,0].sum():,} 次请求。每个系统独立运行一天，12 次部署后自然结清。",12,muted)
    ax=fig.add_axes((.085,.226,.45,.543))
    note(.06,.81,'同一外源下的全请求平均时延',13,bold=True)
    xx=y[:,0];yy=y[:,3]
    lim=(min(xx.min(),yy.min())*.82,max(xx.max(),yy.max())*1.18)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.plot(lim,lim,ls='--',lw=1.2,color='#8FA2B4')
    for ok,c,l in zip((~flags[1],flags[1]&~flags[2],flags[2]),colors,
                  ('至少一端失稳或长结清','双方稳定，至少一端积压超过 20','双方最大积压均不超过 20')):
        ax.scatter(xx[ok],yy[ok],color=c,edgecolor='white',lw=.8,s=49,alpha=.89,label=f'{l}  ({ok.sum()})')
    ticks=[t for t in (.2,.3,.5,1,2,5,10,20,50,100,200,500,1000) if lim[0]<t<lim[1]]
    for axis in (ax.xaxis,ax.yaxis):
        axis.set_major_locator(FixedLocator(ticks))
        axis.set_major_formatter(FuncFormatter(lambda a,i:f'{a:g}'))
    ax.set_axisbelow(True)
    ax.minorticks_off()
    ax.grid(color='#E2E9EF')
    ax.tick_params(colors=muted)
    ax.spines[:].set_color('#D4E1E8')
    ax.set_xlabel(f'第 {u} 次，秒（对数轴）',color=muted,labelpad=7)
    ax.set_ylabel(f'第 {v} 次，秒（对数轴）',color=muted,labelpad=6)
    ax.legend(loc='upper left',frameon=False,fontsize=10,labelcolor=ink)
    note(.586,.81,'各系统配对后，按请求数加权',13,bold=True)
    for k,(key,label,c) in enumerate(zip(('all','both','strict'),('全部系统','双方均稳定','双方最大积压均不超过 20'),(ink,blue,green))):
        t=summary['comparison']['all'][key]['total']
        yn=.745-.152*k
        note(.586,yn,f"{label}    {t['wins']}/{t['systems']} 改善",11,c,True)
        a,b=1000*np.array(t['means'])
        note(.586,yn-.049,f'{a:,.1f}  →  {b:,.1f} ms',16,c,True)
        lo,hi=t['ci']
        note(.586,yn-.088,f"降幅 {t['gain']:.1%}    配对 95% 区间  {lo:.1%} 至 {hi:.1%}",10,muted)
    note(.586,.267,'仅替换 Actor，保持同一组物理估计',11,bold=True)
    t=summary['comparison']
    note(.586,.222,'    /    '.join(f"{i} 次估计   {t[k]['all']['total']['wins']}/{len(y)} 改善"
         for i,k in [(u,'actor_old'),(v,'actor_new')]),11,muted)
    note(.058,.092,'虚线下方代表后期更快。稳定条件为帧末积压不超过 10,000 且结清用时不超过 900 秒。两个子集均按事后表现划分。',10,muted)
    note(.058,.05,'数据来自同一训练种子的开发诊断。两个时点的差异无法证明持续收敛、最终可靠性或特定高维机制的贡献。',10,muted)
    fig.savefig(out/'paired.png',dpi=165)
    plt.close(fig)
    files=[root/'summary.json',root/'design.json',root/'run.json',*[root/f'{i}.json' for i in data['systems']],
           Path(__file__),out/'paired.png',out/'systems.csv']
    (out/'sources.json').write_text(json.dumps({p.name:sha256(p.read_bytes()).hexdigest() for p in files},indent=2),encoding='utf8')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',required=True)
    parser.add_argument('--out',required=True)
    args=parser.parse_args()
    render(folder(args.out),args.run)
