"""Render an audited complete development study. No parameter selection or training."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from .paired_runs import folder,require,read


def weighted(data, key):
    return sum(r[key]*r['requests'] for r in data)/sum(r['requests'] for r in data)


def collect(proof, development, label):
    p=folder(proof)
    m=read(p/'manifest.json')
    for f,h in m['sha256'].items():
        require(sha256((p/f).read_bytes()).hexdigest()==h, 'changed ledger')
    s=read(p/'summary.json')
    e=[json.loads(x) for x in (p/'episodes.jsonl').read_bytes().splitlines()]
    require(len(e)==6144 and s['through']==1536 and s['block']==128, 'full budget only')
    report=read(folder(development)/'report.json')
    require(report['through']==1536, 'partial validation')
    require(report['status']!='incomplete' and not report['validation']['pending']
            and not report['validation']['unpaired'], 'incomplete inventory')
    table=[]
    with (folder(development)/'paired.csv').open(encoding='utf-8',newline='') as f:
        for row in csv.DictReader(f):
            table.append(dict(first=int(row['first']),update=int(row['checkpoint']),
                **{k:float(row[label+'_'+k]) for k in ('requests','weighted_s','median_s','severe','drain_s')}))
    require(len({(r['first'],r['update']) for r in table})==44==len(table), 'panel count')
    for i in (0,24,36):
        cases=[r for r in table if r['first']==i]
        require(len(cases)==(4 if i==36 else 20) and len({r['requests'] for r in cases})==1,'common grid')
    return s,e,table


def main():
    parser=argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--proof',required=True)
    parser.add_argument('--development',required=True)
    parser.add_argument('--label',choices=['h5','h6','h7','h8'],required=True)
    parser.add_argument('--out',required=True)
    args=parser.parse_args()
    s,e,table=collect(args.proof,args.development,args.label)
    name={'h5':'h5_exposure','h6':'h6_joint','h7':'h7_login','h8':'h8_balance'}[args.label]
    require(s['run']==name,'mismatched training run')
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    from matplotlib.ticker import FuncFormatter
    candidates=['Microsoft YaHei','Noto Sans CJK SC','SimHei']
    font=next(f for f in candidates if any(x.name==f for x in fm.fontManager.ttflist))
    navy,green,red,gray='#162b48','#007d77','#ab431d','#516584'
    plt.rcParams.update({'font.family':font,'axes.unicode_minus':False,'axes.spines.right':False,
        'axes.spines.top':False,'axes.edgecolor':'#b5c1cf','font.size':10,'text.color':navy,
        'axes.labelcolor':gray,'xtick.color':gray,'ytick.color':gray})
    fig,axes=plt.subplots(2,2,figsize=(15,9.7))
    fig.subplots_adjust(left=.070,right=.965,top=.827,bottom=.129,hspace=.495,wspace=.205)
    fig.text(.07,.938,'REBUILD192   /   '+args.label.upper()+'    从零训练与固定系统验证',weight='bold',size=21)
    fig.text(.07,.897,'开发种子 192941     ·     1,536 次 Actor 更新     ·     6,144 个完整回合     ·     73,728 张部署     ·     保留全部失败和自然结清',color=gray,size=12)
    def title(ax,heading):
        ax.set_title(heading,loc='left',pad=12,fontsize=12,color=navy,weight='bold')
        ax.grid(axis='y',lw=.7,alpha=.27)
        ax.set_axisbelow(True)
    for ax in axes.flat[:3]:
        ax.set_xlim(-17,1556)
        ax.set_xticks([0,256,512,768,1000,1280,1536])
        if ax!=axes.flat[2]:
            ax.axvline(1000,color=gray,ls=':',lw=.8)
        ax.set_xlabel('实际 Actor 更新次数',labelpad=4)
    a,b,c,d=axes.flat
    title(a,'训练回报    /    每回合负驻留面积，百万请求秒，负对数刻度')
    t=np.array([r['update'] for r in e])
    v=-np.array([r['total'] for r in e])/1.e6
    require(np.all(t==np.repeat(np.arange(1,1537),4)) and np.all(v<0),'episode ordering or nonpositive cost')
    def moving(x):
        return np.convolve(x.reshape(-1,4).mean(1),np.ones(8)/8.,'valid')
    a.scatter(t,v,s=3.6,alpha=.33,c='#6f9cab',label='全部回合',linewidth=0)
    a.plot(np.arange(8,1537),moving(v),c=red,lw=1.1,label='最近 8 批算术均值')
    a.set_yscale('symlog',linthresh=.001)
    a.set_ylim(min(v)*1.6,max(v)*.12)
    a.yaxis.set_major_formatter(FuncFormatter(lambda y,pos:f'{y:g}'))
    a.legend(loc='lower left',ncol=2,frameon=True,fontsize=9,framealpha=.95)
    title(b,'单日验证    /    24 个固定系统，全请求均值，秒，对数刻度')
    xx=sorted({r['update'] for r in table if r['first']<36})
    xy=[[z for z in table if z['first']<36 and z['update']==u] for u in xx]
    yy=np.array([weighted(z,'weighted_s') for z in xy])
    severe=np.array([any(v['severe']>0 or v['drain_s']>900 for v in z) for z in xy])
    b.plot(xx,yy,lw=1.2,c=green,label='全量均值',marker='o',ms=4)
    b.scatter(np.array(xx)[severe],yy[severe],s=42,c=red,marker='x',lw=1.8,label='有过万或长结清',zorder=6)
    b.set_yscale('log')
    b.set_ylim(yy.min()*.6,yy.max()*2.3)
    b.yaxis.set_major_formatter(FuncFormatter(lambda y,pos:f'{y:g}'))
    b.legend(frameon=False,fontsize=9,loc='upper right')
    title(c,'严重失败的影响    /    每 128 批分别核算，百分比')
    x=np.arange(64,1536,128)
    blocks=s['blocks']
    c.bar(x,[100*r['severe_episode_area_share'] for r in blocks],width=103,
          color='#f3d3bc',label='过万回合的成本份额')
    for k,color,marker,label in [('norm2_share',red,'x','对应样本对的梯度平方份额'),
                                  ('delta2_share',green,'o','对应样本对的位移平方投影份额')]:
        c.plot(x,[100*r['by_pair']['severe'][k] for r in blocks],color=color,marker=marker,
               ms=5,lw=1.55,label=label)
    c.set_ylim(0,109)
    c.legend(loc='center right',fontsize=9,frameon=True,framealpha=.95)
    title(d,'28 天验证    /    同 8 个系统，秒，对数刻度')
    rows=sorted([r for r in table if r['first']==36],key=lambda z:z['update'])
    yy=np.array([r['weighted_s'] for r in rows]);xx=np.arange(4)
    med=np.array([r['median_s'] for r in rows])
    d.set_yscale('log')
    lower=min(*yy,*med)*.6
    d.set_ylim(lower,max(*yy,*med)*3.)
    d.bar(xx,yy-lower,bottom=lower,width=.5,color=[red if r['severe'] else green for r in rows])
    d.scatter(xx,med,s=66,marker='_',lw=2.7,c=navy,zorder=5)
    for i,r in enumerate(rows):
        d.text(i,yy[i]*1.12,format(yy[i],'.3f'),ha='center',va='bottom',weight='bold',size=10)
    d.set_xticks(xx,[str(r['update'])+' 次\n过万 '+str(int(r['severe']))+' / 8' for r in rows])
    d.yaxis.set_major_formatter(FuncFormatter(lambda y,pos:f'{y:g}'))
    d.set_xlabel('柱为全请求均值，短横线为系统中位数')
    fig.text(.07,.036,'训练每批 2 个新系统 × 2 次独立策略采样。每步 2 小时，每回合 12 步。部署后累计成本含跨步在途，时延按请求数加权。图中未判定收敛。',color=gray,fontsize=10)
    dest=folder(args.out)
    dest.mkdir()
    fig.savefig(dest/'evidence.png',dpi=150)
    plt.close(fig)
    with (dest/'inputs.json').open('x',encoding='utf8') as f:
        json.dump(dict(args=vars(args),table=table,source=s['source_revision'],
            files={str(z):sha256(z.read_bytes()).hexdigest() for z in [Path(__file__),
                folder(args.proof)/'manifest.json',folder(args.development)/'report.json',
                folder(args.development)/'paired.csv',dest/'evidence.png']}),f,indent=2)
    print(dest)


if __name__=='__main__':
    main()
