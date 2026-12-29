"""Two H6 crosses, with the original 27 systems held fixed before the last cross."""
from pathlib import Path
from hashlib import sha256
import argparse
import csv
import json

import numpy as np
from .retention_figure import load
from .paired_runs import folder,require,read


def compare():
    early=load('retain_0896')
    late=load('terminal_1536')
    groups=early[0]['systems']
    require(groups==late[0]['systems'] and len(set(groups))==48,"common cohort")
    require([early[0]['updates'],late[0]['updates']]==[[512,896],[896,1536]],"grid")
    common=np.isin(groups,late[0]['cohort'])
    np.testing.assert_array_equal(common,early[6][2])
    np.testing.assert_array_equal(early[2],late[2])
    x=early[2][:,0]
    for column in (3,4,5):
        np.testing.assert_array_equal(early[column][:,-1],late[column][:,0])
    src={}
    arrays=[]
    for group in early,late:
        p=group[-1]
        for file in ['design.json','summary.json',*[str(i)+'.json'for i in groups]]:
            src[f'{p.name}/{file}']=sha256((p/file).read_bytes()).hexdigest()
        records=[read(p/f'{i}.json') for i in groups]
        for row in records:
            require(len({r['hash'] for r in row})==1,'exogenous input')
        arrays.append(np.array([[r['costs']for r in row]for row in records]).sum(2))
    np.testing.assert_array_equal(arrays[0][:,-1],arrays[1][:,0])
    dat=np.stack([arrays[0][:,0],arrays[0][:,-1],arrays[1][:,-1]],1)
    y=dat.sum(2)/x[:,None]
    peaks=np.stack([early[4][:,0],early[4][:,-1],late[4][:,-1]],1)
    def check(key,ix):
        r=late[1][key]
        np.testing.assert_array_equal(r["systems"],np.asarray(groups)[ix])
        np.testing.assert_allclose(r["means"],dat[ix].sum((0,2))/x[ix].sum())
        np.testing.assert_array_equal(r["severe"],(peaks[ix]>10000).sum(0))
        np.testing.assert_array_equal(r["wins"],(y[ix,:2]>y[ix,2:]).sum(0))
    check("all48",np.ones(48,bool))
    check("fixed27",common)
    return groups,common,x,dat,y,peaks,src


def main():
    cli=argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument('--out',required=True)
    args=cli.parse_args()
    dest=folder(args.out)
    groups,ok,n,parts,delay,peak,src=compare()
    dest.mkdir()
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator,FuncFormatter
    ink,blue,red,green,muted="#102e4c","#426691","#ae3b22","#007970","#536b80"
    plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':11,
        'axes.unicode_minus':False,'axes.edgecolor':'#bbcad7','axes.spines.right':False,
        'axes.spines.top':False,'axes.labelcolor':muted,'text.color':ink,'xtick.color':muted,'ytick.color':muted})
    fig=plt.figure(figsize=(14,8),facecolor='white')
    def text(x,y,s,size=11,color=ink,strong=False):
        fig.text(x,y,s,fontsize=size,color=color,weight='bold' if strong else 'normal')
    text(.065,.917,'REBUILD192     /    H6     稳定系统的收益与全量风险',21,strong=True)
    text(.065,.86,'同一组 48 个系统   ·   每个时点 47,283,946 次请求   ·   连续 24 小时后自然结清   ·   单开发种子 192941',12,muted)
    ticks=np.array([512,896,1536])
    ax=fig.add_axes([.092,.215,.41,.505])
    text(.065,.766,'全部 48 个系统的单日时延，秒',13,strong=True)
    ax.set_yscale('log')
    ax.set_xlim(443,1615)
    ax.set_ylim(.15,900)
    severe=peak[:,-1]>1e4
    for i,v in enumerate(delay):
        ax.plot(ticks,v,c=(red if severe[i] else green if ok[i] else blue),
                alpha=(.94 if severe[i] else .36),lw=(1.9 if severe[i] else .84),zorder=2+int(severe[i]))
    means=np.average(delay,axis=0,weights=n)
    ax.plot(ticks,means,'o--',c=ink,lw=1.8,ms=6,zorder=4)
    ax.set_xticks(ticks)
    ax.set_xlabel('实际 Actor 更新次数',labelpad=6)
    ax.yaxis.set_major_locator(FixedLocator([.2,.5,1,2,5,10,20,50,100,200,500]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:g}'))
    ax.grid(axis='y',alpha=.24)
    for i in range(3):
        ax.annotate(f'{means[i]:.3f}',(ticks[i],means[i]),xytext=((-42 if i==2 else 5),(10 if i!=1 else -22)),
                    textcoords='offset points',color=ink,fontweight='bold',
                    bbox=dict(facecolor='white',edgecolor='none',pad=1.,alpha=.86),zorder=5)
    text(.071,.11,'深色虚线为全请求均值，红线为末次过万的两个系统。纵轴为对数轴。',10,muted)
    text(.565,.766,'提前锁定的 27 个低积压系统',13,strong=True)
    text(.565,.703,'所有系统的末次时延均低于第 896 次',11,green,True)
    ms=parts[ok].sum(0)*1.e3/n[ok].sum()
    colors=['#215e87','#0c907d','#93bbcf','#dfaa58']
    bx=fig.add_axes([.612,.405,.316,.24])
    previous=np.zeros(3)
    for k,name in enumerate(['计算','有线','接入','启动']):
        bx.barh(np.arange(3),ms[:,k],left=previous,height=.54,label=name,color=colors[k])
        previous+=ms[:,k]
    for i,x in enumerate(previous):
        bx.text(x+10,i,f'{x:.1f} ms',va='center',color=ink,fontsize=11,fontweight='bold')
    bx.invert_yaxis()
    bx.set_xlim(0,max(previous)*1.24)
    bx.set_yticks(np.arange(3),ticks)
    bx.set_xticks([])
    bx.spines[['bottom','left']].set_visible(False)
    bx.tick_params(axis='y',length=0)
    bx.legend(ncol=4,loc='upper center',bbox_to_anchor=(.45,-.04),frameon=False,handlelength=1.1,columnspacing=1.5)
    change=ms[1]-ms[2]
    text(.565,.274,f'第 896 至 1536 次平均节省 {change.sum():.1f} 毫秒',13,green,True)
    text(.565,.217,f'计算节省 {change[0]:.1f} 毫秒，有线通信节省 {change[1]:.1f} 毫秒。',11,muted)
    text(.565,.16,'按前两次积压均不超过 20 且结清不超过 900 秒锁定。',10,muted)
    text(.565,.11,'该组用于追踪已获得的收益，不能代替全部系统。',10,muted)
    text(.065,.042,'第 1536 次在 48 个系统中赢了 45 个，但两次严重失稳使全请求均值升至 24.847 秒。末次模型未通过可靠性验收。',11,red,True)
    fig.savefig(dest/"evidence.png",dpi=140)
    plt.close(fig)
    with (dest/"requests.csv").open('x',newline='',encoding='utf8') as f:
        w=csv.writer(f)
        w.writerow(['system','update','fixed_27','requests','cpu_s','wire_s','access_s','startup_s','mean_s','peak'])
        for j,i in enumerate(groups):
            for t,u in enumerate(ticks):
                w.writerow([i,u,int(ok[j]),n[j],*(parts[j,t]/n[j]),delay[j,t],peak[j,t]])
    src['script']=sha256(Path(__file__).read_bytes()).hexdigest()
    for file in ('requests.csv','evidence.png'):
        src[file]=sha256((dest/file).read_bytes()).hexdigest()
    (dest/"inputs.json").write_text(json.dumps(src,indent=2),encoding='utf8')
    print(dest)


if __name__=='__main__':
    main()
