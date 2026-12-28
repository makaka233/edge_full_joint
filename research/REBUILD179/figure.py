"""Draw the two frozen comparisons from the verified evidence, never from live logs."""
import os
from pathlib import Path
from research.REBUILD179.analyze import ROOT, read

os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'mpl_cache'))
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator


def draw():
    font=Path('C:/Windows/Fonts/msyh.ttc')
    if font.exists():
        fm.fontManager.addfont(font)
    mpl.rcParams.update({'font.sans-serif':['Microsoft YaHei','Noto Sans CJK SC','DejaVu Sans'],
                         'axes.unicode_minus':False,'font.size':11,'text.color':'#182438',
                         'xtick.color':'#445469','ytick.color':'#27394e','axes.edgecolor':'#dce2e9'})
    main=read(ROOT/'audit_main.json')['results']
    dev=read(ROOT/'audit_sameT_extended.json')['results']
    colors={'P':'#b74326','S':'#8054ab','G':'#36639f','L':'#007c79','1':'#1c293d'}
    order='P1 P2 P3 S1 S2 S3 G1 G2 L1 L2 178003'.split()
    fig=plt.figure(figsize=(14.4,9),facecolor='white')
    fig.text(.055,.933,'REBUILD179   /   相同外部请求流下的部署表现',fontsize=21,weight='bold')
    fig.text(.055,.892,'主评估每个来源均为 3 条连续流，共 504 个部署周期、442,170,355 个请求，全部自然结清。',fontsize=12)
    title=lambda x,y,t:fig.text(x,y,t,fontsize=14,weight='bold')
    title(.055,.83,'全请求平均时延（秒，对数刻度）')
    title(.57,.83,'周期末积压超过 10,000 的次数')
    ax=fig.add_axes([.12,.461,.39,.34])
    bx=fig.add_axes([.625,.461,.298,.34])
    def lean(a,direction):
        a.spines[:].set_visible(False)
        a.grid(axis=direction,color='#e0e6ee',linewidth=.8)
        a.set_axisbelow(True)
        a.tick_params(length=0,pad=7)
    for a in (ax,bx):
        lean(a,'x')
        a.set_ylim(len(order)-.4,-.7)
        a.set_yticks(range(len(order)),order)
    ax.set_xscale('log')
    ax.set_xlim(.115,3200)
    ax.set_xticks([.25,1,10,100,1000],['0.25','1','10','100','1,000'])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.axvline(.25,color='#65816e',lw=1.3,ls='--')
    bx.set_xlim(0,315)
    bx.set_xticks([0,50,100,150,200,250,300])
    for i,k in enumerate(order):
        t=main[k]['total']
        m=t['mean_s']
        n=t['pending_10k']
        ax.plot([.12,m],[i,i],color=colors[k[0]],lw=2,alpha=.35)
        ax.scatter(m,i,color=colors[k[0]],s=45,zorder=3)
        ax.text(m*1.23,i,f'{m:.3f}' if m<1 else f'{m:.2f}',va='center',fontsize=10)
        bx.barh(i,n,color=colors[k[0]],height=.56)
        bx.text(n+4,i,f'{n}',va='center',fontsize=10)
    title(.055,.369,'共同开发场景上的检查点变化')
    fig.text(.323,.37,'温度固定为 0.2，每点 3 条九周期流，纵轴为秒（对数刻度）',fontsize=11)
    for j,key in enumerate('GSPL'):
        fig.text(.82+.036*j,.369,'● '+key,color=colors[key],fontsize=11)
    for i in range(1,4):
        q=fig.add_axes([.097+(i-1)*.307,.124,.24,.174])
        lean(q,'y')
        q.set_title(f'种子 17900{i}',fontsize=11,pad=9)
        q.set_yscale('log')
        q.set_ylim(.15,3500)
        q.yaxis.set_major_locator(FixedLocator([.25,1,10,100,1000]))
        q.yaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:g}'))
        q.yaxis.set_minor_locator(NullLocator())
        q.axhline(.25,color='#65816e',ls='--',lw=.9)
        q.set_xticks([0,32,64,96])
        for key in ('GSPL' if i<3 else 'SP'):
            x=[0,32,64,96]
            y=[dev[f'{key}{i}_{t}']['total']['mean_s'] for t in x]
            q.plot(x,y,'o-',markersize=4,lw=1.9,color=colors[key])
    fig.text(.055,.035,'虚线为 250 毫秒参考值。上方只取第 96 次更新后的策略。下方横轴为更新次数，第三种子仅有 S 和 P。',fontsize=10,color='#445469')
    fig.savefig(ROOT/'comparison.png',dpi=145)
    plt.close(fig)


if __name__=='__main__':
    draw()
