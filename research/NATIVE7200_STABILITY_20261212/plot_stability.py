"""Replot committed timing receipts without simulator or weights."""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def draw(folder):
    with (folder/'periods.csv').open(newline='') as f:
        data=list(csv.DictReader(f))
    fig,axes=plt.subplots(2,2,figsize=(12,7.4))
    fig.subplots_adjust(left=.08,right=.97,top=.82,bottom=.13,hspace=.40,wspace=.18)
    fig.text(.045,.92,'连续运行稳定性   /   两个种子各重复两次',fontsize=18,weight='bold')
    fig.text(.045,.867,'每次从新进程开始，连续推进 12 个完整 7200 秒窗口。竖虚线标出第 8 和第 12 期检查点。',color='#3b5263')
    for label,color,style in [('13a','#005eab','-'),('13b','#2398c8','--'),
                               ('14a','#ac3b00','-'),('14b','#e89716','--')]:
        arm=[r for r in data if r['label']==label]
        assert len(arm)==12
        for ax,key in zip(axes.flat,['elapsed','us','ws','peak_ws']):
            ax.plot([int(r['gs']) for r in arm],[float(r[key]) for r in arm],style,
                    label=label,color=color,marker='o' if label.endswith('a') else 'x',ms=4,lw=1.6)
    for ax,title in zip(axes.flat,['每期总耗时（秒，含学习和保存）','推进耗时 / 派发次数（微秒）',
                                  '每期结束时进程工作集（MiB）','截至该期的历史峰值工作集（MiB）']):
        ax.set_title(title,loc='left',fontsize=11)
        for x in (8,12):
            ax.axvline(x,color='#647785',ls='--',lw=.9,zorder=0)
        ax.grid(axis='y',alpha=.22)
        ax.spines[['top','right']].set_visible(False)
        ax.set_xticks(range(1,13))
        ax.set_xlim(.8,12.2)
        ax.tick_params(length=0,pad=5)
    axes[1,1].set_ylim(bottom=0)
    axes[0,0].legend(loc='upper left',bbox_to_anchor=(1.45,1.61),ncol=4,frameon=False)
    fig.text(.055,.035,'横轴为 GS 序号。首期含初始化，末期后的尾窗另计。右下图为累计峰值，当前内存占用见左下图。',fontsize=10,color='#3b5263')
    fig.savefig(folder/'stability.png',dpi=135)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    args=p.parse_args()
    plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':10})
    draw(args.folder)
