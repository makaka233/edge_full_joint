"""Show how two frozen policies fluctuate on the same registered arrivals."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np

from .summarize import label


def series(directory):
    with (directory/'windows.csv').open() as src:
        rows=list(csv.DictReader(src))
    return tuple(r['external_sha256'] for r in rows), np.array([float(r['reward_raw']) for r in rows])


def plot(root, output):
    fig, ax=plt.subplots(2,2,figsize=(11,5.6),sharex='col',layout='constrained')
    for i,c in enumerate(('923','924')):
        trace, rule=series(root/f'cap10.5_20261113_0_{c}')
        other,learned=series(root/f'native_20261113_32_{c}')
        if other!=trace or len(rule)!=168:
            raise ValueError('Unequal physical requests for fixed-wave comparison')
        x=np.arange(1,len(rule)+1)
        ax[0,i].plot(x,rule,color='#11766e',lw=1.25,label=label('Fixed physical rule','固定物理规则'))
        ax[0,i].plot(x,learned,color='#c15c29',lw=.85,label=label('Frozen 32 GS','冻结的 32 GS 策略'))
        ax[0,i].set_title(label(f'Workload {c}',f'独立需求 {c}'))
        ax[0,i].set_ylabel(label('Raw reward','原始 Reward'))
        ax[0,i].legend(fontsize=8,ncols=2,loc='lower left',frameon=False)
        ax[1,i].plot(x,learned-rule,color='#415978',lw=1)
        ax[1,i].axhline(0,color='0.5',ls='--',lw=.8)
        ax[1,i].set_ylabel(label('Policy minus rule','策略减规则的 Reward'))
        ax[1,i].set_xlabel(label('Physical window (no updates)','物理时间窗（冻结，无参数更新）'))
        for panel in ax[:,i]:
            panel.grid(axis='y',alpha=.2);panel.spines[['top','right']].set_visible(False)
    fig.suptitle(label('Frozen policies on identical arrivals · model seed 20261113',
                       '同一批请求上的两条冻结策略曲线   |   模型种子 20261113'),fontsize=12)
    output.parent.mkdir(exist_ok=True,parents=True)
    fig.savefig(output,dpi=170,bbox_inches='tight')
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frozen',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    plot(args.frozen,args.output)
