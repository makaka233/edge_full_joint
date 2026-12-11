#!/usr/bin/env python3
"""Plot only unfiltered arrival-owned original GS values; diagnostic label mandatory."""
from pathlib import Path
import csv,argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def load(path):
    with open(path,newline='') as f:return list(csv.DictReader(f))

def main():
    p=argparse.ArgumentParser();p.add_argument('result_dir');p.add_argument('--label',required=True)
    p.add_argument('--output',required=True);p.add_argument('--seeds',nargs='+',type=int,default=[13,14]);args=p.parse_args()
    root=Path(args.result_dir);dst=Path(args.output);dst.mkdir(exist_ok=True,parents=True)
    series={}
    for seed in args.seeds:
        r=load(root/f'seed{seed}_raw.csv')
        series[seed]=r
    for key,title,unit in (
        ('reward_raw','Raw Reward','Reward (unmodified)'),
        ('e2e_penalized_ms','Penalized E2E','E2E (ms)'),
        ('timed_out','Real request deadlines','Timed-out requests')):
        fig,ax=plt.subplots(figsize=(12,4.4))
        for seed,rows in series.items():
            x=[int(r['gs']) for r in rows]
            y=[float(r[key]) for r in rows]
            ax.plot(x,y,linewidth=.8,alpha=.86,label=f'Seed{seed}')
        ax.set(title=f'{args.label}: {title} (no smoothing or omissions)',
               xlabel='Continuous physical GS index (0-based)',ylabel=unit)
        ax.grid(alpha=.2);ax.legend()
        fig.tight_layout()
        fig.savefig(dst/f'{key}_raw.png',dpi=155)
        plt.close(fig)


if __name__=='__main__':
    main()
