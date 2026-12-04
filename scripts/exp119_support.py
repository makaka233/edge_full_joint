"""Measure how long EXP115 D layouts were exposed during training and evaluation."""
from pathlib import Path

import numpy as np

from edge_joint import runtime as core


ROOT=Path('runs/results')


def training_support(seed):
    root=ROOT/'EXP115/multi'/f'seed{seed}'/'compact'
    days=[core.read(path) for path in sorted(root.glob('DS.*.json'))]
    actions=[row for day in days for row in day['rows']]
    samples=[];counts=[]
    for day in days:
        sample=day['rows'][1]['active_matrix'];mean=day['changes']['d_anchor_before']
        x,y=(int(z,16) for z in (sample,mean))
        samples.append((x^y).bit_count());counts.append(x.bit_count()-y.bit_count())
    evaluations=[]
    for path in sorted(root.glob('test.*.last.json')):
        rows=core.read(path)['rows'];intervals=[];opened=1
        for row in rows[1:]:
            if row['active_matrix']!=row['old_matrix']:
                intervals.append(2*(row['period']-opened));opened=row['period']
        evaluations.append(dict(case=path.stem,complete_intervals_hours=intervals,
            median_complete_hours=float(np.median(intervals)) if intervals else None,
            max_complete_hours=max(intervals,default=None),last_right_censored_hours=2*(rows[-1]['period']+1-opened)))
    return dict(seed=seed,days=len(days),training_gs=len(actions),sample_count=sum(r['d_latent'] is not None for r in actions),
        keep=sum(r['action']=='KEEP' for r in actions),redeploy_noop=sum(r['action']=='REDEPLOY' and r['old_matrix']==r['active_matrix'] for r in actions),
        same_state_sample_vs_mean_median_bits=float(np.median(samples)),same_state_sample_vs_mean_p90_bits=float(np.quantile(samples,.90)),
        sample_minus_mean_replica_count_median=float(np.median(counts)),evaluations=evaluations)


if __name__=='__main__':
    core.write(ROOT/'EXP119/training_support.json',[training_support(seed) for seed in (20261113,20261117)])
