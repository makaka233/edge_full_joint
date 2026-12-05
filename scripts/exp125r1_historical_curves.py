"""Replot all settled EXP124 source points, clearly labelled historical reuse."""
from pathlib import Path
import json
import numpy as np
from scripts.exp125_guard import sha,write

ROOT=Path('runs/results/EXP125R1/historical_curves')

def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ROOT.mkdir(parents=True,exist_ok=True);index={}
    for arm in ('A','B','C'):
        for seed in (20320111,20320112):
            job=f'train.{arm}.{seed}';source=Path('runs/results/EXP124/raw_steps')/f'{job}.jsonl'
            settled={}
            with source.open(encoding='utf8') as f:
                for line in f:
                    item=json.loads(line)
                    for row in (item['row'],item.get('previous_scored')):
                        if row and 'reward_raw' in row:settled[(row['world'],row['period'])]=row
            assert len(settled)==336,(job,len(settled))
            points=[]
            for key,row in sorted(settled.items()):
                points.append(dict(world=key[0],period=key[1],gs=row['global_gs'],reward_raw=row['reward_raw'],
                    completed=row['completed'],requests=row['requests'],censored=row['censored'],
                    e2e_completed=row['e2e_completed'],e2e_penalized=row['e2e_penalized'],
                    p99_penalized=float(np.quantile(row['penalized_delays'],.99)),
                    holding=row['holding_cost'],switch=row['switch_cost'],copies=int(np.sum(row['active_replicas'])),
                    cpu_pending=sum(v['work_pending'] for v in row['cpu']),
                    wired_pending=sum(v['work_pending'] for v in row['wired'])))
            write(ROOT/f'{job}.points.json',dict(source=str(source),source_sha256=sha(source),
                interpretation='EXP124 original settled physical trace, reused; not new EXP125R1 training',new_physical_GS=0,points=points))
            for world in sorted({p['world'] for p in points}):
                rows=[p for p in points if p['world']==world];x=[p['period'] for p in rows]
                fig,axes=plt.subplots(6,1,figsize=(13,15),sharex=True,constrained_layout=True)
                axes[0].plot(x,[p['reward_raw'] for p in rows],'.-',label='Original raw environment Reward')
                for k in ('e2e_completed','e2e_penalized','p99_penalized'):axes[1].plot(x,[p[k] for p in rows],label=k)
                axes[1].set_ylabel('seconds')
                for k in ('holding','switch'):axes[2].plot(x,[p[k] for p in rows],label=k)
                axes[3].plot(x,[p['copies'] for p in rows],label='Actual replicas')
                axes[4].plot(x,[p['cpu_pending'] for p in rows],label='CPU pending CU')
                axes[4].plot(x,[p['wired_pending'] for p in rows],label='Wired pending Mbit')
                axes[5].plot(x,[p['censored'] for p in rows],label='Deadline censored requests')
                for ax in axes:ax.legend();ax.grid(alpha=.2)
                axes[-1].set_xlabel('Actual physical GS within one independent world')
                fig.suptitle(f'EXP124 historical source / {job} / {world}; no smoothing, no new GS')
                name=f'{job}.world{world.split(".")[-1]}.png';fig.savefig(ROOT/name,dpi=130);plt.close(fig)
            index[job]=dict(source=str(source),sha256=sha(source),points=336,worlds=2)
    write(ROOT/'index.json',dict(new_physical_GS=0,jobs=index));print(json.dumps(dict(historical_points=2016,physical_GS=0)))

if __name__=='__main__':main()
