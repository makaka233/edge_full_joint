"""Checkpoint swaps with common static layouts; no training."""
import argparse,json
from pathlib import Path
from research.ENV_REBUILD_AUDIT.physical import run,save

def main():
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--history',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--r1',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    tasks=[]
    for index in (200,203):
        selection=json.loads((a.r1/f'selection_{a.seed}_{index}.json').read_bytes())
        layout=json.loads((a.r1/selection['best_static']/'layout.json').read_bytes())['matrix']
        base=dict(seed=a.seed,demand=20261220,index=index,windows=16,policy='keep',sgs=704,dgs=704)
        for gs in (0,32,176,704):
            tasks.append(dict(base,name=f'{a.seed}_{index}_S{gs}',sgs=gs,matrix=layout))
        tasks.append(dict(base,name=f'{a.seed}_{index}_S0_no_prior',sgs=0,matrix=layout,scheduler='no_prior'))
        tasks.append(dict(base,name=f'{a.seed}_{index}_mectf',matrix=layout,scheduler='mectf'))
        for gs in (32,704):
            tasks.append(dict(base,name=f'{a.seed}_{index}_S{gs}_matched_temperature',sgs=gs,matrix=layout,temperature=.5))
        for gs in (0,32,176,704):
            tasks.append(dict(base,name=f'{a.seed}_{index}_D{gs}_mean',dgs=gs))
            tasks.append(dict(base,name=f'{a.seed}_{index}_D{gs}_sample',dgs=gs,sample_key=2026122101))
    save(a.output/f'registration_{a.seed}.json',dict(tasks=tasks,max_windows=len(tasks)*16,limits='Only 16-period ablations, not convergence or full 168-period generalization'))
    for t in tasks:run(t,a.history,a.output/t['name'])
if __name__=='__main__':main()
