"""Registered finite offline placement search, all through continuous physics."""
import argparse,json
from pathlib import Path
from research.ENV_REBUILD_AUDIT.physical import run,save

MODES=('identity','optimized','reduce_8','reduce_12','expand_3')
def main():
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--history',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    # All fields fixed before any outcome in this program. Indices correspond to native stable/fluctuate.
    registry=dict(seed=a.seed,demand=20261220,indices=[200,203],windows=168,static_modes=MODES,
                  offline_boundaries=[1,57,113],max_runs=16,max_windows=2688,
                  static_selection='highest whole-trajectory raw reward; in-sample offline reference',
                  offline_sequence='best static per 56-period block; one exact continuous replay; no adaptive expansion')
    save(a.output/f'registration_{a.seed}.json',registry)
    for index in registry['indices']:
        base=dict(seed=a.seed,demand=20261220,index=index,windows=168,policy='keep')
        results=[]
        for mode in MODES:
            task=dict(base,name=f'{a.seed}_{index}_static_{mode}',edit=mode)
            r=run(task,a.history,a.output/task['name']);results.append(r)
        best=max(results,key=lambda r:r['metrics']['reward_sum'])
        layout=json.loads((a.output/best['task']['name']/'layout.json').read_bytes())['matrix']
        task=dict(base,name=f'{a.seed}_{index}_online',policy='2h',matrix=layout,online=True)
        run(task,a.history,a.output/task['name'])
        task=dict(base,name=f'{a.seed}_{index}_joint',policy='joint')
        run(task,a.history,a.output/task['name'])
        schedule={}
        for first in registry['offline_boundaries']:
            def block_value(r):
                rows=[json.loads(x) for x in (a.output/r['task']['name']/'periods.jsonl').read_text(encoding='utf-8').splitlines()]
                return sum(x['reward_raw'] for x in rows if first<=x['period']<first+56)
            selected=max(results,key=block_value)
            schedule[str(first)]=json.loads((a.output/selected['task']['name']/'layout.json').read_bytes())['matrix']
        task=dict(base,name=f'{a.seed}_{index}_offline_sequence',schedule=schedule)
        result=run(task,a.history,a.output/task['name'])
        save(a.output/f'selection_{a.seed}_{index}.json',dict(best_static=best['task']['name'],schedule=schedule,
             selected_offline=result['task']['name'] if result['metrics']['reward_sum']>best['metrics']['reward_sum'] else best['task']['name'],
             note='Finite searched reference, NOT an upper bound. Online initialization uses offline-selected static: generous diagnostic, not heldout learning.'))
if __name__=='__main__':main()
