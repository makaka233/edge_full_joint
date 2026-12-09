"""Correct online-reference initialization: uses current proxy, never outcome selection."""
import argparse
from pathlib import Path
from research.ENV_REBUILD_AUDIT.physical import run,save
def main():
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--history',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    tasks=[dict(name=f'{a.seed}_{index}_online_current',seed=a.seed,demand=20261220,index=index,windows=168,policy='2h',edit='optimized',online=True,online_commands=True) for index in (200,203)]
    save(a.output/f'current_control_registration_{a.seed}.json',dict(tasks=tasks,reason='Correct initial-state information restriction; original oracle-initialized online runs retained, never used as valid online B',extra_windows=336))
    for task in tasks:run(task,a.history,a.output/task['name'])
if __name__=='__main__':main()
