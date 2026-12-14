"""D14 descriptive paired results; unfinished full outcomes remain null."""
import argparse
import json
from pathlib import Path

import numpy as np


ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'runs/results/D14'


def read(folder,name):
    return json.loads((OUT/folder/name).read_bytes())


def paired_prefix(a,b):
    n=min(len(a),len(b))
    if not n:return None
    assert [r['period'] for r in a[:n]]==[r['period'] for r in b[:n]]
    # Equal physical boundaries and equal exogenous stream, including unfinished ages.
    result=dict(completed_boundaries=n,time_s=a[n-1]['time_s'],
        baseline_pending=a[n-1]['pending'],relational_pending=b[n-1]['pending'],
        baseline_accrued_discounted_cost=-sum(.99**r['period']*r['reward_increment'] for r in a[:n]),
        relational_accrued_discounted_cost=-sum(.99**r['period']*r['reward_increment'] for r in b[:n]),
        interpretation='Observed elapsed-delay and charged-cost diagnostic; not full return or final mean latency.')
    assert a[n-1]['time_s']==b[n-1]['time_s']
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--live',action='store_true');args=parser.parse_args()
    if args.live:
        progress=[]
        for arm in ('baseline','relational'):
            p=OUT/f'resume-{arm}'/'progress.json'
            progress.append(json.loads(p.read_bytes())['rows'] if p.exists() else [])
        print(json.dumps(paired_prefix(*progress)));raise SystemExit
    training={arm:read(f'resume-{arm}','summary.json') for arm in ('baseline','relational')}
    evaluation={arm:read(f'eval-{arm}','summary.json') for arm in ('initial','baseline','relational')}
    comparisons={}
    for arm in ('baseline','relational'):
        before,after=evaluation['initial'],evaluation[arm]
        complete=before['status']==after['status']=='settled'
        comparisons[arm]=dict(complete=complete,
            reward_change=after['original_return']-before['original_return'] if complete else None,
            mean_ms_change=after['mean_ms']-before['mean_ms'] if complete else None)
    result=dict(experiment='D14',seed=20261217,training=training,evaluation=evaluation,
        before_after=comparisons,
        training_prefix=paired_prefix(training['baseline']['rows'],training['relational']['rows']),
        evaluation_prefix=paired_prefix(evaluation['baseline']['rows'],evaluation['relational']['rows']),
        limitations=['One seed only; no generalization or significance claim.',
                     'Pauses do not complete target cohorts; full outcome remains null.',
                     'Accrued cost at common boundaries is diagnostic, not the full objective.'])
    matrices={arm:np.load(OUT/f'eval-{arm}'/'action-0.npz')['matrix']
              for arm in ('initial','baseline','relational')}
    result['evaluation_first_action']=dict(
        copies={arm:int(x.sum()) for arm,x in matrices.items()},
        initial_to_baseline_changed_cells=int(np.count_nonzero(matrices['initial']!=matrices['baseline'])),
        baseline_to_relational_changed_cells=int(np.count_nonzero(matrices['baseline']!=matrices['relational'])))
    result['audited_endpoints']={
        stage:[dict(folder=row['folder'],**row['accounting']) for row in read(folder,'audit.json')['results']]
        for stage,folder in [('training','audit-training'),('evaluation','audit-evaluation')]}
    (OUT/'results.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:result[k] for k in ('training_prefix','evaluation_prefix','before_after')}))
