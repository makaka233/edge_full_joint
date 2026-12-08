"""Cross the actual GS32 installed matrix and learned scheduler with a zero-training physical comparator."""
import argparse
import csv
from contextlib import ExitStack,nullcontext
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from edge_joint import matched_service as native
from edge_joint.joint_report import physical_evaluation
from research.D_LEARNED.evaluate import restored
from research.DST_ARCHITECTURE_AUDIT.score_projection import unpack_matrix
from research.S_LATENCY.dispatch import DispatchWeights,policy_context
from scripts import exp115_parallel,exp115_train
from scripts.prepare_joint_inputs import prepare
from .evaluate import CASES,SEEDS
from .opportunity import write_json,csv_rows


def read(path):
    return json.loads(path.read_bytes())


def original(folder):
    record=read(folder/'summary.json')
    source=folder/'windows.csv'
    assert record['windows_sha256']==hashlib.sha256(source.read_bytes()).hexdigest()
    with source.open() as stream: rows=list(csv.DictReader(stream))
    mats={r['active_matrix'] for r in rows}
    if len(mats)!=1 or any(r['action']!='KEEP' for r in rows[1:]):
        raise ValueError('GS32 factorial requires the actual original fixed layout')
    return record,next(iter(mats)),[(r['external_sha256'],r['trace_sha256'],int(r['requests'])) for r in rows]


def run(root,previous,out):
    prepare()
    torch.set_num_threads(1)
    native.install('multi')
    out.mkdir(parents=True,exist_ok=True)
    spec=native.read('runs/results/EXP112/protocol.json')['candidate']
    all_rows=[]
    for case in ('923','924'):
        case_seed,index,n=CASES[case]
        demand=exp115_train.make_case(case_seed,'test',index,h=n)
        fixed,physical_matrix,flow=original(root/f'cap10.5_20261113_0_{case}')
        for seed in SEEDS:
            learned,learned_matrix,common=original(root/f'native_{seed}_32_{case}')
            assert flow==common and learned['external']==fixed['external'] and learned['trace']==fixed['trace']
            by_arm={'physical_physical':fixed,'learned_learned':learned}
            checkpoint=previous/'snapshots'/str(seed)/'32.pt'
            assert learned['weights']==hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            for method,matrix,physical_dispatch in (('learned_physical',learned_matrix,True),('physical_learned',physical_matrix,False)):
                prefix=out/f'{case}_{seed}_{method}'
                path=prefix.with_suffix('.json')
                if path.exists():
                    by_arm[method]=read(path);continue
                with TemporaryDirectory(dir=out) as tmp,ExitStack() as scope:
                    native.ROOT=Path(tmp)
                    scope.enter_context(patch.object(exp115_parallel,'plan_guard',lambda _:nullcontext()))
                    learner,_=restored(checkpoint)
                    if physical_dispatch:
                        scope.enter_context(patch.object(learner.s,'observe_dispatch',None))
                        scope.enter_context(policy_context(learner,DispatchWeights()))
                    matrix_array=unpack_matrix(matrix,(28,32))
                    result=physical_evaluation(learner,demand,spec,periods=168,policy='keep',
                                               placement_transform=lambda e,c,p:matrix_array)
                    rows=result['rows']
                    seen=[(ext,r['trace_sha256'],r['requests']) for ext,r in zip(result['external_step_hashes'],rows,strict=True)]
                    if (seen!=common or result['trace_hash']!=learned['trace'] or
                            any(r['active_matrix']!=matrix for r in rows) or len(rows)!=168):
                        raise ValueError('Controlled policy failed physical layout/request replay')
                    m=result['metrics']
                    by_arm[method]=dict(case=case,seed=seed,method=method,trace=result['trace_hash'],
                        external=learned['external'],weights=learned['weights'],requests=m['requests'],
                        reward=m['reward'],mean_ms=1000*m['task_penalized'],p99_ms=1000*m['p99'],
                        fee=m['total'],severe=m['severe'],censored=m['censored'],dropped=m['dropped'],terminal=m['terminal'])
                    if abs(m['total']-(learned if physical_dispatch else fixed)['fee'])>1e-8:
                        raise ValueError('Changing only scheduling changed placement costs')
                    csv_rows(prefix.with_suffix('.csv'),[dict(period=r['period'],requests=r['requests'],raw_reward=r['reward_raw'],
                             penalized_ms=1000*r['e2e_penalized'],fee=r['holding_cost']+r['switch_cost'],
                             matrix=r['active_matrix'],external=ext,trace=r['trace_sha256']) for r,ext in zip(rows,result['external_step_hashes'],strict=True)])
                    write_json(path,by_arm[method])
                print(case,seed,method,'complete',flush=True)
            for key in ('reward','mean_ms','p99_ms','fee','severe','censored','dropped','terminal'):
                a,b,c,d=(by_arm[name][key] for name in ('physical_physical','learned_physical','physical_learned','learned_learned'))
                dd=((b-a)+(d-c))/2
                ss=((c-a)+(d-b))/2
                if abs(d-a-dd-ss)>1e-8: raise ValueError('Attribution does not add up')
                all_rows.append(dict(case=case,seed=seed,metric=key,physical=a,learned_D_only=b,learned_S_only=c,
                                learned_both=d,learned_minus_physics=d-a,D_contribution=dd,S_contribution=ss,
                                interaction=d-b-c+a))
    csv_rows(out/'factorial.csv',all_rows)
    write_json(out/'verification.json',dict(workloads=['923','924'],seeds=list(SEEDS),arms_per_cell=4,
                   actual_new_episodes=8,periods_per_episode=168,all_policy_pairs_share_requests=True,
                   timing='originally KEEP throughout after first installation in both diagonal trajectories'))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--frozen',type=Path,required=True)
    p.add_argument('--native',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    run(a.frozen.resolve(),a.native.resolve(),a.output.resolve())
