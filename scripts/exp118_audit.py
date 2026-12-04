"""Estimate CPU assignment feasibility from archived EXP117 layouts and demand."""
import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from edge_joint import runtime as core


SOURCE=Path('runs/results/EXP117')
OUT=SOURCE.with_name('EXP118')


@lru_cache(maxsize=1024)
def layout_constraints(encoded, capacities):
    nx=len(capacities)
    bits=np.unpackbits(np.frombuffer(bytes.fromhex(encoded),np.uint8)).reshape(-1,nx)
    stage,node=np.nonzero(bits)
    i=np.arange(len(stage));ratio=len(stage)
    objective=np.zeros(ratio+1);objective[-1]=1
    equal=coo_matrix((np.ones(ratio),(stage,i)),shape=(len(bits),ratio+1)).tocsc()
    upper=coo_matrix((np.r_[np.ones(ratio),-np.asarray(capacities)],
        (np.r_[node,np.arange(nx)],np.r_[i,np.full(nx,ratio)])),shape=(nx,ratio+1)).tocsc()
    return objective,equal,upper,bits.sum(1)


def min_utilization(encoded,capacities,demand_work):
    objective,equal,upper,replicas=layout_constraints(encoded,tuple(capacities))
    result=linprog(objective,A_eq=equal,b_eq=demand_work,A_ub=upper,b_ub=np.zeros(len(capacities)),method='highs')
    if not result.success:raise ValueError(result.message)
    return float(result.fun),int(np.sum(replicas==1))


def seal():
    OUT.mkdir(exist_ok=True)
    target=OUT/'protected_before.json'
    if target.exists():
        print('Existing protection manifest',core.sha(target));return
    prior=core.read(SOURCE/'protected_before.json')['files']
    files={Path(name) for name in prior}
    for directory in (SOURCE,Path('research/EXP117')):
        files.update(path for path in directory.rglob('*') if path.is_file())
    rows={}
    for path in sorted(files):
        sha=core.sha(path);name=path.as_posix()
        if name in prior:assert sha==prior[name]['sha256'],name
        rows[name]=dict(bytes=path.stat().st_size,sha256=sha)
    core.write(target,dict(recorded_at=core.now().isoformat(),base='a2f6bdc014a0fe4af4d7927947e7afd61c80149a',files=rows))


def verify_protected():
    manifest=OUT/'protected_before.json'
    records=core.read(manifest)['files']
    differences={}
    for name,record in records.items():
        path=Path(name)
        if not path.is_file():differences[name]='missing'
        elif core.sha(path)!=record['sha256']:differences[name]='changed'
    result=dict(verified=not differences,checked=len(records),bytes=sum(v['bytes'] for v in records.values()),
                before_sha256=core.sha(manifest),differences=differences,at=core.now().isoformat())
    core.write(OUT/'protection_after.json',result)
    assert result['verified'],differences


def first_development_divergence():
    path=OUT/'development/compact/pressure.json'
    if not (OUT/'development/paired.json').exists():return
    original=core.read(SOURCE/'control.20261205/compact/holdout.200.json');trial=core.read(path)
    assert original['user_trace_hash']==trial['user_trace_hash'] and original['model_hashes']==trial['model_hashes']
    for old,new in zip(original['rows'],trial['rows'],strict=True):
        if old['action']==new['action']:
            for key in ('trace_sha256','old_matrix','active_matrix','candidate_matrix','dispatch_stage_node','backlog_out'):
                assert old[key]==new[key],(old['period'],key)
            continue
        for key in ('timing_observation','timing_audit','old_matrix','candidate_matrix','trace_sha256','backlog_in'):
            assert old[key]==new[key],key
        fields=('period','action','backlog_in','backlog_out','reward_raw','censored','e2e_penalized','q_centered','holding_cost','switch_cost')
        core.write(OUT/'development/first_divergence.json',dict(same_prefix_windows=old['period']-1,
            same_predecision_observation=True,request_identity=original['user_trace_hash'],
            stage_pressure={k:max(old['timing_audit'][k]) for k in ('pressure_old','pressure_new')},
            control={k:old[k] for k in fields},pressure={k:new[k] for k in fields}))
        return


def audit_independent_ranking():
    paths=[OUT/f'{lane}.20261205'/'compact/holdout.200.json' for lane in ('control','aligned')]
    if not all(path.is_file() for path in paths):return
    control,trial=[core.read(path) for path in paths]
    assert control['user_trace_hash']==trial['user_trace_hash']
    assert all(control['model_hashes'][x]==trial['model_hashes'][x] for x in ('D','S_online','S_target'))
    plan=core.read(OUT/'protocol.json');env=core.world(trial['case'],plan['candidate'])
    first=None;records=[]
    for old,new in zip(control['rows'],trial['rows'],strict=True):
        if new['period']==1:continue
        audit=new['timing_audit']
        keep,redeploy=(max(audit[k]) for k in ('pressure_old','pressure_new'))
        gain=max(keep-1.,0.)-max(redeploy-1.,0.)
        gap=new['q_centered'][1]-new['q_centered'][0]
        work=np.asarray(new['demand_by_service'])[env.w.stage_service]*env.w.stages[:,0]
        active_lp,_=min_utilization(new['active_matrix'],env.w.nodes[:,0],work)
        proposed_lp,_=min_utilization(new['candidate_matrix'],env.w.nodes[:,0],work)
        evidence=dict(period=new['period'],control_action=old['action'],pressure_action=new['action'],
            control_delta_q=old['q_centered'][1]-old['q_centered'][0],total_delta_q=gap,prior_delta=gain,residual_delta_q=gap-gain,
            maximum_stage_keep=keep,maximum_stage_redeploy=redeploy,active_lp=active_lp,proposal_lp=proposed_lp,
            control_reward=old['reward_raw'],pressure_reward=new['reward_raw'],control_censored=old['censored'],
            pressure_censored=new['censored'],pressure_backlog_in=new['backlog_in'],pressure_backlog_out=new['backlog_out'])
        records.append(evidence)
        if first is not None:continue
        if old['action']==new['action']:
            for key in ('active_matrix','candidate_matrix','dispatch_stage_node','backlog_out','trace_sha256'):
                assert old[key]==new[key],(old['period'],key)
        else:
            for key in ('timing_observation','timing_audit','old_matrix','candidate_matrix','trace_sha256','backlog_in'):
                assert old[key]==new[key],key
            first=evidence
    severe=[r for r in records if r['pressure_reward']<=-20]
    core.write(OUT/'independent_ranking.json',dict(first_divergence=first,rows=records,request_identity=trial['user_trace_hash'],
        severe=len(severe),severe_prior_zero=sum(r['prior_delta']==0 for r in severe),
        severe_lp_overload=sum(r['active_lp']>1 for r in severe),
        severe_lp_overload_prior_zero=sum(r['active_lp']>1 and r['prior_delta']==0 for r in severe)))


def audit():
    plan=core.read(SOURCE/'protocol.json');evidence={}
    for file in sorted(SOURCE.glob('*/compact/holdout.*.json')):
        record=core.read(file);rows=record['rows']
        env=core.world(record['case'],plan['candidate'])
        capacity=tuple(env.w.nodes[:,0]);work=env.w.stages[:,0];service=env.w.stage_service
        results=[]
        for row in rows:
            offered=np.asarray(row['demand_by_service'])[service]*work
            active,singleton=min_utilization(row['active_matrix'],capacity,offered)
            proposal,_=min_utilization(row['candidate_matrix'],capacity,offered)
            results.append(dict(period=row['period'],active=active,proposal=proposal,singleton=singleton,
                command=row['action'],reward=row['reward_raw'],censored=row['censored'],
                request_backlog=row['backlog_out'],global_cpu=float(offered.sum()/sum(capacity))))
        name=f'{file.parts[-3]}.{file.stem}'
        evidence[name]=dict(rows=results,max_active=max(r['active'] for r in results),
            max_proposal=max(r['proposal'] for r in results),max_global=max(r['global_cpu'] for r in results),
            active_overload=sum(r['active']>1 for r in results),proposal_overload=sum(r['proposal']>1 for r in results),
            severe=sum(r['reward']<=-20 for r in results),censor=sum(r['censored'] for r in results))
    core.write(OUT/'cpu_layout_audit.json',evidence)
    first_development_divergence()
    audit_independent_ranking()
    for key,value in evidence.items():print(key,{k:v for k,v in value.items() if k!='rows'})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--seal',action='store_true')
    mode.add_argument('--protect',action='store_true')
    args=parser.parse_args()
    if args.seal:seal()
    elif args.protect:verify_protected()
    else:audit()
