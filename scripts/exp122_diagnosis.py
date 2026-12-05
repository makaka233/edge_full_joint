"""EXP122 frozen diagnostics on the recovered EXP116 engine. Never trains."""
from __future__ import annotations
import argparse
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback

import cloudpickle
import numpy as np
import torch

from edge_joint import matched_service as m
from edge_joint.adaptive_storage import random_state, restore_random
from scripts import exp088_run as physics, exp106_physics as checkpoint
from scripts.exp090_run import statistics

ROOT = Path('runs/results/EXP122')
DOC = Path('research/EXP122')
SEEDS = (20261113, 20261117)


def now(): return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')
def read(p): return json.loads(Path(p).read_text(encoding='utf8'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024), b''): h.update(b)
    return h.hexdigest()
def write(p,z):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    data=json.dumps(z,ensure_ascii=False,allow_nan=False,default=lambda v:v.tolist() if isinstance(v,np.ndarray) else v.item() if isinstance(v,np.generic) else str(v)).encode('utf8')
    # Established bounded Windows publication retries; never retry a physical step.
    m.io.LOG=ROOT/'io_events.jsonl'
    m.io.atomic(p,lambda f:f.write(data))
def append(p,z):
    import os
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('a',encoding='utf8') as f:
        f.write(json.dumps(z,allow_nan=False,default=lambda v:v.tolist() if isinstance(v,np.ndarray) else v.item() if isinstance(v,np.generic) else str(v))+'\n');f.flush();os.fsync(f.fileno())
def matrix(h): return np.unpackbits(np.frombuffer(bytes.fromhex(h),dtype=np.uint8)).reshape(28,32).astype(bool)
def formal(seed,method='proposed'):
    return read(f'runs/results/comparison_evaluation/eight_scenarios/jobs/baseline.{method}.{seed}/summary.json')
def source(seed): return Path(f'runs/results/EXP115/multi/seed{seed}/models/last.pt')


def forbid(*a,**kw): raise AssertionError('EXP122 forbids gradient updates')


@contextmanager
def worker_lock():
    import msvcrt
    ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/'worker.lock').open('a+b') as f:
        if f.tell()==0:f.write(b'0');f.flush()
        f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        try:yield
        finally:f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)


def write_guard():
    """Constrain this worker's filesystem mutations to its registered output tree."""
    import os
    import tempfile
    sys.dont_write_bytecode=True
    allowed=ROOT.resolve()
    tmp=allowed/'tmp';tmp.mkdir(parents=True,exist_ok=True)
    os.environ['TMP']=os.environ['TEMP']=str(tmp);tempfile.tempdir=str(tmp)
    os.environ['TORCHINDUCTOR_CACHE_DIR']=str(tmp/'torchinductor')
    def check(path):
        if isinstance(path,(str,bytes,Path)):
            q=Path(os.fsdecode(path)).resolve()
            if not q.is_relative_to(allowed):raise PermissionError('EXP122 outside-output write: '+str(q))
    def hook(event,args):
        if event=='open':
            path,mode,flags=args
            if (mode and any(c in mode for c in 'wax+')) or flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND):check(path)
        elif event in ('os.remove','os.rmdir','os.mkdir'):check(args[0])
        elif event in ('os.rename','os.replace'):
            check(args[0]);check(args[1])
    sys.addaudithook(hook)


def load(seed):
    """Relocate every potentially writing legacy global before constructing a world."""
    from scripts import exp115_parallel
    m.ROOT=ROOT/'worlds';exp115_parallel.ROOT=m.ROOT;m.install('multi')
    p=read('runs/results/EXP115/protocol.json')
    case=next(c for c in p['cases'] if c['seed']==seed and c['part']=='test' and c['index']==0)
    assert sha(source(seed))==formal(seed)['source_sha256'],'Mature source identity changed'
    z=torch.load(source(seed),map_location='cpu',weights_only=False)
    L=m.Learners(seed,z['state']['t']['meta']['scales'],arm='multi');L.restore(z['state'])
    torch.set_num_threads(1)
    torch.Tensor.backward=forbid;torch.optim.Adam.step=forbid
    return L,case,p


def new_state(L,case,p):
    e=m.world(case,p['candidate'])
    assert e.tail==8 and e.cost['delay_weight']==10 and e.w.nodes.shape[0]==32
    assert e.c.cpu_allocator=='finish_pf'
    return dict(e=e,sim=None,ctx=physics.context(),case=case,rows=[],next_period=1)


def snapshot(s):
    """Full event graph, request ledger, RNG and demand state, no learner object."""
    sim=s['sim'];saved=sim.scheduler if sim is not None else None
    if sim is not None:sim.scheduler=None
    try:
        fp=checkpoint.physical_fingerprint(s['e'],sim,s['ctx']) if sim is not None else None
        data=cloudpickle.dumps(dict(state=s,rng=random_state(),fingerprint=fp),protocol=5)
    finally:
        if sim is not None:sim.scheduler=saved
    return data


def restore(data):
    q=cloudpickle.loads(data);s=q['state'];restore_random(q['rng'])
    if s['sim'] is not None:
        assert checkpoint.physical_fingerprint(s['e'],s['sim'],s['ctx'])==q['fingerprint']
    return s


def save_snapshot(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    assert not path.exists(),str(path)
    with path.open('xb') as f:f.write(data)
    write(path.with_suffix('.json'),dict(path=path.as_posix(),sha256=sha(path),bytes=len(data),at=now()))


def charge(job,p,start,tail=0,**kw):
    protocol=read(ROOT/'physical_protocol.json')
    b=read(ROOT/'physical_budget.json') if (ROOT/'physical_budget.json').exists() else dict(attempted=0,completed=0,tail_attempted=0,tail_completed=0,D=0,S=0,T=0,jobs={})
    if start:
        assert b['attempted']<protocol['hard_cap_gs']
        assert job in protocol['job_caps'],job
        assert b['jobs'].get(job,0)<protocol['job_caps'][job],(job,'cap')
        b['jobs'][job]=b['jobs'].get(job,0)+1
    b['attempted' if start else 'completed']+=1
    b['tail_attempted' if start else 'tail_completed']+=tail
    write(ROOT/'physical_budget.json',b)
    z=dict(job=job,period=p,start=start,tail=tail,at=now(),**kw)
    append(ROOT/'physical_attempts.jsonl',z);write(ROOT/'progress.json',z)


def step(s,L,job,*,layout=None,action=None,autonomous=False):
    p=s['next_period'];e,sim,ctx=s['e'],s['sim'],s['ctx'];case=s['case']
    model=(replace(L.cfg,freeze_ds=True),L.d,L.s,L.gate)
    prepared=physics.observation(e,sim,ctx,p,case,model)
    proposed_by_d=physics.matrix_hex(prepared['candidate'])
    q=None
    if autonomous:
        action,q,_=(1,None,False) if p==1 else L.t.act([*prepared['x'],(169-p)/167],0.)
    if layout is not None:prepared['candidate']=np.asarray(layout,dtype=bool)
    if action is None:action=int(p==1)
    assert prepared['candidate'].any(1).all()
    assert np.all(prepared['candidate'].T@e.spec<=e.capacity+1e-8)
    tail=8 if p==168 else 0;charge(job,p,True,tail)
    tick=time.perf_counter();old_events=sim.events if sim is not None else 0
    sim,row,cohort=physics.step(e,sim,ctx,p,case,model,prepared,action,finalize=p==168)
    if s['rows']:
        prev=s['rows'][-1]
        physics.settle(e,prev,[r for r in sim.requests if prev['start']<=r.arrival.time<prev['end']])
    row.update(t_action=action if p>1 else None,q_centered=q,stage_replicas=sim.deployment.sum(1).tolist(),arrived_count=len(cohort),
               proposed_by_D_matrix=proposed_by_d,timing_observation_candidate_matrix=proposed_by_d,
               imposed_layout=None if layout is None else physics.matrix_hex(layout))
    s['rows'].append(row);s['sim']=sim;s['next_period']=p+1
    append(ROOT/'raw_steps'/f'{job}.jsonl',dict(period=p,previous_scored=s['rows'][-2] if len(s['rows'])>1 else None,current=row,
        completions_in_window=[[r.id,r.arrival.time,r.finish] for r in sim.requests if r.finish is not None and (p-1)*24<r.finish<=sim.now]))
    charge(job,p,False,tail,seconds=time.perf_counter()-tick,events=sim.events-old_events,inflight=sim.active_requests)
    return row


def result(s,start=1,horizon=None):
    sim=s['sim'];final=s['next_period']==169
    rows=[r for r in s['rows'] if r['period']>=start and 'score_deadline' in r]
    if horizon is not None:rows=rows[:horizon]
    assert rows
    lo,hi=rows[0]['start'],rows[-1]['end']
    req=[r for r in sim.requests if lo<=r.arrival.time<hi]
    ledger=[dict(id=r.id,user=int(r.arrival.user),arrival=r.arrival.time,service=int(r.arrival.service),access=int(r.arrival.access),finish=r.finish,index=r.index) for r in req]
    identity=[[r.id,int(r.arrival.user),r.arrival.time,int(r.arrival.service),int(r.arrival.access)] for r in sim.requests]
    met=statistics(rows,ledger,sum(r.finish is None for r in req))
    met['completed_p95']=float(np.quantile([r.finish-r.arrival.time for r in req if r.finish is not None],.95)) if any(r.finish is not None for r in req) else None
    return dict(metrics=met,rows=rows,ledger=ledger,request_identity=m.c.r.fp(identity),request_trace=identity,physical_next_period=s['next_period'],observed_until=sim.now,true_terminal=final,scored_periods=[r['period'] for r in rows])


def verify_frozen(L,before,rng,counts):
    L.s.actions=counts['S_actions'];restore_random(rng)
    assert m.digest(L.state())==before,'Learning state changed during diagnosis'


def pause_boundary(s,job):
    if (ROOT/'PAUSE_REQUESTED').exists():
        f=ROOT/'paused'/f'{job}.p{s["next_period"]}.pkl';save_snapshot(f,snapshot(s))
        write(ROOT/'paused'/f'{job}.json',dict(snapshot=f.as_posix(),snapshot_sha256=sha(f),next_period=s['next_period'],
            source_sha256=sha(source(s['case']['seed'])),protocol_sha256=sha(ROOT/'physical_protocol.json'),execution=read(ROOT/'run_source.json')))
        raise SystemExit(75)


def restored_pause(job,seed):
    record=read(ROOT/'paused'/f'{job}.json');s=restore(Path(record['snapshot']).read_bytes())
    assert record['snapshot_sha256']==sha(record['snapshot'])
    assert record['source_sha256']==sha(source(seed))
    assert record['protocol_sha256']==sha(ROOT/'physical_protocol.json')
    assert record['execution']['files']==read(ROOT/'run_source.json')['files']
    budget=read(ROOT/'physical_budget.json')
    assert s['next_period']-1==budget['jobs'][job], 'Pause state cannot skip or repeat charged GS'
    assert s['case']['seed']==seed
    return s


def run_prefix(seed):
    job=f'prefix.{seed}';out=ROOT/'jobs'/job
    assert not (out/'summary.json').exists()
    L,case,p=load(seed);rng=random_state();before=m.digest(L.state());counts=L.counts()
    resume=ROOT/'paused'/f'{job}.json'
    s=restored_pause(job,seed) if resume.exists() else new_state(L,case,p)
    selected=read(ROOT/'physical_protocol.json')['timing_periods'][str(seed)]
    refs=formal(seed)['rows'];ticks=time.perf_counter()
    for period in range(s['next_period'],selected):
        pause_boundary(s,job);r=step(s,L,job,autonomous=True)
        ref=refs[period-1]
        assert r['arrived_count']==ref['requests']
        for k in ('active_matrix','t_action','backlog_out'):
            assert r[k]==ref[k],(seed,period,k,r[k],ref[k])
        for k in ('holding_cost','switch_cost'):
            assert abs(r[k]-ref[k])<1e-10,(period,k)
        if period>1:
            prev=s['rows'][-2];old=refs[period-2]
            for k in ('reward_raw','e2e_penalized'):
                assert abs(prev[k]-old[k])<1e-10,(seed,period,k,prev[k],old[k])
    data=snapshot(s);restore(data)
    save_snapshot(ROOT/'snapshots'/f'timing.{seed}.p{selected}.pkl',data)
    z=result(s);z.update(job=job,seconds=time.perf_counter()-ticks,fidelity='all prefix layouts/actions/costs/backlogs and settled cohort Rewards match formal P1',new_gradients=0)
    verify_frozen(L,before,rng,counts);write(out/'summary.json',z)


def run_full(seed,mode,attempt=None):
    from scripts.exp122_s_controls import scheduling_control
    logical_job=f'{mode}.{seed}';job=logical_job+('.'+attempt if attempt else '');out=ROOT/'jobs'/job
    assert not (out/'summary.json').exists()
    L,case,p=load(seed);rng=random_state();before=m.digest(L.state());counts=L.counts();tick=time.perf_counter()
    resume=ROOT/'paused'/f'{job}.json'
    s=restored_pause(job,seed) if resume.exists() else new_state(L,case,p)
    refs=formal(seed)['rows'];initial=matrix(refs[0]['active_matrix'])
    if mode=='P4_KEEP_P3':initial=np.asarray(read(f'runs/results/comparison_evaluation/static_placement/solutions/baseline/seed{seed}/solution.json')['matrix'],dtype=bool)
    p3=mode in ('P1_REPLAY_P3','P4_KEEP_P3')
    with scheduling_control(L.s,mode='p3' if p3 else 'learned',state=s) as ctl:
        for period in range(s['next_period'],169):
            s['_selected_categories']=sorted(ctl.selected)
            pause_boundary(s,job)
            if mode=='D0_KEEP_S' and period in (33,113):
                data=snapshot(s);restore(data);save_snapshot(ROOT/'snapshots'/f'replica.{seed}.p{period}.pkl',data)
            # Preserve only preregistered first-disagreement strata; reference snapshots
            # are captured before the period, not fabricated at a changed queue.
            sample=(mode=='D0_KEEP_S' and 2<=period<=16)
            data=snapshot(s) if sample else None
            if sample:ctl.begin_sampling(period)
            active=matrix(refs[period-1]['active_matrix']) if mode=='P1_REPLAY_P3' else initial
            action=(1 if period==1 else refs[period-1]['t_action']) if mode=='P1_REPLAY_P3' else int(period==1)
            ctl.reset_period()
            row=step(s,L,job,layout=active,action=action)
            row.update(ctl.period_evidence())
            if mode=='P1_REPLAY_P3':assert row['active_matrix']==refs[period-1]['active_matrix']
            if sample:
                picked=ctl.end_sampling()
                if picked:
                    snap=ROOT/'snapshots'/f'schedule.{seed}.p{period}.pkl';save_snapshot(snap,data)
                    for item in picked:
                        item.update(seed=seed,period=period,snapshot=snap.as_posix())
                        append(ROOT/'schedule_selection.jsonl',item)
            if period%16==0:print(job,period,'GS',round(time.perf_counter()-tick,1),'seconds',flush=True)
            if period%16==0 and period<168:
                checkpoint_path=ROOT/'recovery'/job/'current.pkl';data=snapshot(s)
                m.io.LOG=ROOT/'io_events.jsonl';m.io.atomic(checkpoint_path,lambda f:f.write(data))
                write(checkpoint_path.with_suffix('.json'),dict(next_period=s['next_period'],sha256=sha(checkpoint_path),job=job,
                    committed_gs=read(ROOT/'physical_budget.json')['jobs'][job],source_sha256=sha(source(seed)),case=case,
                    execution=read(ROOT/'run_source.json'),protocol_sha256=sha(ROOT/'physical_protocol.json'),
                    journal_sha256=sha(ROOT/'raw_steps'/f'{job}.jsonl'),
                    policy='Evidence checkpoint only: resume requires explicit exact boundary audit; never replay already charged GS invisibly'))
    z=result(s);assert z['request_identity']==formal(seed)['request_identity'],'Exogenous request identity mismatch'
    z.update(job=job,logical_job=logical_job,seed=seed,mode=mode,case=case,seconds=time.perf_counter()-tick,source_sha256=sha(source(seed)),new_gradients=0,learning_before=before,execution_source=read(ROOT/'run_source.json'))
    verify_frozen(L,before,rng,counts);z['learning_after']=m.digest(L.state())
    write(out/'summary.json',z)


def run_fork(seed,kind,period,arm,category=None):
    from scripts.exp122_s_controls import scheduling_control
    job=f'{kind}.{seed}.p{period}.{arm}' if kind!='schedule' else f'{kind}.{seed}.{category}.{arm}'
    out=ROOT/'jobs'/job;assert not (out/'summary.json').exists()
    L,case,p=load(seed);rng=random_state();before=m.digest(L.state());counts=L.counts();tick=time.perf_counter()
    selected=None
    if kind=='schedule':
        records=[json.loads(x) for x in (ROOT/'schedule_selection.jsonl').read_text().splitlines()]
        selected=next(r for r in records if r['seed']==seed and r['category']==category)
        period=selected['period'];path=Path(selected['snapshot'])
    else:path=ROOT/'snapshots'/f'{kind}.{seed}.p{period}.pkl'
    s=restore(path.read_bytes());assert s['next_period']==period
    opening=checkpoint.physical_fingerprint(s['e'],s['sim'],s['ctx'])
    total={'timing':13,'replica':9,'schedule':2}[kind]
    layout=s['sim'].deployment.copy()
    if kind=='timing' and arm=='redeploy':
        model=(replace(L.cfg,freeze_ds=True),L.d,L.s,L.gate)
        layout=physics.observation(s['e'],s['sim'],s['ctx'],period,case,model)['candidate']
    if kind=='replica' and arm=='delete':
        node=read(ROOT/'physical_protocol.json')['replicas'][str(seed)]
        assert layout[node[0],node[1]] and layout[node[0]].sum()>1
        layout[node[0],node[1]]=False
    forced=None
    if kind=='schedule':forced=dict(record=selected,action=selected['s_node'] if arm=='learned' else selected['p3_node'])
    horizons={'timing':(1,4,12),'replica':(1,4,8),'schedule':(1,)}[kind]
    observed={};affected={}
    with scheduling_control(L.s,mode='learned',forced=forced,state=s) as ctl:
        for j in range(total):
            action=int(j==0 and kind in ('timing','replica') and arm in ('redeploy','delete'))
            ctl.reset_period()
            row=step(s,L,job,layout=layout,action=action)
            row.update(ctl.period_evidence())
            if j in horizons:
                observed[str(j)]=result(s,start=period,horizon=j)['metrics']
                affected[str(j)]=result(s,start=max(1,period-1),horizon=j+int(period>1))['metrics']
        if forced is not None:assert ctl.forced_count==1
    z=result(s,start=period,horizon=horizons[-1])
    z.update(job=job,seed=seed,kind=kind,arm=arm,period=period,category=category,opening_fingerprint=opening,snapshot_sha256=sha(path),layout=physics.matrix_hex(layout),new_gradients=0,seconds=time.perf_counter()-tick,horizons=observed,affected_horizons=affected,source_sha256=sha(source(seed)),learning_before=before,forced_count=ctl.forced_count,
             ordinary_settlement_window=True,executed_cost=sum(r['holding_cost']+r['switch_cost'] for r in s['rows'] if r['period']>=period))
    # Original deadline settlement for all affected current/previous arrival cohorts.
    if selected is not None:
        focal=next(r for r in s['sim'].requests if r.id==selected['request_id'])
        deadline=(int(focal.arrival.time//24)+1)*24+8
        z['focal']=dict(id=focal.id,arrival=focal.arrival.time,finish=focal.finish,deadline=deadline,penalized=(focal.finish-focal.arrival.time if focal.finish is not None and focal.finish<=deadline else deadline-focal.arrival.time+s['e'].failure_penalty))
        z['affected']=result(s,start=max(1,period-1),horizon=2)
    verify_frozen(L,before,rng,counts);z['learning_unchanged']=True;z['learning_after']=m.digest(L.state())
    write(out/'summary.json',z)


def cli():
    a=argparse.ArgumentParser();a.add_argument('command',choices=['prefix','full','fork','status','pause','unpause']);a.add_argument('--seed',type=int,choices=SEEDS);a.add_argument('--mode');a.add_argument('--kind');a.add_argument('--period',type=int);a.add_argument('--arm');a.add_argument('--category');a.add_argument('--attempt');args=a.parse_args()
    if args.command=='status':print(json.dumps(read(ROOT/'physical_budget.json'),indent=2));return
    if args.command=='pause':write(ROOT/'PAUSE_REQUESTED',dict(at=now()));return
    if args.command=='unpause':(ROOT/'PAUSE_REQUESTED').unlink(missing_ok=True);return
    write_guard()
    try:
        with worker_lock():
            if args.command=='prefix':run_prefix(args.seed)
            elif args.command=='full':run_full(args.seed,args.mode,args.attempt)
            else:run_fork(args.seed,args.kind,args.period,args.arm,args.category)
    except Exception:
        z=dict(args=vars(args),at=now(),traceback=traceback.format_exc())
        append(ROOT/'failures.jsonl',z);raise

if __name__=='__main__':cli()
