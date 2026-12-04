"""Shared ledger, delayed-credit timing loop and lifecycle result annotation."""
from pathlib import Path
from functools import partial
from dataclasses import asdict,replace
import math
import numpy as np
from edge_joint import runtime as core,physical_checkpoint as physical
from edge_joint.versioned_timing import VersionedTiming,VersionedTransition
from edge_joint.adaptive_storage import random_state,restore_random
from edge_joint.lifecycle_recovery import stamp,assert_no_uncommitted_work
from edge_joint.training_safety import persistent_failure
class Paused(RuntimeError):pass
class SafetyStop(RuntimeError):pass
def version(L,p):
    h=L.hashes()
    return dict(schema='EXP107-DS-execution-v1',D=h['D'],S_online=h['S_online'],
        execution=p['DS_execution_identity'],config=asdict(replace(L.cfg,freeze_ds=True)),
        candidate='one deterministic D mean decoded with per-scenario fixed key',S_epsilon=0,
        # target is preserved/audited separately; it is not called by the scheduling policy.
        S_target_used_for_inference=False)
def enforce_result_safety(z,train):
    import math
    for r in z['rows']:
        for k in ('reward_raw','conservation_error','capacity_error'):
            if not math.isfinite(r[k]):raise SafetyStop(f"{z['run']}: nonfinite_{k}")
    for k in ('task_e2e','task_penalized','total','reward_sum'):
        if z['metrics'][k] is None or not math.isfinite(z['metrics'][k]):
            raise SafetyStop(f"{z['run']}: nonfinite_{k}")
    fail=persistent_failure(z['rows'])
    if fail and train:raise SafetyStop(f"{z['run']}: {fail}")

class ServiceEngine:
    def __init__(self,root,plan,budget_root=None):
        self.root=Path(root);self.plan=plan;self.broot=Path(budget_root or root)
        for d in ('models','episodes','compact','logs','updates','prefix','states'):(self.root/d).mkdir(parents=True,exist_ok=True)
        self.broot.mkdir(parents=True,exist_ok=True)
        self.seed=int(self.root.name.removeprefix('seed')) if self.root.name.startswith('seed') else 20261113
    def append(self,path,value):core.append(path,value)

    def budget(self):
        f=self.broot/'physical_budget.json'
        return core.read(f) if f.exists() else dict(attempted=0,completed=0,events=0,tail_attempted=0,tail_completed=0,
            D=0,baseline=0,S=0,T=0,engineering_D=0,engineering_baseline=0,engineering_S=0,engineering_T=0)

    def gradients(self,name,counts,engineering=False):
        b=self.budget();prefix='engineering_' if engineering else ''
        for k,n in counts.items():b[prefix+k]+=n
        core.write(self.broot/'physical_budget.json',b)
        self.append(self.broot/'gradient_attempts.jsonl',dict(run=name,root=str(self.root),engineering=engineering,counts=counts,at=core.now().isoformat()))

    def cached(self,name):
        f=self.root/f'episodes/{name}.json'
        if f.exists():
            z=core.read(f);assert z.get('protocol',z.get('source_protocol'))==core.fp(self.plan);return z

    def charge(self,p,name,period,start,tail=0,**more):
        b=self.budget()
        if start:assert b['attempted']<p['physical_limit'],'Physical hard cap reached'
        b['attempted' if start else 'completed']+=1;b['tail_attempted' if start else 'tail_completed']+=tail
        if not start:b['events']+=more['events']
        core.write(self.broot/'physical_budget.json',b)
        z=dict(at=core.now().isoformat(),seed=self.seed,root=str(self.root),run=name,period=period,start=start,tail=tail,**more)
        self.append(self.broot/'attempts.jsonl',z);core.write(self.broot/'worker_progress.json',z)

    def pending(self,L,name):
        self.save(L,'pending',job=name,result_sha256=core.sha(self.root/f'episodes/{name}.json'),complete_job=True)

    def annotate(self,z,name):
        rows=z['rows'];arr=[]
        if not rows or 'lifecycle' not in rows[0]:return z
        for r in rows:
            if 'lifecycle' not in r:continue
            a=r['lifecycle'];assert sum(a['access_users'])==sum(a['region_users'])==a['active_users']
            assert 2500<=a['active_users']<=4500
            arr.extend(r.get('arriving_users',[]))
        # The partial smoke result excludes its still-unsettled final cohort.
        if z.get('unsettled_last_row'):arr.extend(z['unsettled_last_row'].get('arriving_users',[]))
        by_time={(a[3],a[1],a[2]):a[0] for a in arr}
        assert len(by_time)==len(arr)
        for r in z['ledger']:
            r['user']=by_time[(r['arrival'],r['access'],r['service'])]
        for r in rows:
            if 'true_completed' not in r:
                done=[q for q in z['ledger'] if r['start']<=q['arrival']<r['end'] and q['finish'] is not None]
                r['true_completed']=len(done);r['true_completed_sum']=sum(q['finish']-q['arrival'] for q in done)
            values=[x['utilization'] for x in r.get('cpu',[])]
            if values:r['cpu_utilization_mean']=sum(values)/len(values);r['cpu_utilization_max']=max(values)
        z['user_trace_hash']=core.fp([[a[0],a[3],a[2],a[1]] for a in arr])
        core.write(self.root/f'episodes/{name}.json',z)
        light=core.read(self.root/f'compact/{name}.json');light['user_trace_hash']=z['user_trace_hash']
        for r,full in zip(light['rows'],rows):
            r.pop('arriving_users',None)
            for k in ('true_completed','true_completed_sum','cpu_utilization_mean','cpu_utilization_max'):
                if k in full:r[k]=full[k]
        core.write(self.root/f'compact/{name}.json',light)
        return z

    def long_episode(self,L,case,name,train=False,policy=None,stop_after=None,engineering=False):
        cached=self.cached(name)
        if cached is not None:return cached
        before=core.digest(L.state());rng=random_state();desc=version(L,self.plan)
        v=core.fp(desc)
        # fingerprint() and project fp both use canonical JSON with identical separators.
        from edge_joint.constrained_timing import fingerprint
        v=fingerprint(desc)
        if train:
            assert isinstance(L.t,VersionedTiming)
            assert L.t.bind(desc)==v
            core.write(self.root/'DS_versions.json',L.t.versions)
        saved={k:getattr(physical,k) for k in ('ROOT','charge','record_gradient','save_state','append','Transition')}
        stop=[None];state=None
        current=self.root/'states/current.pkl'
        active=self.root/'states/current.json'
        def save(path,s,p):
            if train:
                s.update(job=name,seed=L.seed,stage='T',rng_before=rng,DS_version=v)
                stamp(s,self.broot)
                saved['save_state'](current,s,p)
                core.write(active,dict(job=name,seed=L.seed,next_period=s['next_period'],protocol=core.fp(p)))
        def charge(run,period,start,tail=0,**more):
            if start and (stop[0] or (self.broot/'PAUSE_REQUESTED').exists()):
                if state['sim'] is not None:save(current,state,self.plan)
                if stop[0]:raise SafetyStop(stop[0])
                raise Paused('Complete continuous-physics boundary saved')
            self.charge(self.plan,run,period,start,tail,**more)
        def grad(run,log):
            self.gradients(run,dict(T=1),engineering);self.append(self.root/f'updates/{run}.jsonl',log)
        def append(path,z):
            # Preserve stage/node aggregate choices, not EXP106's large node7/12 focal dump.
            if Path(path).parent.name=='node_dispatch':
                z['choices'].clear()
                return
            saved['append'](path,z)
            if train and 'previous_scored' in z:
                r=z['previous_scored']
                if r['reward_raw']<=-20 or r['censored']:
                    self.append(self.root/'risk.jsonl',dict(run=name,period=r['period'],kind='training',
                        explored=r.get('t_explored'),epsilon=r.get('t_epsilon'),reward=r['reward_raw'],
                        censored=r['censored'],backlog=r['backlog_out'],ds_version=v))
                stop[0]=persistent_failure(state['rows'])
        physical.ROOT=self.root;physical.charge=charge;physical.record_gradient=grad
        physical.save_state=save;physical.append=append
        physical.Transition=partial(VersionedTransition,ds_version=v)
        try:
            if train and active.exists() and core.read(active)['job']==name:
                state=physical.load_state(current,self.plan);assert_no_uncommitted_work(state,self.broot);L=state['L'];rng=state['rng_before']
                assert state['case']==case and state['DS_version']==v
                assert fingerprint(version(L,self.plan))==v
            else:state=physical.initial(self.plan,L,case)
            end=stop_after or 168
            z=physical.execute(self.plan,state,name,end,train=train,policy=policy)
            L.s.actions=state['initial_S_actions'];assert core.digest(core.ds_state(L))==state['source_DS']
            restore_random(rng)
            if not train:assert core.digest(L.state())==before,'Evaluation altered training state'
            z.update(run=name,stage='T' if train else 'evaluation',seed=L.seed,policy=policy,train=train,
                     ds_version=v,full_DS_state_frozen=True,true_reset=True)
            core.write(self.root/f'episodes/{name}.json',z)
            light=core.read(self.root/f'compact/{name}.json');light.update({k:z[k] for k in ('stage','seed','policy','train','ds_version','full_DS_state_frozen','true_reset')})
            core.write(self.root/f'compact/{name}.json',light)
            if train:self.pending(L,name)
            self.resumed_learners=L
            if stop[0]:raise SafetyStop(stop[0])
            self.annotate(z,name)
            enforce_result_safety(z,train)
            return z
        finally:
            for k,val in saved.items():setattr(physical,k,val)
            restore_random(rng)
