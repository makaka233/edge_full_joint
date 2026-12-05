"""EXP112 opt-in demand and input adapters; reuse established physical/learning loops."""
from pathlib import Path
from copy import deepcopy
import torch
from scripts import exp107_engine as old
from edge_d.user_lifecycle import UserPlan,LifecycleDemandWorld
from edge_joint.lifecycle_learning import PlannedPlacementPolicy,PlannedTiming
from edge_joint.lifecycle_recovery import stamp,assert_no_uncommitted_work
from scripts.exp112_checkpoint_io import publish as durable_publish,atomic as durable_atomic

c=old.c;ROOT=Path('runs/results/EXP112');BaseEngine=old.Engine
original_world=c.r.world;original_random=old.random_learners
physical=old.physical;Paused=old.Paused;SafetyStop=old.SafetyStop
original_save_state=physical.save_state

def save_state_with_ledger(path,state,p):
    stamp(state,ROOT);original_save_state(path,state,p)

def key(*parts):return c.r.stable_seed('EXP112-v1',*parts)

def world(case,candidate,diagnostic=None):
    env=original_world(case,candidate,diagnostic)
    if 'lifecycle' not in case:return env
    spec=case['lifecycle'];cfg=c.read('configs/exp112_lifecycle.json')
    path=Path(spec.get('plan_file',ROOT/f"plans/v2/{spec['plan_seed']}.json"))
    if path.exists():
        plan=UserPlan.load(path)
        assert plan.config==cfg and plan.seed==spec['plan_seed'] and plan.mode==spec['mode']
        assert (plan.regions==env.w.regions).all()
    else:
        assert 'plan_file' not in spec,'Explicit user plan file missing'
        plan=UserPlan.generate(cfg,spec['plan_seed'],spec['mode'],env.w.regions);plan.save(path)
    receipt=ROOT/f"plan_identities/v2/{spec['plan_seed']}.json"
    ident=dict(file=str(path),sha256=c.sha(path),identity=plan.identity)
    if receipt.exists():assert c.read(receipt)==ident,'Registered plan changed'
    else:c.write(receipt,ident)
    env.w=LifecycleDemandWorld(env.w,plan,spec['offset'])
    return env

def random_learners(seed,scales=None,mode='current_version'):
    L=original_random(seed,scales,mode)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(key(seed,'D'));L.d=PlannedPlacementPolicy()
    L.dopt=torch.optim.Adam(L.d.parameters(),lr=L.cfg.d_lr)
    L.t=PlannedTiming(key(seed,'T'),key(seed,'sampling'),key(seed,'behavior'),'B',L.t.scales,sampling_mode=mode)
    assert not any(o.state for o in (L.dopt,L.gopt,L.s.optimizer,L.t.optimizer))
    return L

def validation_stop(m,reference):
    import numpy as np
    return dict(nonfinite=any(m[k] is None or not np.isfinite(m[k]) for k in ('task_e2e','task_penalized','total','reward_sum')))

class Engine(BaseEngine):
    def __init__(self,root,p,budget_root=None):super().__init__(root,p,budget_root or ROOT)
    def save(self,L,name,**meta):
        revision=ROOT/'evaluation_repair/revision.json'
        if revision.exists():meta['execution_revision']=c.sha(revision)
        revision=ROOT/'checkpoint_repair/revision.json'
        if revision.exists():meta['checkpoint_io_revision']=c.sha(revision)
        revision=ROOT/'training_safety_revision/revision.json'
        if revision.exists():meta['training_safety_revision']=c.sha(revision)
        durable_publish(self.root/f'models/{name}.pt',dict(identity=c.r.fp(self.plan),seed=L.seed,state=L.state(),**meta))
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
        z['user_trace_hash']=c.r.fp([[a[0],a[3],a[2],a[1]] for a in arr])
        revision=ROOT/'evaluation_repair/revision.json'
        if revision.exists():z['execution_revision']=c.sha(revision)
        c.write(self.root/f'episodes/{name}.json',z)
        light=c.read(self.root/f'compact/{name}.json');light['user_trace_hash']=z['user_trace_hash']
        if revision.exists():light['execution_revision']=z['execution_revision']
        for r,full in zip(light['rows'],rows):
            r.pop('arriving_users',None)
            for k in ('true_completed','true_completed_sum','cpu_utilization_mean','cpu_utilization_max'):
                if k in full:r[k]=full[k]
        c.write(self.root/f'compact/{name}.json',light)
        return z
    def ds_episode(self,L,case,name,engineering=False):
        z=super().ds_episode(L,case,name,engineering);self.annotate(z,name)
        self.pending(L,name);return z
    def long_episode(self,L,case,name,train=False,policy=None,stop_after=None,engineering=False):
        original_check=old.persistent_failure
        if train:
            from scripts.exp112_training_safety import persistent_failure
            old.persistent_failure=persistent_failure
        try:return self._long_episode(L,case,name,train,policy,stop_after,engineering)
        finally:old.persistent_failure=original_check
    def _long_episode(self,L,case,name,train=False,policy=None,stop_after=None,engineering=False):
        cached=self.cached(name)
        if cached is not None:
            assert cached['case']==case and cached['train']==train and cached['policy']==policy
            assert cached['ds_version']==__import__('edge_joint.constrained_timing',fromlist=['fingerprint']).fingerprint(old.version(L,self.plan))
            assert cached['T_initial']==physical.timing.ahash(L.t)
            enforce_result_safety(cached,train)
            return cached
        active=self.root/'states/current.json'
        if train and not (self.root/f'episodes/{name}.json').exists() and active.exists() and c.read(active)['job']==name:
            rng=old.random_state()
            try:
                restored=physical.load_state(self.root/'states/current.pkl',self.plan)
                assert_no_uncommitted_work(restored,self.broot)
            finally:old.restore_random(rng)
        z=super().long_episode(L,case,name,train,policy,stop_after,engineering)
        self.annotate(z,name)
        if train:self.pending(self.resumed_learners,name)
        enforce_result_safety(z,train)
        return z


def enforce_result_safety(z,train):
    import math
    for r in z['rows']:
        for k in ('reward_raw','conservation_error','capacity_error'):
            if not math.isfinite(r[k]):raise SafetyStop(f"{z['run']}: nonfinite_{k}")
    for k in ('task_e2e','task_penalized','total','reward_sum'):
        if z['metrics'][k] is None or not math.isfinite(z['metrics'][k]):
            raise SafetyStop(f"{z['run']}: nonfinite_{k}")
    fail=old.persistent_failure(z['rows'])
    if fail and train:raise SafetyStop(f"{z['run']}: {fail}")

def install():
    c.r.world=world;old.random_learners=random_learners;physical.save_state=save_state_with_ledger
    physical.atomic=durable_atomic

install()
