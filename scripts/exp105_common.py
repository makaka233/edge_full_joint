"""Shared orchestration of unchanged EXP093 and EXP100 learning functions."""
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
import math
import time
import torch
from scripts import exp104_run as legacy, exp100_run as timing
from edge_joint import joint_timing as joint
from edge_joint.adaptive_storage import publish, random_state, restore_random

read,write,sha,now,digest=legacy.read,legacy.write,legacy.sha,legacy.now,legacy.digest
r=legacy.r


class SafetyStop(RuntimeError): pass


def safety_metrics(m,reference=None):
    n=max(1,m['requests'])
    checks=dict(nonfinite=any(not math.isfinite(m[k]) for k in ('task_e2e','task_penalized','reward','total')),
        severe=m['severe']>0,large_censor=m['censored']>=10 and m['censored']/n>=.01,
        large_drop=m['dropped']>=10 and m['dropped']/n>=.01,
        large_terminal=m['terminal']>=10 and m['terminal']/n>=.01)
    if reference:checks['delay_gt_10pct']=any(m[k]>1.10*reference[k] for k in ('task_e2e','task_penalized'))
    return dict(stop=any(checks.values()),checks=checks)


class Engine:
    def __init__(self,root,plan,budget_root=None):
        self.root=Path(root);self.plan=plan;self.broot=Path(budget_root or root)
        for d in ('models','episodes','compact','logs','updates','prefix'): (self.root/d).mkdir(parents=True,exist_ok=True)
        self.broot.mkdir(parents=True,exist_ok=True)
    def budget(self):
        f=self.broot/'physical_budget.json'
        return read(f) if f.exists() else dict(attempted=0,completed=0,events=0,tail_attempted=0,tail_completed=0,
            D=0,baseline=0,S=0,T=0,engineering_D=0,engineering_baseline=0,engineering_S=0,engineering_T=0)
    def append(self,path,value):timing.append(path,value)
    def charge(self,p,name,period,start,tail=0,**more):
        b=self.budget()
        if start:
            if (self.broot/'PAUSE_REQUESTED').exists():raise RuntimeError('Pause requested, incomplete prefix remains charged')
            assert b['attempted']<self.plan['physical_limit'],'Registered physical limit reached'
        b['attempted' if start else 'completed']+=1;b['tail_attempted' if start else 'tail_completed']+=tail
        if not start:b['events']+=more['events']
        write(self.broot/'physical_budget.json',b)
        z=dict(at=now().isoformat(),root=str(self.root),run=name,period=period,start=start,tail=tail,**more)
        self.append(self.broot/'attempts.jsonl',z);write(self.broot/'worker_progress.json',z)
    def gradients(self,name,counts,engineering=False):
        b=self.budget();prefix='engineering_' if engineering else ''
        for k,n in counts.items():b[prefix+k]+=n
        write(self.broot/'physical_budget.json',b)
        self.append(self.broot/'gradient_attempts.jsonl',dict(run=name,root=str(self.root),engineering=engineering,counts=counts,at=now().isoformat()))
    def save(self,L,name,**meta):
        publish(self.root/f'models/{name}.pt',dict(identity=r.fp(self.plan),seed=L.seed,state=L.state(),**meta))
    def load(self,name):
        z=torch.load(self.root/f'models/{name}.pt',map_location='cpu',weights_only=False)
        assert z['identity']==r.fp(self.plan)
        L=joint.Learners(z['seed'],z['state']['t']['meta']['scales']);L.restore(z['state'])
        assert digest(L.state())==digest(z['state'])
        return L,z
    def cached(self,name):
        f=self.root/f'episodes/{name}.json'
        if f.exists():
            z=read(f);assert z.get('protocol',z.get('source_protocol'))==r.fp(self.plan);return z
    @contextmanager
    def ds_io(self):
        saved=(legacy.ROOT,legacy.charge,legacy.record_grad)
        legacy.ROOT=self.root;legacy.charge=self.charge;legacy.record_grad=self.gradients
        try:yield
        finally:legacy.ROOT,legacy.charge,legacy.record_grad=saved
    def ds_episode(self,L,c,name,engineering=False):
        with self.ds_io():return legacy.train_ds_episode(self.plan,L,c,name,engineering)
    def long_episode(self,L,c,name,train=False,policy=None,stop_after=None,engineering=False):
        if not train and self.cached(name):return self.cached(name)
        before=digest(L.state());ds_before=digest(legacy.ds_state(L));rng=random_state();u=L.t.updates
        saved=(timing.ROOT,timing.charge,timing.gradients,timing.append)
        def append_checked(path,value):
            saved[3](path,value)
            if train and not engineering and 'previous_scored' in value:
                row=value['previous_scored'];n=max(1,row['requests'])
                bad=(not math.isfinite(row['reward_raw']) or row['reward_raw']<=-20 or
                     row['censored']>=10 and row['censored']/n>=.01 or
                     row['drops']>=10 and row['drops']/n>=.01)
                if bad:
                    write(self.broot/'safety_stop.json',dict(run=name,period=row['period'],row=row,rule='settled cohort severe/nonfinite/large censor or drop'))
                    raise SafetyStop('Settled cohort safety condition; unfinished physical state not relabeled terminal')
        def grads(p,a,count,run,period,engineering=False):
            for _ in range(count):
                log=a.update();self.gradients(run,dict(T=1),engineering)
                saved[3](self.root/f'updates/{run}.jsonl',dict(period=period,**log))
        # self.append must bypass the temporarily installed timing.append.
        original_append=self.append;self.append=saved[3]
        timing.ROOT=self.root;timing.charge=self.charge;timing.gradients=grads;timing.append=append_checked
        try:
            z=timing.run_episode(self.plan,c,L.t,(replace(L.cfg,freeze_ds=True),L.d,L.s,L.gate),train,name,policy,stop_after)
        finally:
            timing.ROOT,timing.charge,timing.gradients,timing.append=saved;self.append=original_append
            restore_random(rng)
        assert digest(legacy.ds_state(L))==ds_before,'Frozen D/S state changed'
        if not train:assert digest(L.state())==before,'Evaluation altered training state'
        z.update(full_DS_frozen=True,evaluation_state_preserved=not train,new_T_updates=L.t.updates-u,
                 protocol=r.fp(self.plan),stopped_sampling_not_terminal=stop_after is not None)
        if stop_after:
            write(self.root/f'{name}.json',z)
        else:
            write(self.root/f'episodes/{name}.json',z)
            light=read(self.root/f'compact/{name}.json')
            light.update(full_DS_frozen=True,evaluation_state_preserved=not train,new_T_updates=L.t.updates-u,protocol=r.fp(self.plan))
            write(self.root/f'compact/{name}.json',light)
        return z


def scales_from_training(root):
    root=Path(root);C=P=A=0.;n=0;sources={}
    for f in sorted((root/'episodes').glob('DS.base.*.json')):
        z=read(f)
        for row in z['rows']:
            n+=1;C+=row['holding_cost']+row['switch_cost'];P+=sum(row['penalized_delays']);A-=row['reward_raw']
        sources[str(f)]=sha(f)
    assert n>0 and min(C,P,A)>0
    return dict(C0=C/n*168,P0=P/n*168,A0=A/n*168,bA=-1/167,
        mean_cost_C0=1/167,mean_P_P0=1/167,b0=-2/167,source_steps=n,source='this seed DS base training only',source_hashes=sources)


def seal_scales(L,scales):
    assert L.t.updates==0 and not len(L.t.replay) and not L.t.optimizer.state
    h=L.hashes();L.t.scales=scales
    assert L.hashes()==h


def summarize_evaluation(results):
    ms=[z['metrics'] for z in results];n=sum(m['requests'] for m in ms);completed=sum(m['completed'] for m in ms)
    return dict(requests=n,completed=completed,task_e2e=sum(m['task_completed_sum'] for m in ms)/completed,
        task_penalized=sum(m['penalized_sum'] for m in ms)/n,
        **{k:sum(m[k] for m in ms) for k in ('reward_sum','changes','switch','holding','initial','total','censored','dropped','terminal','severe')})


def acceptance(m,ref):
    checks={k:m[k]<=1.01*ref[k] for k in ('task_e2e','task_penalized')}
    checks['reliability']=all(m[k]<=ref[k] for k in ('censored','dropped','terminal','severe')) and m['completed']/m['requests']>=ref['completed']/ref['requests']
    checks.update(changes=m['changes']<ref['changes'],switch=m['switch']<ref['switch'],total=m['total']<=ref['total'])
    return dict(passed=all(checks.values()),checks=checks,delay_pct=100*(m['task_e2e']/ref['task_e2e']-1),total_pct=100*(m['total']/ref['total']-1))
