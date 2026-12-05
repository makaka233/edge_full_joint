"""Reuse EXP093 8-step updates and EXP100/106 continuous T physics, with provenance."""
from dataclasses import asdict,replace
from functools import partial
from pathlib import Path
import json,time
import numpy as np
import torch
from scripts import exp105_common as c,exp105_staged as staged,exp106_physics as physical
from edge_joint.versioned_timing import VersionedTiming,VersionedTransition
from edge_joint.adaptive_storage import publish,random_state,restore_random

ROOT=Path('runs/results/EXP107')


class Paused(RuntimeError):pass
class SafetyStop(RuntimeError):pass


def key(*parts):return c.r.stable_seed('EXP107-v1',*parts)


def random_learners(seed,scales=None,mode='current_version'):
    scales=scales or staged.placeholder_scales();L=c.joint.Learners(seed,scales)
    L.t=VersionedTiming(key(seed,'network'),key(seed,'sampling'),key(seed,'behavior'),'B',scales,sampling_mode=mode)
    assert all(not o.state for o in (L.dopt,L.gopt,L.s.optimizer,L.t.optimizer))
    assert len(L.sreplay)==len(L.t.replay)==L.d_updates==L.s.updates==L.t.updates==0
    return L


def version(L,p):
    h=L.hashes()
    return dict(schema='EXP107-DS-execution-v1',D=h['D'],S_online=h['S_online'],
        execution=p['DS_execution_identity'],config=asdict(replace(L.cfg,freeze_ds=True)),
        candidate='one deterministic D mean decoded with per-scenario fixed key',S_epsilon=0,
        # target is preserved/audited separately; it is not called by the scheduling policy.
        S_target_used_for_inference=False)


def persistent_failure(rows):
    settled=[r for r in rows if 'reward_raw' in r]
    if any(not np.isfinite(r['reward_raw']) for r in settled):return 'nonfinite_reward'
    for i in range(2,len(settled)):
        group=settled[i-2:i+1]
        severe=all(r['reward_raw']<=-20 for r in group)
        large=all(r['censored']>=10 and r['censored']/max(1,r['requests'])>=.01 for r in group)
        if (severe or large) and group[-1]['backlog_out']>group[0]['backlog_out']:
            return 'three_consecutive_severe_or_large_censor_with_growing_backlog'
    return None


def validation_stop(m,reference):
    return dict(nonfinite=any(not np.isfinite(m[k]) for k in ('task_e2e','task_penalized','total','reward_sum')),
        severe=m['severe']>0,large_failure=any(m[k]>=10 and m[k]/max(1,m['requests'])>=.01 for k in ('censored','dropped','terminal')),
        delay_gt10pct=any(m[k]>1.10*reference[k] for k in ('task_e2e','task_penalized')))


class Engine(c.Engine):
    def __init__(self,root,p,budget_root=ROOT):
        super().__init__(root,p,budget_root);(self.root/'states').mkdir(exist_ok=True)
        self.seed=int(self.root.name.removeprefix('seed')) if self.root.name.startswith('seed') else 20261113
    def load(self,name):
        z=torch.load(self.root/f'models/{name}.pt',map_location='cpu',weights_only=False)
        assert z['identity']==c.r.fp(self.plan)
        L=random_learners(z['seed'],z['state']['t']['meta']['scales'],self.plan['sampling_mode']);L.restore(z['state'])
        assert c.digest(L.state())==c.digest(z['state'])
        return L,z
    def charge(self,p,name,period,start,tail=0,**more):
        b=self.budget()
        if start:assert b['attempted']<p['physical_limit'],'Physical hard cap reached'
        b['attempted' if start else 'completed']+=1;b['tail_attempted' if start else 'tail_completed']+=tail
        if not start:b['events']+=more['events']
        c.write(self.broot/'physical_budget.json',b)
        z=dict(at=c.now().isoformat(),seed=self.seed,root=str(self.root),run=name,period=period,start=start,tail=tail,**more)
        self.append(self.broot/'attempts.jsonl',z);c.write(self.broot/'worker_progress.json',z)
    def pending(self,L,name):
        self.save(L,'pending',job=name,result_sha256=c.sha(self.root/f'episodes/{name}.json'),complete_job=True)
    def ds_episode(self,L,case,name,engineering=False):
        if (self.broot/'PAUSE_REQUESTED').exists():raise Paused('Safe short-episode boundary')
        z=super().ds_episode(L,case,name,engineering)
        z.update(run=name,stage='DS',seed=L.seed,true_reset=True,training_gs=(L.d_updates-1)*8,
                 S_target_frozen=False,T_version_before=L.t.current_version)
        c.write(self.root/f'episodes/{name}.json',z)
        light=c.read(self.root/f'compact/{name}.json');light.update(run=name,stage='DS',seed=L.seed,true_reset=True)
        c.write(self.root/f'compact/{name}.json',light);self.pending(L,name)
        fail=persistent_failure(z['rows'])
        self.append(self.root/'risk.jsonl',dict(run=name,kind='training',exploration=True,
            severe=z['metrics']['severe'],censored=z['metrics']['censored'],persistent=fail))
        if fail:raise SafetyStop(f'{name}: {fail}')
        return z
    def long_episode(self,L,case,name,train=False,policy=None,stop_after=None,engineering=False):
        cached=self.cached(name)
        if cached is not None:return cached
        before=c.digest(L.state());rng=random_state();desc=version(L,self.plan)
        v=c.r.fp(desc)
        # fingerprint() and project fp both use canonical JSON with identical separators.
        from edge_joint.constrained_timing import fingerprint
        v=fingerprint(desc)
        if train:
            assert isinstance(L.t,VersionedTiming)
            assert L.t.bind(desc)==v
            c.write(self.root/'DS_versions.json',L.t.versions)
        saved={k:getattr(physical,k) for k in ('ROOT','charge','record_gradient','save_state','append','Transition')}
        stop=[None];state=None
        current=self.root/'states/current.pkl'
        active=self.root/'states/current.json'
        def save(path,s,p):
            if train:
                s.update(job=name,seed=L.seed,stage='T',rng_before=rng,DS_version=v)
                saved['save_state'](current,s,p)
                c.write(active,dict(job=name,seed=L.seed,next_period=s['next_period'],protocol=c.r.fp(p)))
        def charge(run,period,start,tail=0,**more):
            if start and (stop[0] or (self.broot/'PAUSE_REQUESTED').exists()):
                save(current,state,self.plan)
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
            if train and active.exists() and c.read(active)['job']==name:
                state=physical.load_state(current,self.plan);L=state['L'];rng=state['rng_before']
                assert state['case']==case and state['DS_version']==v
                assert fingerprint(version(L,self.plan))==v
            else:state=physical.initial(self.plan,L,case)
            end=stop_after or 168
            z=physical.execute(self.plan,state,name,end,train=train,policy=policy)
            L.s.actions=state['initial_S_actions'];assert c.digest(c.legacy.ds_state(L))==state['source_DS']
            restore_random(rng)
            if not train:assert c.digest(L.state())==before,'Evaluation altered training state'
            z.update(run=name,stage='T' if train else 'evaluation',seed=L.seed,policy=policy,train=train,
                     ds_version=v,full_DS_state_frozen=True,true_reset=True)
            c.write(self.root/f'episodes/{name}.json',z)
            light=c.read(self.root/f'compact/{name}.json');light.update({k:z[k] for k in ('stage','seed','policy','train','ds_version','full_DS_state_frozen','true_reset')})
            c.write(self.root/f'compact/{name}.json',light)
            if train:self.pending(L,name)
            self.resumed_learners=L
            if stop[0]:raise SafetyStop(stop[0])
            return z
        finally:
            for k,val in saved.items():setattr(physical,k,val)
            restore_random(rng)
