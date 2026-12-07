"""Check physical-runner successor identity and update order with inexpensive clock fixtures."""
import json
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from edge_joint import paired_runner as run


@dataclass
class Config:
    freeze_ds: bool = False


class Timing:
    def __init__(self):
        self.decisions = self.factual_clock = 0
        self.replay = []
        self.observed = {}

    def bind(self, version):
        self.current_version = version['D']

    def add(self, batch):
        self.replay.extend(batch)

    def act(self, obs, eps):
        self.observed[int(obs[0])] = list(obs)
        return 0, [1., 0.], False

    def epsilon(self):
        return .1


@pytest.mark.parametrize("stop_at,shadow,transfer,priority,train_periods", [
    (None,0,False,False,168), (9,0,False,False,168), (None,32,False,False,168),
    (None,32,True,False,168), (None,32,False,True,168), (None,0,False,True,152)])
def test_runner_uses_the_actual_next_candidate_and_ds_version(
        tmp_path,monkeypatch,stop_at,shadow,transfer,priority,train_periods):
    actor = SimpleNamespace(version=0)
    learner = SimpleNamespace(d=actor,s=SimpleNamespace(actions=0),gate=None,cfg=Config(),t=Timing(),steps=0,episodes=0,seed=17)
    learner.hashes = lambda: {k:str(actor.version) for k in ('D','S_online','S_target','baseline')}
    learner.steps=64 if shadow else 0
    learner.state=lambda: {'test_stub':True}
    learner.t.scales={}
    if priority:
        learner.t.system_credit={'mode':'risk','delay_weight':10.}
        monkeypatch.setattr(run,'pair_priority',lambda x: 'capacity_crossing' if x[0]%16==1 or (x[0]==153 and train_periods==152) else None)
    admitted=[]
    learner.sreplay=SimpleNamespace(add=admitted.extend)
    learner.counts = lambda: dict(D=actor.version,T_replay=len(learner.t.replay),steps=learner.steps,
                                  baseline=actor.version,S=actor.version,S_replay=len(admitted))
    handovers=[];d_aux=[];actual=[]
    monkeypatch.setattr(run,'publish',lambda p, ckpt: handovers.append((p,ckpt)))
    pair_calls = []
    writer = lambda path, data: path.write_text(json.dumps(data))

    def prepare(period, sampled):
        return {'x':[period,actor.version,int(sampled)]+[0.]*70,
                'audit':{'deployment_age_seconds':0.,'command_age_seconds':0.}}

    def pair(L, env, sim, ctx, period, case, rng, hold):
        pair_calls.append(period)
        return dict(features=[], latent=[], prepared=prepare(period, True), old_matrix='old',
                    proposed_matrix='sample', physical_gs=4, first_cost=torch.zeros(2),
                    first_released_p=torch.zeros(2),first_released_n=torch.ones(2),
                    arms=[{'reward_sum':0.},{'reward_sum':1.}])

    def step(env, sim, ctx, p, case, model, prepared, action, **kwargs):
        actual.append(action)
        assert bool(kwargs.get('external_collection')) == (p <= train_periods)
        sim = SimpleNamespace(now=24*p+8*(p==168),transitions=[p],active_requests=0)
        row=dict(period=p,end=24*p,reward_raw=-1.,holding_cost=0.,switch_cost=0.,delay_cost=0.,penalized_delays=[],
                 requests=0,score_deadline=24*p+8,terminated=kwargs["finalize"],censored=0,drops=0)
        return sim,row,[]

    def ds(L,*args):
        actor.version += 1
        L.episodes += 1
        L.steps += 8
        return {'rows':[], 'changes':{}}

    def update_block(L, pair, fresh, **kwargs):
        tr=L.t.replay[-1]
        assert pair['ds_version']==tr.ds_version
        assert actor.version==max(0,(tr.period-shadow)//8)
        assert tr.ds_version==str(max(0,actor.version-1))
        if tr.period<168:
            assert tr.next_obs[1]==actor.version
        return []

    monkeypatch.setattr(run.native,'world',lambda *args: SimpleNamespace(cost={'delay_weight':10.}, tail=8))
    monkeypatch.setattr(run.native,'write',writer)
    monkeypatch.setattr(run,'record_episode',lambda *a,**k: None)
    monkeypatch.setattr(run.completion,'attach_real_completions',lambda *a: [])
    monkeypatch.setattr(run.metrics,'statistics',lambda *a: {})
    monkeypatch.setattr(run.timing,'observation',lambda e,s,ctx,p,case,model: prepare(p,False))
    monkeypatch.setattr(run.timing,'step',step)
    monkeypatch.setattr(run.timing,'settle',lambda *a: None)
    monkeypatch.setattr(run,'measure_pair',pair)
    successor_samples = []
    def successor(L, env, sim, ctx, p, case, rng):
        successor_samples.append(p)
        return prepare(p, True)
    monkeypatch.setattr(run, 'sampled_successor', successor)
    monkeypatch.setattr(run,'deployment_objective',lambda *a: d_aux.append(a[1]['ds_version']))
    monkeypatch.setattr(run,'update_block',update_block)
    monkeypatch.setattr(run,'ds_episode',ds)
    monkeypatch.setattr(run,'persistent_failure',lambda rows: "test stop" if stop_at and len(rows)==stop_at-1 else None)
    transfer_calls=[]
    if transfer:
        from edge_joint import timing_handover
        def install(L,path,digest):
            assert L.steps==64 and len(actual)==32 and len(L.t.replay)==31 and not admitted
            assert L.t.replay[-1].period==32 and L.t.replay[-1].next_obs[0]==33
            transfer_calls.append(32)
            return {'timing_transferred':True}
        monkeypatch.setattr(timing_handover,'transplant_timing',install)
        monkeypatch.setattr(timing_handover,'live_handover_context',
            lambda env,sim,ctx,groups,succ,prep: (sim.now,len(groups),succ[0],prep['x'][0]))
    p,stopped,cost=run.timing_episode(learner,tmp_path,tmp_path,None,'paired',0,shadow_periods=shadow,
        timing_transfer=('registered_path','registered_sha') if transfer else None, train_periods=train_periods)
    assert transfer_calls==([32] if transfer else [])
    if transfer:
        registered=json.loads((tmp_path/'handover_t_transfer.json').read_text())
        assert registered['state_before_and_after']==[768,32,32,33]
        assert registered['first_autonomous_period']==33 and registered['checkpoint_gs']==96
    assert (p,stopped)==(stop_at or train_periods, bool(stop_at))
    if priority:
        expected=[b*8+(1 if b and b%2==0 else 7) for b in range(train_periods//8)]
        assert pair_calls == expected
    else:
        assert pair_calls==list(range(4,p+1,8))
    assert cost==4*len(pair_calls)
    proof=[json.loads(line) for line in (tmp_path/'successors.0.jsonl').read_text().splitlines()]
    if train_periods < 168 and not stopped:
        boundary = json.loads((tmp_path/'budget_boundary.json').read_text())
        assert boundary['training_gs'] == 304 and boundary['terminal_backlog'] == 0
        assert boundary['frozen_physical_windows'] == 16 and boundary['true_terminal_period'] == 168
        assert len(actual) == 168 and learner.episodes == 19 and learner.t.decisions == 151
        assert not any(tr.terminated for tr in learner.t.replay)
        assert successor_samples == [153] and learner.t.replay[-1].next_obs[2] == 1
        assert [json.loads(x)['period'] for x in (tmp_path/'post_budget.0.jsonl').read_text().splitlines()] == list(range(153,169))
        assert len((tmp_path/'timing.0.jsonl').read_text().splitlines()) == 152
        assert proof.pop()['post_budget']
    assert len(proof)==p-2
    assert sum(row['source_version']!=row['observed_version'] for row in proof)==max(0,(p-1-shadow)//8)
    assert all(row['actual_observation']==row['replay_observation'] for row in proof)
    for tr in learner.t.replay:
        if tr.terminated:
            assert tr.period==168
        else:
            np.testing.assert_array_equal(tr.next_obs,learner.t.observed[tr.period+1])
    if shadow:
        assert actual[:shadow]==[1]*shadow and actual[shadow:]==[0]*(168-shadow)
        assert all(tr.action==1 for tr in learner.t.replay if tr.period<=shadow)
        assert len(d_aux)==17 and admitted==list(range(1,33))
        assert len(handovers)==1 and handovers[0][1]['checkpoint_gs']==96
        actions=list(map(json.loads,(tmp_path/'shadow_decisions.jsonl').read_text().splitlines()))
        assert actions[0]['advisor'] is None
        assert all(r['advisor']==0 and r['executed']==1 for r in actions[1:])
        pairs=list(map(json.loads,(tmp_path/'pairs.0.jsonl').read_text().splitlines()))
        assert all(r['probability']==1. for r in pairs[:4])
        assert all(r['probability']==.05 for r in pairs[4:])
    if stopped:
        audit=json.loads((tmp_path/'stop.json').read_text())
        assert audit['pending_transition_period']==stop_at and not audit['true_terminal']
        assert learner.t.replay[-1].period==p-1
