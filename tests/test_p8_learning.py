"""P8 direct-matrix and T credit tests with real Torch optimizer steps.

These isolate online credit logic; integration with the 28-stage engine still
needs the P7 smoke and full-physical tests in a cloned repository.
"""
from types import SimpleNamespace
from copy import deepcopy
import numpy as np
import pytest
import torch

from edge_joint.physical_rebuild.p8_learning import OnlineDTCredit


class DActor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bias=torch.nn.Parameter(torch.tensor([[.2,-.1,.3],[-.2,.4,-.3]]))

    @staticmethod
    def features(env):
        return torch.zeros((env.K,env.N,39),dtype=torch.float32)

    def mean_from_features(self,base):
        return self.bias.flatten()


class Timing:
    def __init__(self):
        self.online=torch.nn.Linear(74,2)
        self.target=deepcopy(self.online)
        self.optimizer=torch.optim.Adam(self.online.parameters(),lr=.001)
        self.updates=0


def fixture(*, minbatch=2):
    d=DActor()
    t=Timing()
    L=SimpleNamespace(d=d,t=t,dopt=torch.optim.Adam(d.parameters(),lr=.01),
                      cfg=SimpleNamespace(d_actor='direct-matrix',sigma=.2))
    env=SimpleNamespace(K=2,N=3,spec=np.ones((2,2)),
                        capacity=np.full((3,2),3.))
    p=OnlineDTCredit(L,seed=81,t_batch=minbatch,t_warmup_periods=0,
                     t_update_interval=8,d_update_interval=8)
    return p,L,env


def decode(env,scores):
    values=scores.reshape(env.K,env.N)
    m=values>0
    for k in range(env.K):
        if not m[k].any(): m[k,values[k].argmax()]=True
    return m


def obs(i):
    a=np.zeros(74,dtype=np.float32)
    a[0]=i/10
    a[1]=i%3
    return a


def credit(i, action, raw=-4.):
    return dict(period=i,action=action,
                score_type='FULL_PHYSICAL_STREAMED_ARRIVAL_PERIOD',
                reward_raw=raw)


def register(p,env,i,action):
    m=p.propose(env,i,decoder=decode)
    from hashlib import sha256
    key=sha256(m.tobytes()).hexdigest()
    p.observe_decision(i,action,obs(i),key,'different_original_layout')
    return key


def test_reject_unsourced_reward_and_duplicate_release_atomically():
    p,L,env=fixture()
    register(p,env,1,'KEEP')
    invalid=credit(1,'KEEP')
    invalid['score_type']='sampled_24s'
    with pytest.raises(ValueError,match='synthetic'):
        p.settle([credit(0,'BOOTSTRAP'), invalid])
    assert p.rewards=={}
    p.settle([credit(0,'BOOTSTRAP'),credit(1,'KEEP')])
    with pytest.raises(RuntimeError,match='Duplicate'):
        p.settle([credit(1,'KEEP')])
    assert 1 in p.rewards


def test_t_waits_for_factual_successor_and_actual_reward():
    p,L,env=fixture()
    register(p,env,1,'KEEP')
    assert p.finish_period(0)['real_t_transitions']==[]
    assert p.finish_period(1)['real_t_transitions']==[]
    register(p,env,2,'KEEP')
    assert p.finish_period(2)['real_t_transitions']==[]
    p.settle([credit(1,'KEEP',-3.7)])
    assert p.finish_period(3)['real_t_transitions']==[1]
    e=p.t_replay[0]
    assert e.period==1 and not e.terminal
    assert e.reward_raw==-3.7 and e.next_observation==tuple(map(float,obs(2)))


def test_d_and_t_take_real_torch_gradient_steps_only_on_real_executions():
    p,L,env=fixture()
    d0=L.d.bias.detach().clone()
    t0=L.t.online.weight.detach().clone()
    assert p.finish_period(0)['D_updates']==[]
    for i in range(1,9):
        action='REDEPLOY' if i in (2,4,6) else 'KEEP'
        register(p,env,i,action)
        p.settle([credit(i,action,raw=-1.0-.2*i)])
        report=p.finish_period(i)
    assert p.d_gradients==1
    assert p.t_gradients==1
    assert report['D_updates'][0]['used_executed_candidates']==3
    assert not torch.equal(L.d.bias.detach(),d0)
    assert not torch.equal(L.t.online.weight.detach(),t0)
    assert len(p.t_replay)==7  # period 8 has no factual next observation yet
    register(p,env,9,'KEEP')
    p.settle([credit(9,'KEEP')])
    report=p.finish_period(9)
    assert report['real_t_transitions']==[8]
    assert p.d_gradients==1


def test_keep_never_produces_a_fake_deployment_gradient():
    p,L,env=fixture()
    d0=L.d.bias.detach().clone()
    p.finish_period(0)
    for i in range(1,9):
        register(p,env,i,'KEEP')
        assert i not in p.d_proposals
        p.settle([credit(i,'KEEP')])
        report=p.finish_period(i)
    assert p.d_gradients==0
    assert report['D_updates'][0]['used_executed_candidates']==0
    assert torch.equal(L.d.bias.detach(),d0)


def test_delayed_physical_release_blocks_d_update_until_actual_arrival():
    p,L,env=fixture()
    p.finish_period(0)
    for i in range(1,9):
        action='REDEPLOY' if i in (2,3) else 'KEEP'
        register(p,env,i,action)
        if i!=8:
            p.settle([credit(i,action)])
        report=p.finish_period(i)
    assert report['D_updates']==[]
    register(p,env,9,'KEEP')
    p.settle([credit(8,'KEEP'),credit(9,'KEEP')])
    report=p.finish_period(9)
    assert p.d_gradients==1
    assert report['D_updates'][0]['physical_block']==[1,8]


def test_end_of_168_training_horizon_is_true_terminal_without_resetting_queue():
    p,L,env=fixture()
    p.finish_period(0)
    for i in range(1,168):
        register(p,env,i,'KEEP')
        p.settle([credit(i,'KEEP')])
        p.finish_period(i)
    assert 167 in p.t_admitted
    item=next(x for x in p.t_replay if x.period==167)
    assert item.terminal is True and item.next_observation==tuple([0.]*74)
    assert p.last_physical_period==167


def test_invalid_physical_reward_cannot_credit_unexecuted_D_proposal():
    p,L,env=fixture()
    register(p,env,1,'KEEP')
    p.d_proposals[1]='corrupted'
    with pytest.raises(RuntimeError,match='KEEP proposal'):
        p.settle([credit(1,'KEEP')])


def test_redeploy_same_matrix_does_not_credit_unchanged_D():
    p,L,env=fixture()
    m=p.propose(env,1,decoder=decode)
    from hashlib import sha256
    identity=sha256(m.tobytes()).hexdigest()
    p.observe_decision(1,'REDEPLOY',obs(1),identity,identity)
    assert 1 not in p.d_proposals
    assert p.executions[1][1]==1  # T actually chose REDEPLOY


def test_stale_high_dimensional_behavior_policy_is_rejected_not_used_as_on_policy():
    p,L,env=fixture()
    p.finish_period(0)
    for i in range(1,9):
        a='REDEPLOY' if i==1 else 'KEEP'
        register(p,env,i,a)
        p.settle([credit(i,a)])
        if i==8:
            with torch.no_grad():L.d.bias.add_(100.)
        report=p.finish_period(i)
    assert p.d_gradients==0
    assert p.d_skipped_stale==1
    assert report['D_updates'][0]['stale_skipped']==[1]


def test_bounded_t_replay_and_auxiliary_credit_history_on_long_macro_clock():
    p,L,env=fixture(minbatch=2)
    p.t_replay=__import__('collections').deque(maxlen=64)
    p.finish_period(0)
    for i in range(1,620):
        register(p,env,i,'KEEP')
        p.settle([credit(i,'KEEP')])
        p.finish_period(i)
    assert len(p.t_replay)<=64
    assert len(p.executions)<=513
    assert len(p.rewards)<=513
    assert p.d_gradients==0
    assert p.t_gradients>=70


def test_t_exploration_does_not_force_redeployment_and_is_bounded():
    p,L,env=fixture()
    assert p.t_exploration(0)==pytest.approx(.20)
    assert .05 < p.t_exploration(2000) < .20
    assert p.t_exploration(999999)==pytest.approx(.05)


def test_extreme_negative_reward_is_preserved_without_clipping_or_smoothing():
    p,L,env=fixture()
    p.finish_period(0)
    register(p,env,1,'KEEP')
    p.settle([credit(1,'KEEP',raw=-1471.25)])
    p.finish_period(1)
    register(p,env,2,'KEEP')
    result=p.finish_period(2)
    assert result['real_t_transitions']==[1]
    assert p.t_replay[0].reward_raw==-1471.25
    assert p.rewards[1]==-1471.25


def test_gradients_can_run_in_explicit_enable_grad_scope_inside_legacy_no_grad_rollout():
    p,L,env=fixture()
    p.finish_period(0)
    for i in range(1,9):
        register(p,env,i,'REDEPLOY' if i==2 else 'KEEP')
        p.settle([credit(i,'REDEPLOY' if i==2 else 'KEEP')])
        if i<7:
            p.finish_period(i)
        elif i==7:
            with torch.no_grad():
                with torch.enable_grad():
                    tlog=p.finish_period(i)
        else:
            with torch.no_grad():
                with torch.enable_grad():
                    dlog=p.finish_period(i)
    assert p.d_gradients==1 and p.t_gradients==1
    assert tlog['T_update'] is not None
    assert dlog['D_updates'][0]['used_executed_candidates']==1