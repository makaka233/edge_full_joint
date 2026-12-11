"""Direct optimizer and credit-path parity with exact original P8 Python class.

Reference file `source_reference/p8_learning.py` matches Git blob SHA at the
frozen reference commit. The mock learner only bridges model method names; the
P8 implementation itself is imported intact, not transcribed algebra.
"""
from __future__ import annotations
from edge_joint.native7200.paths import PROJECT, PACKAGE, NATIVE, FIXTURES, CONFIG as CONFIG_DIR, TESTS, RESULTS
from pathlib import Path
from types import SimpleNamespace
import copy,hashlib,subprocess,sys
import numpy as np
import pytest
import torch
from torch import nn

ROOT=PROJECT
HERE=FIXTURES
from edge_joint.native7200.timing import StrictP8, DSample
from source_reference.p8_learning import OnlineDTCredit,DeploymentExperience,TimingExperience

EXPECTED='64f7209d45dc162057b592b30498c513ffa0e765'

class RefActor(nn.Module):
    def __init__(self,online):
        super().__init__();self.online=online
        self.features=lambda unused_env: None
    def mean_from_features(self,features):
        return self.online(features)


def make_pair(seed):
    current=StrictP8(seed)
    ref_d=RefActor(copy.deepcopy(current.d))
    ref_t=SimpleNamespace(online=copy.deepcopy(current.t),target=copy.deepcopy(current.t_target),updates=0)
    ref_t.optimizer=torch.optim.Adam(ref_t.online.parameters(),lr=3e-4)
    ref_dopt=torch.optim.Adam(ref_d.parameters(),lr=3e-3)
    learners=SimpleNamespace(cfg=SimpleNamespace(d_actor='direct-matrix',sigma=.5),
        d=ref_d,t=ref_t,dopt=ref_dopt)
    source=OnlineDTCredit(learners,seed=seed,sigma=.5)
    return current,source


def compare_optimizers(a,b,*,atol=1e-7):
    oa,ob=a.state_dict(),b.state_dict()
    assert len(oa['param_groups'])==len(ob['param_groups'])
    assert len(oa['state'])==len(ob['state'])
    for sa,sb in zip(oa['state'].values(),ob['state'].values()):
        assert sa.keys()==sb.keys()
        for k,va in sa.items():
            vb=sb[k]
            if isinstance(va,torch.Tensor):
                assert torch.allclose(va,vb,rtol=0,atol=atol),(k,(va-vb).abs().max().item())
            else:assert va==vb


def compare_models(a,b,*,atol=1e-7):
    for (key,pa),(k2,pb) in zip(a.named_parameters(),b.named_parameters()):
        assert key==k2,(key,k2)
        assert torch.allclose(pa,pb,rtol=0,atol=atol),(key,'parameter',(pa-pb).abs().max().item())
        if pa.grad is not None or pb.grad is not None:
            assert pa.grad is not None and pb.grad is not None
            assert torch.allclose(pa.grad,pb.grad,rtol=0,atol=atol),(key,'gradient',(pa.grad-pb.grad).abs().max().item())


def test_reference_exact_git_blob():
    actual=subprocess.check_output(['git','hash-object',str(HERE/'source_reference'/'p8_learning.py')],text=True).strip()
    assert actual==EXPECTED


@pytest.mark.parametrize('seed',[13,14])
def test_source_p8_actual_class_t_optimizer_gradient_and_adam(seed):
    torch.set_num_threads(1)
    live,source=make_pair(seed)
    rng=np.random.default_rng(seed+7000)
    for p in range(1,44):
        observation=tuple(rng.normal(0,.25,74).astype(np.float32).tolist())
        next_observation=tuple(rng.normal(0,.25,74).astype(np.float32).tolist())
        action=p%2;reward=float(np.float32(-3.5+(p%7)*.1));terminal=(p==167)
        live.t_replay.append((observation,action,reward,next_observation,terminal))
        source.t_replay.append(TimingExperience(p,observation,action,reward,next_observation,terminal))
    original=source._update_t()
    adapted=live._update_t()
    assert adapted is not None and original is not None
    assert live.t_updates==source.t_gradients==1
    assert np.isclose(adapted['loss'],original['loss'],atol=1e-7)
    assert np.isclose(adapted['grad_norm'],original['grad_norm'],atol=1e-7)
    compare_models(live.t,source.L.t.online)
    compare_models(live.t_target,source.L.t.target)
    compare_optimizers(live.topt,source.L.t.optimizer)


@pytest.mark.parametrize('seed',[13,14])
def test_source_p8_actual_class_d_executed_credit_gradient_and_adam(seed):
    torch.set_num_threads(1)
    live,source=make_pair(seed)
    rng=np.random.default_rng(seed+9000)
    for p in range(1,9):
        reward=float(np.float32(-3.2-.22*p))
        live.rewards[p]=source.rewards[p]=reward
        # Some D proposals were KEEP; they cannot enter actual execution credit.
        if p in (2,5,8):continue
        features=torch.as_tensor(rng.uniform(-.2,.2,(28,32,39)).astype('float32'))
        with torch.no_grad():
            mean=live.d(features)
            latent=mean+live.sigma*torch.randn(mean.shape,generator=live.torch_rng)
            log_prob=torch.distributions.Normal(mean,live.sigma).log_prob(latent).sum()
        sample=DSample(p,features,latent,float(log_prob),f'candidate-{p}')
        live.proposals[p]=sample
        source.d_proposals[p]=DeploymentExperience(p,features,latent,float(log_prob),f'candidate-{p}')
    source_report=source._update_d_block(0,8)
    live_report=live._update_d_block(0,8)
    assert live.d_updates==source.d_gradients==1
    assert live_report['used']==source_report['used_executed_candidates']==5
    assert np.isclose(live_report['loss'],source_report['loss'],atol=1e-6)
    assert np.isclose(live_report['grad_norm'],source_report['gradient_norm'],atol=1e-6)
    assert np.isclose(live.d_baseline,source.d_baseline)
    compare_models(live.d,source.L.d.online,atol=1e-6)
    compare_optimizers(live.dopt,source.L.dopt,atol=1e-6)
    assert source.d_last_closed_block==live.d_last_closed_block==0


def test_source_p8_actual_class_transitions_168_terminal_timing():
    live,source=make_pair(13)
    zeros=tuple([0.]*74)
    ones=tuple([1.]*74)
    for p in (166,167,168):
        source.executions[p]=(zeros,p%2)
        live.executions[p]=(zeros,p%2)
        source.rewards[p]=live.rewards[p]=-3.-p*.001
    source.successors[166]=live.successors[166]=ones
    source.successors[168]=live.successors[168]=zeros
    assert source._admit_t_transitions(168)==live._admit_t(168)==[166,167,168]
    assert [(e.period,e.action,e.reward_raw,e.terminal) for e in source.t_replay]==[
        (p,live.t_replay[i][1],live.t_replay[i][2],live.t_replay[i][4]) for i,p in enumerate([166,167,168])]
    assert [x.terminal for x in source.t_replay]==[False,True,False]
