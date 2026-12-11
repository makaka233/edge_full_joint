"""Direct regression against exact, Git-blob verified original P7 source.

Original modules: makaka233/edge_full_joint@733dbbc77d8e392e33808456efd1ed0297ab64df
This test does not use a rewritten expression as its DDQN oracle.
"""
from __future__ import annotations
from edge_joint.native7200.paths import PROJECT, PACKAGE, NATIVE, FIXTURES, CONFIG as CONFIG_DIR, TESTS, RESULTS
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace, MethodType
import copy
import subprocess
import sys

import numpy as np
import torch
from torch.nn import functional as F
import pytest

HERE=FIXTURES
ROOT=PROJECT
from edge_s.native7200 import StrictS
from source_reference.agents import SchedulingAgent as OriginalSchedulingAgent
import ast

# Load the actual source function unmodified, without importing the entire
# legacy package (whose unrelated physical-world dependencies are absent).
source_ast=ast.parse((HERE/'source_reference'/'edge_s_agent.py').read_text())
fn=next(x for x in source_ast.body if isinstance(x,ast.FunctionDef) and x.name=='resource_advantage')
source_namespace={'torch':torch}
exec(compile(ast.Module(body=[fn],type_ignores=[]),'edge_s_agent.py','exec'),source_namespace)
source_resource_advantage=source_namespace['resource_advantage']

SOURCE_EXPECTED={
  'agents.py':'15c8196179a91d0de55fd63ed094f45af9bd6bac',
  'replay.py':'10a7378226ba84db981db82698968cd3aad0d660',
  'edge_s_agent.py':'9d67ec6032fd23613a0c58231e778ca91e604b4b',
}

def test_reference_is_git_blob_identical_to_official_p9():
    for fn,expected in SOURCE_EXPECTED.items():
        path=HERE/'source_reference'/fn
        result=subprocess.check_output(['git','hash-object',str(path)],text=True).strip()
        assert result==expected,(fn,result,expected)


def _source_agent_from_local(local):
    cfg=SimpleNamespace(device='cpu',hidden=64,s_next_context=True,
        s_competition_context=True,s_structured_context=False,
        s_local_auxiliary=False,learning_rate=3.e-4,gamma_s=.99,tau=.01)
    with torch.random.fork_rng(devices=[]):
        ref=OriginalSchedulingAgent(cfg)
    # Source edge_s/agent.py: same original SchedulingAgent, with team_q
    # augmented by its original resource_advantage. Not a rewritten update.
    def original_plus_resource_q(self,x,target=False):
        return OriginalSchedulingAgent.team_q(self,x,target)+source_resource_advantage(x,1.)
    ref.team_q=MethodType(original_plus_resource_q,ref)
    ref.online.load_state_dict(copy.deepcopy(local.online.state_dict()),strict=True)
    ref.target.load_state_dict(copy.deepcopy(local.target.state_dict()),strict=True)
    ref.optimizer.load_state_dict(copy.deepcopy(local.optimizer.state_dict()))
    return ref


def _case_rows(seed):
    rng=np.random.default_rng(seed)
    rows=[]
    for k in range(112):
        obs=rng.uniform(.01,.4,(32,24)).astype('float32')
        nxt=rng.uniform(.01,.4,(32,24)).astype('float32')
        legal=(rng.uniform(size=32)<.45)
        next_legal=(rng.uniform(size=32)<.5)
        legal[0]=next_legal[0]=True
        obs[:,7]=legal.astype('float32')
        nxt[:,7]=next_legal.astype('float32')
        rows.append(dict(obs=obs,next_obs=nxt,mask=legal,next_mask=next_legal,
            action=int(rng.choice(np.flatnonzero(legal))),
            reward=float(np.float32(rng.uniform(-12.,0.))),terminal=bool(k%11==0),
            stage=k%28,owner=k+920000,policy_version=0,dispatch_period=0,timed_out=bool(k%11==0)))
    return rows


@pytest.mark.parametrize('seed', [13,14])
def test_source_p7_real_class_one_optimizer_step_matches_native_adapter(seed):
    """Compare exact original update incl all grads, Adam states & Polyak target."""
    torch.set_num_threads(1)
    local=StrictS(seed)
    reference=_source_agent_from_local(local)
    rows=_case_rows(seed)
    state=copy.deepcopy(local.rng.bit_generator.state)
    rng=np.random.default_rng();rng.bit_generator.state=state
    indices=rng.integers(len(rows),size=local.batch)
    batch=[SimpleNamespace(obs=rows[int(i)]['obs'],next_obs=rows[int(i)]['next_obs'],
        next_mask=rows[int(i)]['next_mask'],action=rows[int(i)]['action'],
        reward=rows[int(i)]['reward'],terminated=rows[int(i)]['terminal']) for i in indices]
    class Fixture:
        time=7200.
        def stage_counters(self):return dict(observed=len(rows),terminal=sum(int(r['terminal']) for r in rows),timed_out=sum(int(r['timed_out']) for r in rows))
        def drain_samples24(self):return rows,dict(pending_stages=0)
    native_report=local.advance_macro(Fixture(),0)
    original_report=reference.update(batch)
    assert native_report['S_updates']==1
    assert abs(native_report['S_version']-1)==0
    assert abs(native_report['total_S_updates']-1)==0
    assert local.updates==reference.updates==1
    assert np.isclose(native_report['period'],0)
    native_logits=local.team_q(torch.as_tensor(np.stack([x['obs'] for x in rows[:3]])))
    reference_logits=reference.team_q(torch.as_tensor(np.stack([x['obs'] for x in rows[:3]])))
    assert torch.allclose(native_logits,reference_logits,atol=2e-7,rtol=0)
    for (name,a),(name2,b) in zip(local.online.named_parameters(),reference.online.named_parameters()):
        assert name==name2
        assert torch.allclose(a,b,atol=2e-7,rtol=0),(name,'weight',float((a-b).abs().max()))
        assert torch.allclose(a.grad,b.grad,atol=2e-7,rtol=0),(name,'gradient',float((a.grad-b.grad).abs().max()))
    for (name,a),(name2,b) in zip(local.target.named_parameters(),reference.target.named_parameters()):
        assert name==name2
        assert torch.allclose(a,b,atol=2e-7,rtol=0),(name,'target',float((a-b).abs().max()))
    for p1,p2 in zip(local.optimizer.state.values(),reference.optimizer.state.values()):
        for k,v in p1.items():
            vv=p2[k]
            if isinstance(v,torch.Tensor):
                assert torch.allclose(v,vv,atol=2e-7,rtol=0),(k,float((v-vv).abs().max()))
            else:assert v==vv
