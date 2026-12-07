"""A timing transplant preserves the live simulation's learner state outside T."""
from copy import deepcopy

import pytest
import torch

from edge_joint import matched_service as native
from edge_joint.timing_handover import checkpoint_sha256, protected_learner_digest, transplant_timing
from edge_joint.timing_prior import attach_timing_prior
from edge_joint.versioned_timing import VersionedTransition


def make_checkpoint(tmp_path):
    scales=dict(C0=2.,P0=5.,A0=1.,b0=-2/167,bA=-1/167,mean_cost_C0=1/167,mean_P_P0=1/167,source_steps=32)
    learner=native.Learners(20261114,scales=scales)
    learner.steps=64
    agent=learner.t
    attach_timing_prior(agent)
    h=learner.hashes()
    v=agent.bind(dict(D=h['D'],S=h['S_online'],proposal='mean except period 4 of each block samples native Gaussian',policy='paired-v1'))
    original=deepcopy(agent.state())
    obs=[0.]*74
    agent.add([VersionedTransition(obs,1,obs,False,2,166,.1,1.,2,0.,'dedicated','factual',0.,0.,1,ds_version=v)])
    agent.act(obs,1.)
    agent.update()
    agent.decisions+=1
    agent.factual_clock+=1
    agent.block_sync()
    payload=dict(kind='timing_specialist',arm='timing_only',seed=learner.seed,source_training_gs=96,extra_T_gs=168,
                 checkpoint_gs=264,stopped=False,scales=scales,state=deepcopy(learner.state()))
    source=tmp_path/'source.pt'
    torch.save(payload,source)
    agent.restore(original)
    return learner,source,payload


def test_only_complete_timing_state_is_transplanted(tmp_path):
    learner,path,payload=make_checkpoint(tmp_path)
    old=learner.t
    protected=protected_learner_digest(learner)
    audit=transplant_timing(learner,path,checkpoint_sha256(path))
    assert learner.t is not old
    assert audit['before_counts']['T']==0 and audit['after_counts']['T']==1
    assert audit['after_counts']['T_replay']==len(learner.t.eligible())==1
    assert protected_learner_digest(learner)==protected==audit['protected_ds_state_sha256']
    assert native.digest(learner.t.state())==native.digest(payload['state']['t'])
    assert audit['before_timing_state_sha256']!=audit['after_timing_state_sha256']


@pytest.mark.parametrize("corruption",["seed","D/S","prior","source_sha"])
def test_rejects_cross_model_transfer_before_installing(tmp_path,corruption):
    learner,path,payload=make_checkpoint(tmp_path)
    if corruption=='seed':payload['seed']+=1
    if corruption=='D/S':payload['state']['hashes']['baseline']='another baseline'
    if corruption=='prior':payload['state']['t']['meta']['timing_prior_spec']['P0']*=2
    torch.save(payload,path)
    digest=checkpoint_sha256(path) if corruption!='source_sha' else 'wrong'
    before=native.digest(learner.state())
    with pytest.raises(ValueError):
        transplant_timing(learner,path,digest)
    assert native.digest(learner.state())==before
