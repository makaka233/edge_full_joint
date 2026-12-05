"""JSON roundtrip of actual R2 macro schema using read-only archived graphs."""
from copy import deepcopy
import gzip
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from edge_joint.causal_value import CausalRewardHistory,CONTEXT_KEY,context_values
from edge_joint.core_value import R2Value
from scripts.exp125r1_value_replay import tensor_state as old_tensor_state
from scripts.exp125r2_history import tensor_state,transition,rows_from


def fixture():
    path=Path('runs/results/EXP124/macro_experience/train.C.20320111.jsonl.gz')
    if not path.exists():pytest.skip('Protected history unavailable')
    with gzip.open(path,'rt',encoding='utf8') as stream:row=json.loads(next(stream))
    history=CausalRewardHistory();before=history.contextualize(old_tensor_state(row['before']))
    history.observe_reward(row['rho'],row['world'],row['period'])
    after=history.contextualize(old_tensor_state(row['after']))
    # This schema fixture is not a newly executed physical transition.
    result=dict(before=before,after=after,candidate=row['candidate'],T_action=row['T_action'],
        rho=row['rho'],world=row['world'],period=row['period'],global_gs=row['global_gs'],
        versions=[row['D_version'],row['S_version'],row['T_version']],terminal=False,
        latent=[.1,.2],logp=-1.25,factual_return=123456.)
    encoded=json.dumps(result,default=lambda value:value.tolist() if isinstance(value,(torch.Tensor,np.ndarray)) else value)
    return history,before,after,json.loads(encoded),encoded


def test_R2_context_JSON_roundtrip_preserves_frozen_history_and_prediction(tmp_path):
    torch.set_num_threads(1)
    history,before,after,row,encoded=fixture()
    path=tmp_path/'schema.jsonl.gz'
    with gzip.open(path,'wt',encoding='utf8') as stream:stream.write(encoded+'\n')
    got=transition(next(rows_from(path)))
    assert got['state'][CONTEXT_KEY]==before[CONTEXT_KEY]
    assert got['after'][CONTEXT_KEY]==after[CONTEXT_KEY]
    assert not isinstance(got['state'][CONTEXT_KEY],torch.Tensor)
    assert got['versions']==row['versions'] and got['logp']==row['logp']
    assert got['behavior_probability'] is None and not got['behavior_probability_available']
    assert 'factual_return' not in got
    history.observe_reward(-8.,row['world'],2)
    assert history.contextualize(got['state'])[CONTEXT_KEY]['history_count']==0
    assert history.contextualize(got['after'])[CONTEXT_KEY]['history_count']==1
    learner=R2Value(7129);learner.history=history
    assert learner.value(got['state'])==learner.value(before)
    np.testing.assert_array_equal(learner.q_values(got['state'],got['candidate']),learner.q_values(before,got['candidate']))
    assert context_values(got['after'])==context_values(after)
    row['before'][CONTEXT_KEY]['history_mean']=99.
    assert got['state'][CONTEXT_KEY]['history_mean']==0.  # no shared dictionary


def test_missing_or_inconsistent_context_is_rejected_without_reconstruction():
    _,_,_,row,_=fixture()
    no_context=deepcopy(row['before']);del no_context[CONTEXT_KEY]
    with pytest.raises(ValueError):tensor_state(no_context)
    row['after'][CONTEXT_KEY]['history_count']=0
    with pytest.raises(ValueError):transition(row)


def test_none_terminal_state_is_preserved():
    assert tensor_state(None) is None
