"""V5 control clock, stale sample rejection and continuous optimizer replay."""
from copy import deepcopy
import json

import pytest
import torch

from edge_d.graph_action import Proposal
from edge_joint.native7200.validation.urban_value import city_profile, cold
from edge_joint.native7200.validation.urban_value_step import assert_equal
from edge_joint.native7200.validation.urban_v3_step import candidate
from edge_joint.native7200.validation.urban_v4 import latent
from edge_joint.native7200.validation.urban_v4_step import step as original
from edge_joint.native7200.validation.urban_v5_control import step


REWARDS = [-1., -2., -6., -1., -4., -6., -5., -7.]


@pytest.fixture
def state():
    torch.set_num_threads(1)
    return cold(city_profile()['hardware'])


@torch.no_grad()
def samples(learner, state, version):
    model, _, scale = learner
    mean = model.scores(state).double() - scale.offset
    draws = tuple(range(870000 + version*8, 870008 + version*8))
    return draws, [Proposal(None, mean, *latent(mean, scale.sigma, k)) for k in draws]


def test_control_matches_first_update_and_restored_moments(state):
    learner = candidate(15, state)
    replica = candidate(15, state)
    for version in range(8):
        keys, actions = samples(learner, state, version)
        rewards = REWARDS if version != 1 else [-1.] * 8
        record = step(learner, state, keys, actions, rewards, version)
        json.dumps(record, allow_nan=False)
        if version == 0:
            assert record == original(replica, state, 'low', keys, actions, rewards)
        else:
            assert record == step(replica, state, keys, actions, rewards, version)
            if version == 1:
                assert record['raw_gradient_norm'] == 0.
                assert record['parameter_step_norm'] > 0  # Carried Adam momentum.
        assert record['sigma'] == learner[2].sigma
        assert all(v['step'].item() == version+1 for v in learner[1].state.values())
        for i in range(2):
            assert_equal(learner[i].state_dict(), replica[i].state_dict())
        if version == 3:
            replica = candidate(15, state)
            for i in range(2):
                replica[i].load_state_dict(deepcopy(learner[i].state_dict()))


def test_control_rejects_invalid_clock_and_stale_actions(state):
    learner = candidate(16, state)
    keys, actions = samples(learner, state, 0)
    for wrong in (1, -1, 8, False):
        with pytest.raises(ValueError):
            step(learner, state, keys, actions, REWARDS, wrong)
    step(learner, state, keys, actions, REWARDS, 0)
    with pytest.raises(ValueError, match='density'):
        step(learner, state, keys, actions, REWARDS, 1)
    keys, actions = samples(learner, state, 1)
    with pytest.raises(ValueError, match='fresh'):
        step(learner, state, keys, actions, REWARDS, 0)
    next(iter(learner[1].state.values()))['step'].zero_()
    with pytest.raises(ValueError, match='clock'):
        step(learner, state, keys, actions, REWARDS, 1)
