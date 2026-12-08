"""Regressions for online measured S credit and deterministic continuation."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import torch

from research.S_LEARNED.joint import OutcomeScheduler
from research.S_LEARNED.ranker import FEATURE_NAMES
from scripts.exp102_run import digest_state


def test_measured_update_can_resume_after_checkpoint_and_ignores_native_scores():
    a = OutcomeScheduler(177, SimpleNamespace())
    rng = np.random.default_rng(127)
    for _ in range(8):
        cost = rng.normal(size=5)
        a.history.append((rng.normal(size=(5, len(FEATURE_NAMES))).astype('f'), cost - cost[0]))
    a.groups_measured = 8
    a.actions_measured = 40
    before = digest_state(a.online.state_dict())
    a.update_from_interventions()
    saved = deepcopy(a.state_dict())
    assert before != digest_state(saved['online'])
    assert digest_state(saved['online']) == digest_state(saved['target'])
    assert a.state_dict(include_history=False)['history'] == []

    b = OutcomeScheduler(177, SimpleNamespace())
    b.load_state_dict(saved)
    measures = rng.normal(size=(9, len(FEATURE_NAMES))).astype('f')
    obs = np.column_stack((rng.normal(size=(9, 24)).astype('f'), measures))
    mask = np.arange(9) % 2 == 0
    expected = int(np.flatnonzero(mask)[np.argmin(a.online.costs(measures[mask]))])
    assert a.scheduler(rng)(obs, mask) == expected
    obs[:, :24] = 1.e20
    assert b.scheduler(rng)(obs, mask) == expected
    with torch.no_grad():
        metrics_a = a.update_from_interventions()
        metrics_b = b.update_from_interventions()
    assert metrics_a == metrics_b and digest_state(a.state_dict()) == digest_state(b.state_dict())
