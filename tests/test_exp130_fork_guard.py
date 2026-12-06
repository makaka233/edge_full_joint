from types import SimpleNamespace

import numpy as np
import pytest

from scripts.exp130_run import Budget, exact, legal


def test_budget_cannot_charge_a_duplicate_or_extra_window(tmp_path):
    budget=Budget(tmp_path,{'physical_limit':52})
    for model in ('A','B'):
        for p in range(1,19):
            budget.start(model,'prefix',p)
        for action in ('KEEP','REDEPLOY'):
            for p in range(19,23):
                budget.start(model,action,p)
    assert len(budget.attempts)==52
    for item in (('A','KEEP',19),('A','REDEPLOY',23),('B','prefix',19)):
        with pytest.raises(RuntimeError):
            budget.start(*item)


def test_prefix_and_candidate_matching_are_exact():
    reference=dict(period=19,reward_raw=-17.,active_matrix='archive')
    exact(dict(reference),reference,('reward_raw','active_matrix'))
    with pytest.raises(ValueError,match='reward_raw'):
        exact(dict(reference,reward_raw=-17.-1e-12),reference,('reward_raw',))
    constraints=SimpleNamespace(spec=np.ones((28,2)),capacity=np.ones((32,2)))
    x=np.eye(28,32,dtype=bool)
    legal(x,constraints)
    x[1,0]=True
    with pytest.raises(ValueError,match='Illegal'):
        legal(x,constraints)
