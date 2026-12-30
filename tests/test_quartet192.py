import itertools

import numpy as np
import pytest

from training.quartet192 import direction_for


def arrays():
    rng = np.random.default_rng(193)
    return (rng.normal(size=(4,12,13)),rng.uniform(size=(4,12)),rng.random((4,12))<.2,
            np.zeros(4))


def test_mean_matches_all_arm_orders_and_shift():
    s,a,b,e = arrays()
    ref, stats = direction_for(s,a,b,e)
    values = []
    for i,j in itertools.combinations(range(4),2):
        g = sum((s[i,t]-s[j,t])*(a[i,t:].sum()-a[j,t:].sum())/2 for t in range(12))
        values.append(g)
    raw = np.stack(values)
    np.testing.assert_allclose(stats['raw_norm'], np.linalg.norm(raw.mean(0)))
    np.testing.assert_allclose(ref,(raw/(np.linalg.norm(raw,axis=1,keepdims=True)+1.e-12)).mean(0))
    assert [p["arms"] for p in stats["pair"]] == [[0,1],[2,3],[0,2],[1,3],[0,3],[1,2]]
    for q in itertools.permutations(range(4)):
        order = list(q)
        y,_ = direction_for(s[order],a[order]+np.arange(12),b[order],e[order])
        np.testing.assert_allclose(y,ref,atol=1.e-12)


def test_identical_cost_is_no_update():
    s,a,b,e = arrays()
    d,t = direction_for(s,a*0,b,e)
    assert not d.any() and t["direction_norm"] == t["raw_norm"] == 0
    e[3] = 1.1e-7
    with pytest.raises(ArithmeticError):
        direction_for(s,a,b,e)


def test_closure_cost_affects_first_step_and_not_normalized_by_actions():
    s,a,b,e = arrays()
    a.fill(0)
    s.fill(0)
    s[2,0,3] = 1.
    a[2,-1] = 1.e8
    d,t = direction_for(s,a,b,e)
    assert d[3] == pytest.approx(.5)
    assert t["raw_norm"] == pytest.approx(2.5e7)
    assert sum(r["norm"] > 0 for r in t["pair"]) == 3


def test_expected_gradient_exact_single_binary_bandit():
    p = .17
    expected = 0.
    for pattern in itertools.product([0.,1.],repeat=4):
        actions = np.array(pattern)
        weight = np.prod(np.where(actions, p, 1-p))
        s = (actions-p)[:,None,None]
        a = (2+4*actions)[:,None]
        _, stats = direction_for(s,a,np.zeros_like(a,bool),np.zeros(4))
        # Each pair has derivative contribution 0 or +2, hence no sign ambiguity.
        expected += weight*stats["raw_norm"]
    assert expected == pytest.approx(4*p*(1-p))
