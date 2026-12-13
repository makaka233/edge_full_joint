"""No simulated requests or parameter updates. Use the actual city resource table."""
import numpy as np
import pytest
import torch

from edge_joint.native7200.validation.environment_b_design import fees
from edge_joint.native7200.validation.urban_dst_timing import (
    TimingQ, adjacent_backup, choose, expected_backup, redeploy_probability,
)
from edge_joint.native7200.validation.urban_profile import city_profile


@pytest.fixture
def observation():
    hw = city_profile()["hardware"]
    old = np.eye(28, 32, dtype=bool)
    counts = np.zeros((4, 32, 10), dtype=int)
    counts[0, :, 0] = 750
    return dict(hw=hw, counts=counts, utilization=np.zeros((4, 168)), old=old,
                candidate=np.roll(old, 1, axis=1), age=4, step=4)


def test_distinct_candidates_with_same_bill_and_visible_temporal_order(observation):
    x = observation
    hw, old, a = x["hw"], x["old"], x["candidate"]
    # Swap the two destination hosts, preserving fees, coverage and copy counts.
    i, j = next((i, j) for i in range(1, 28) for j in range(i + 2, 29)
                if all(hw[k][i] == hw[k][j] for k in ("ram_GiB", "ssd_GiB")))
    b = a.copy()
    b[:, [i, j]] = a[:, [j, i]]
    assert fees(a, old, hw) == pytest.approx(fees(b, old, hw))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(13)
        t = TimingQ()
    q = t(**x)
    assert q.shape == (2,) and torch.isfinite(q).all()
    assert not torch.equal(q, t(**(x | dict(candidate=b))))
    assert not torch.equal(q, t(**(x | dict(counts=x["counts"][[1, 0, 2, 3]]))))
    assert not torch.equal(q, t(**(x | dict(age=1))))
    assert not torch.equal(q, t(**x, remaining=1))
    # A real proposal identical to the incumbent is still a T decision.
    assert t(**(x | dict(candidate=old))).shape == (2,)
    q[1].backward()
    for block in t.children():
        assert all(torch.isfinite(p.grad).all() for p in block.parameters())
        assert any(torch.count_nonzero(p.grad) for p in block.parameters())


@pytest.mark.parametrize("bad", [
    dict(old=None), dict(candidate=np.zeros((28, 32), bool)), dict(age=0),
    dict(remaining=0), dict(step=3, age=2), dict(utilization=np.ones((3, 168))),
])
def test_missing_incumbent_or_inconsistent_clock_and_mask(observation, bad):
    with pytest.raises(ValueError):
        TimingQ()(**(observation | bad))


def test_sampling_uses_only_specified_rng_and_greedy_consumes_no_draws():
    a, b = np.random.default_rng(41), np.random.default_rng(41)
    assert choose([1., 1.], 0., a) == (0, 0.)
    assert choose([0., 1.], 0., a) == (1, 1.)
    for q, p in [([1., 1.], .1), ([1., 2.], .9), ([2., 1.], .1)]:
        assert choose(q, .2, a) == (int(b.random() < p), p)
    with pytest.raises(ValueError):
        choose([1., np.inf], .2, a)
    with pytest.raises(ValueError):
        choose([1., 0.], -1, a)


def test_only_adjacent_complete_pairs_with_same_d_version_and_true_terminal():
    # Online and target argmax disagree. Use the observed behavior distribution.
    p = redeploy_probability(torch.tensor([1., 2.], requires_grad=True), .2)
    target = torch.tensor([-4., -6.], requires_grad=True)
    sample = dict(next_target_q=target, p_redeploy=p)
    assert expected_backup(-1., **sample) == pytest.approx(-6.8)
    assert adjacent_backup(-1., 7, 0, next_step=8, next_d_version=0,
                           **sample) == pytest.approx(-6.8)
    assert adjacent_backup(-1., 7, 0, next_step=8, next_d_version=1, **sample) is None
    assert adjacent_backup(-1., 167, 0) is None
    assert adjacent_backup(-1., 167, 0, terminal=True) == -1.
    with pytest.raises(ValueError):
        adjacent_backup(-1., 7, 0, next_step=9, next_d_version=0, **sample)
    with pytest.raises(ValueError):
        adjacent_backup(-1., 7, 0, next_step=8, next_d_version=0)
    with pytest.raises(ValueError):
        adjacent_backup(-1., 7, 0, terminal=True, **sample)
