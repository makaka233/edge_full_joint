"""Causal deployment tests using archived histories, with no physical run."""
import numpy as np
import pytest
import torch

from edge_d.urban_graph import observe
from edge_d.urban_temporal import HistoryEncoder, TemporalD
from edge_joint.native7200.validation.environment_b_design import legal
from edge_joint.native7200.validation.urban_graph_history import load_prefix


@pytest.fixture(scope='module')
def prefix():
    hw, history, _ = load_prefix(23, 4)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(13)
        net = TemporalD()
    return net, hw, history


@pytest.mark.parametrize('field', ['counts', 'utilization'])
def test_older_order_reaches_scores(prefix, field):
    net, hw, h = prefix
    swapped = h | {field: h[field][[1, 0, 2, 3]]}
    with torch.no_grad():
        step = 23*12 + 4
        a = net(hw, **h, step=step)
        b = net(hw, **swapped, step=step)
        assert a.shape == b.shape == (28, 32)
        assert torch.isfinite(a).all() and torch.isfinite(b).all()
        assert (a-b).abs().max() > 1e-7
        assert torch.equal(a, net(hw, **h, step=step + 84))
        assert not torch.equal(a, net(hw, **h, step=step + 12))


def test_history_trim_applies_to_both_graph_and_time_features(prefix):
    net, hw, h = prefix
    long = {name: np.concatenate([h[name]] * 22) for name in ('counts', 'utilization')}
    recent = {name: x[-84:] for name, x in long.items()}
    with torch.no_grad():
        assert torch.equal(net(hw, **long, old=h['old'], step=88),
                           net(hw, **recent, old=h['old'], step=88))
    with pytest.raises(ValueError):
        net(hw, long['counts'], recent['utilization'], h['old'], 88)


def test_startup_real_zero_period_and_bad_prefix(prefix):
    net, hw, h = prefix
    c, u = np.zeros((1, 32, 10), dtype=np.int64), np.zeros((1, 168))
    with torch.no_grad():
        assert torch.isfinite(net(hw, c[:0], u[:0], None, 276)).all()
        demand, resources, missing = net.history(c[:0], u[:0], 276)
        assert demand.shape == (32, 10, HistoryEncoder.width)
        assert resources.shape == (168, HistoryEncoder.width)
        assert not demand.any() and not resources.any() and missing[-1] == 0
        assert net.history(c, u, 276)[2][-1] == 1
    for counts, utilization, old, step in (
            (c[:0], u[:0], h['old'], 1), (c, u, None, 1), (c, u, h['old'], 0),
            (c, u, h['old'], True), (c, u + np.nan, h['old'], 1)):
        with pytest.raises(ValueError):
            net(hw, counts, utilization, old, step)


def test_latent_gradient_reaches_original_and_temporal_networks(prefix):
    net, hw, h = prefix
    mean = net(hw, **h, step=23*12+4)
    head = observe(hw, **h).constraints
    proposal = head(mean, generator=torch.Generator().manual_seed(99))
    assert legal(proposal.solution.matrix, hw)
    proposal.score_loss(-3., -4.).backward()
    for block in [net.history, *net.graph.children()]:
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in block.parameters())
        assert any(p.grad.abs().max() > 0 for p in block.parameters())
