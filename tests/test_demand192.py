"""REBUILD192 count-scale demand tests using only synthetic tensors."""
from statistics import median
from time import perf_counter

import pytest
import torch

from training.demand192 import Demand


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


@pytest.fixture
def model():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(192)
        yield Demand()


def counts(batch, frames):
    return torch.randint(0, 500, (batch, frames, 32, 8)).float()


def test_prefix_matches_unpadded_with_poisoned_suffix(model):
    lengths = torch.tensor([0, 1, 24, 48, 96], dtype=torch.int32)
    x = counts(len(lengths), 96)
    for row, length in enumerate(lengths):
        x[row, length:] = float("nan")
    x.requires_grad_()
    rates = model(x, lengths)
    assert rates.shape == (5, 32, 8) and rates.dtype == torch.float32
    assert torch.isfinite(rates).all() and (rates > 0).all()
    for row, length in enumerate(lengths):
        direct = model(x[row:row + 1, :length], lengths[row:row + 1])
        torch.testing.assert_close(rates[row], direct[0], rtol=2e-6, atol=1e-10)
    model.loss(rates, counts(len(lengths), 8)).backward()
    for row, length in enumerate(lengths):
        assert x.grad[row, length:].count_nonzero() == 0
    for p in model.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()


def test_cold_population_and_observed_inactivity_have_disjoint_parameters(model):
    x = torch.zeros(2, 8, 32, 8)
    rates = model(x, torch.tensor([0, 8]))
    torch.testing.assert_close(rates[0], rates[0, 0].expand_as(rates[0]))
    assert rates[0, 0].std() > 0
    assert (rates[1] > 0).all() and not torch.allclose(rates[0], rates[1])
    rates[0].sum().backward(retain_graph=True)
    assert model.initial_service.weight.grad.count_nonzero()
    assert not model.readout[-1].weight.grad.count_nonzero()
    model.zero_grad(set_to_none=True)
    rates[1].sum().backward()
    assert model.readout[-1].weight.grad.count_nonzero()
    assert not model.initial_service.weight.grad.count_nonzero()


def test_temporal_filter_counts_retain_physical_units(model):
    x = counts(3, 32)
    lengths = torch.tensor([1, 23, 32])
    constant = x[:, :1].expand_as(x)
    pooled = model._counts(constant, lengths)
    torch.testing.assert_close(pooled, x[:, 0, :, :, None].expand_as(pooled))
    torch.testing.assert_close(model._counts(x * 7, lengths), 7 * model._counts(x, lengths))


def test_joint_context_time_order_and_ap_relabeling(model):
    x = counts(1, 28 * 96).requires_grad_()
    lengths = torch.tensor([x.size(1)])
    rates = model(x, lengths)
    order = torch.randperm(32)
    torch.testing.assert_close(model(x[:, :, order], lengths), rates[:, order])
    assert not torch.allclose(model(x.flip(1), lengths), rates)
    rates[0, 3, 2].backward()
    assert (x.grad[0, :, 3, 2] != 0).all()
    assert x.grad[0, :, 3, 1].abs().sum() > 0
    assert x.grad[0, :, 4, 2].abs().sum() > 0
    assert (model.lags[0].weight.grad.abs().sum(0) > 0).all()


def test_loss_and_future_detachment(model):
    y = counts(2, 8)
    y[0, :, 1, 3] = 0
    y.requires_grad_()
    log_rate = torch.randn(2, 32, 8, dtype=torch.double, requires_grad=True)
    mu = 7200 * log_rate.exp()
    loss = model.loss(log_rate.exp(), y)
    assert loss.ndim == 0 and loss > 0
    loss.backward()
    assert y.grad is None
    torch.testing.assert_close(log_rate.grad, (mu - y.detach().sum(1)) / mu.numel())
    constant = torch.full_like(y, 3, dtype=torch.int32)
    assert abs(model.loss(torch.full_like(log_rate, 3 / 900), constant).item()) < 1e-12


def test_invalid_lengths_and_missing_frames(model):
    x = counts(2, 8)
    for lengths in ([-1, 8], [9, 0], [8]):
        with pytest.raises(ValueError):
            model(x, torch.tensor(lengths))
    with pytest.raises(TypeError):
        model(x, torch.tensor([0., 8.]))
    with pytest.raises(ValueError):
        model.loss(x[:, 0], x[:, :7])


@torch.inference_mode()
def test_single_system_latency(model):
    print(f"torch {torch.__version__}, threads={torch.get_num_threads()}")
    for frames in (0, 8, 672, 2688):
        x = counts(1, frames)
        lengths = torch.tensor([frames])
        for _ in range(10):
            model(x, lengths)
        ms = []
        for _ in range(100):
            start = perf_counter()
            rate = model(x, lengths)
            ms.append(1000 * (perf_counter() - start))
        assert torch.isfinite(rate).all()
        print(f"frames={frames} median={median(ms):.4f}ms p95={sorted(ms)[94]:.4f}ms")
