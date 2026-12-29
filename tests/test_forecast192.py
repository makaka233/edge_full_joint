"""Synthetic tensors only. No simulator, saved data or training runs."""
from statistics import median
from time import perf_counter

import pytest
import torch

from training.forecast192 import Forecast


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
        yield Forecast()


def counts(batch, frames):
    return torch.randint(0, 200, (batch, frames, 32, 8)).float()


def test_prefix_only_with_cold_start_and_poisoned_padding(model):
    x = counts(4, 96)
    lengths = torch.tensor([0, 1, 24, 96], dtype=torch.int32)
    for row, length in enumerate(lengths):
        x[row, length:] = float("nan")
    x.requires_grad_()
    rate = model(x, lengths)
    assert rate.shape == (4, 32, 8) and rate.dtype == torch.float32
    assert torch.isfinite(rate).all() and (rate > 0).all()
    for row, length in enumerate(lengths):
        direct = model(x[row:row + 1, :length], lengths[row:row + 1])
        torch.testing.assert_close(rate[row], direct[0], rtol=2e-6, atol=1e-10)
    rate.sum().backward()
    for row, length in enumerate(lengths):
        assert x.grad[row, length:].count_nonzero() == 0
    for parameter in model.parameters():
        assert torch.isfinite(parameter.grad).all()


def test_all_lags_and_joint_context_have_gradient_paths(model):
    x = counts(1, 28 * 96).requires_grad_()
    rate = model(x, torch.tensor([x.size(1)]))
    rate[0, 3, 2].backward()
    assert (x.grad[0, :, 3, 2] != 0).all()
    assert x.grad[0, :, 3, 1].abs().sum() > 0  # Another service at the same AP.
    assert x.grad[0, :, 4, 2].abs().sum() > 0  # The same service at another AP.
    assert (model.filters.weight.grad.abs().sum(0) > 0).all()


def test_ap_permutation_time_order_and_service_identity(model):
    x = counts(2, 96)
    lengths = torch.tensor([96, 96])
    rate = model(x, lengths)
    order = torch.randperm(32)
    torch.testing.assert_close(model(x[:, :, order], lengths), rate[:, order], rtol=2e-6, atol=1e-10)
    assert not torch.allclose(model(x.flip(1), lengths), rate)
    cold = model(x[:, :0], torch.zeros_like(lengths))
    assert cold[0, 0].std() > 0
    torch.testing.assert_close(cold[0, 0].expand_as(cold), cold)


def test_loss_and_conditional_log_rate_gradient(model):
    y = counts(2, 8)
    y[0, :, 0, 0] = 0
    y.requires_grad_()
    log_rate = torch.randn(2, 32, 8, dtype=torch.double, requires_grad=True)
    mu = log_rate.exp() * 7200
    loss = model.loss(log_rate.exp(), y)
    assert loss.ndim == 0 and loss > 0
    loss.backward()
    assert y.grad is None
    expected = (mu - y.detach().sum(1)) / mu.numel()
    torch.testing.assert_close(log_rate.grad, expected)
    constant = torch.full_like(y, 3, dtype=torch.int32)
    value = model.loss(torch.full_like(log_rate, 3 / 900), constant)
    assert abs(value.item()) < 1e-12


def test_invalid_prefix_and_incomplete_outcome(model):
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
    """Report, without a machine-dependent pass threshold, warm CPU timings."""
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
