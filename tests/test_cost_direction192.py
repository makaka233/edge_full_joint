"""Frozen ContextActor and synthetic tapes only, no simulator or training."""
import json

import numpy as np
import pytest
import torch
from torch.nn.utils import parameters_to_vector

from research.REBUILD192.cost_direction import decompose
from simulation.catalog192 import M
from simulation.world192 import STEP
from training.agent192 import ContextActor, Trace
from training.learn192 import Episode, optimize


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


@torch.no_grad()
def trace(actor, rng, arm):
    # Two possible placements per row, unequal path lengths, then STOP.
    k = 2*M
    ids = np.r_[np.arange(0, k, 2) + arm, [0] if arm else [], k].astype(np.int64)
    mask = np.ones((len(ids), k+1), bool)
    mask[:M, -1] = False
    x = np.zeros((M, 2), np.uint8)
    for t, action in enumerate(ids[:-1]):
        mask[t+1:, action] = False
        x.flat[action] = 1
    features = torch.from_numpy(rng.normal(size=(M, 2, 18)))
    dynamic = rng.normal(size=(len(ids), k+1, 11))
    dynamic[:, -1] = 0.
    tr = Trace(features, mask, dynamic, ids, None, x, np.empty(0))
    tr.logp = tr.replay(actor)[0].numpy().copy()
    return tr


def fixture(flags=((False, True, False), (False, False, False)), scale=1.):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(192721)
        actor = ContextActor()
    rng = np.random.default_rng(192722)
    batch = []
    for i, mask in enumerate(flags):
        for arm in (0, 1):
            steps = len(mask)
            areas = np.array([[8., 1.], [6., 4.], [2., 4.]]) * scale
            if arm:
                areas[:, 0] += np.array([-2., 5., -1.]) * (1+i) * scale
            frames = np.zeros((steps * STEP, 24))
            frames[STEP-1::STEP, 3] = areas.sum(1)
            frames[:, 5] = 90000  # a within-frame peak must not mark a period
            frames[0, 4] = 10000
            for t, flag in enumerate(mask):
                if flag and arm == (t+i) % 2:
                    frames[t*STEP + (STEP-1 if arm else 1), 4] = 10001
            row = dict(hash=700+i, total=float(areas.sum()))
            tape = dict(exposure=areas, frames=frames, history=np.full((len(frames), 1), i))
            traces = [trace(actor, rng, arm) for _ in range(steps)]
            batch.append(Episode(row, tape, traces, None))
    return actor, batch


def reference(actor, a, b, keep):
    # One backward pass for the complete selected objective. Accumulate every
    # prior score, including scores from periods whose own costs were removed.
    prefix, objective = 0., 0.
    for t, (ta, tb) in enumerate(zip(a.traces, b.traces)):
        prefix = prefix + .5 * (ta.replay(actor)[0].sum() - tb.replay(actor)[0].sum())
        area = sum(e.tape["frames"][t*STEP:(t+1)*STEP, 3].sum() * sign
                   for e, sign in ((a, 1), (b, -1)))
        objective = objective + prefix * (area if keep[t] else 0.)
    g = parameters_to_vector(torch.autograd.grad(objective, tuple(actor.parameters())))
    return .5 * g / (g.norm() + 1e-12)


@pytest.mark.parametrize("flags,scale", [
    (((False, True, False), (False, False, False)), 1.),
    (((True, True, True), (False, False, False)), 1.),
    (((True, False, True), (True, False, False)), 1e-14),
    (((False, False, False), (False, False, False)), 1.),
    (((True, True, True), (True, True, True)), 1.),
])
def test_recomposition_and_pair_weight(flags, scale):
    actor, batch = fixture(flags, scale)
    expected, logged = optimize(actor, batch)
    old_grad = [p.grad.clone() for p in actor.parameters()]
    with torch.no_grad():
        result = decompose(actor, batch)
    assert all(torch.equal(p.grad, g) for p, g in zip(actor.parameters(), old_grad))
    assert torch.equal(result["actual"], expected)
    report = json.loads(json.dumps(result["stats"], allow_nan=False))
    assert report["severe_steps"] == sum(map(sum, flags))
    assert report["severe_pairs"] == sum(map(any, flags))
    other, severe = 0., 0.
    for i, mask in enumerate(flags):
        pair = report["pair"][i]
        for name, value in logged["pair"][i].items():
            np.testing.assert_array_equal(pair[name], value)
        assert pair["severe"] == list(mask)
        a, b = batch[2*i:2*i+2]
        other = other + reference(actor, a, b, np.logical_not(mask))
        severe = severe + reference(actor, a, b, mask if any(mask) else [True]*3)
    torch.testing.assert_close(result["other"], other, rtol=1e-11, atol=1e-12)
    torch.testing.assert_close(result["severe"], severe, rtol=1e-11, atol=1e-12)
    if report["severe_steps"] == 6:
        assert not result["other"].count_nonzero()
    if not report["severe_steps"]:
        assert torch.equal(result["other"], expected) and torch.equal(result["severe"], expected)


def test_zero_and_malformed_inputs():
    actor, batch = fixture()
    result = decompose(actor, [batch[0], batch[0], batch[2], batch[2]])
    for key in ("actual", "other", "severe"):
        assert torch.equal(result[key], torch.zeros_like(result[key]))
    with pytest.raises(ValueError, match="two pairs"):
        decompose(actor, batch[:2])
    batch[0].tape["history"][0] += 1
    with pytest.raises(ArithmeticError, match="unaligned"):
        decompose(actor, batch)
    batch[0].tape["history"][0] -= 1
    batch[1].tape["frames"][0, 3] += 1
    with pytest.raises(AssertionError):
        decompose(actor, batch)
    batch[1].tape["frames"][0, 3] -= 1
    for error in (1.01e-7, np.nan):
        batch[0].traces[0].logp[0] += error
        with pytest.raises(ArithmeticError, match="log replay"):
            decompose(actor, batch)


def test_small_normal_cost_survives_large_future_backlog():
    actor, batch = fixture()
    a, b = batch[:2]
    # A future large holding area hides a representable earlier increment
    # when a reverse cumulative sum is differenced. Account from the ledger.
    for e, first, second in ((a, 1. + 2.**-30, 2.**30), (b, 1., 0.)):
        e.tape["exposure"][:] = [[first, 0.], [second, 0.], [1., 0.]]
        e.tape["frames"][STEP-1::STEP, 3] = e.tape["exposure"].sum(1)
        e.row["total"] = e.tape["exposure"].sum()
    batch[-1] = batch[-2]  # no gradient from the other system
    result = decompose(actor, batch)
    pair = result["stats"]["pair"][0]
    assert pair["source_area_gap"][0] == 0.
    assert pair["step_area_gap"][0] == 2.**-30
    expected = reference(actor, a, b, [True, False, True])
    assert .49 < expected.norm() < .5
    torch.testing.assert_close(result["other"], expected, rtol=1e-11, atol=1e-12)
