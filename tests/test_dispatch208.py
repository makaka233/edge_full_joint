"""Mechanism tests for the optional causal dispatcher and all-sites relaxation."""
from contextlib import closing

import numpy as np
import pytest

from simulation.build208 import LIB
from simulation.physical205 import Engine, summary


def world(stages=2):
    routes = np.zeros((2, 2, 6), np.int32)
    routes[0, 1, [0, 3, 4]] = 1
    routes[1, 0, [1, 2, 5]] = 1
    return dict(
        routes=routes, prop=np.array([[0., .7], [.7, 0.]]), bw=np.full((3, 6), 100.),
        ram=np.full(2, 2.), ssd=np.full(2, 2.), cpu=np.ones((3, 2)),
        offset=np.array([0, stages], np.int32), r=np.ones(stages), s=np.ones(stages),
        work=np.full((stages, 2), .5), demand=np.array([[[16.], [0.]]]),
        scale=np.ones((1, 2, 1)), data=np.array([.5]*(stages-1)+[0.]), inputs=np.array([.01]))


def run(w, x, *, split=False, **kwargs):
    with closing(Engine(w, 32, LIB, record=True, **kwargs)) as engine:
        if split:
            engine.run(x, .21)
        result = engine.run(None if split else x, .5, True)
        summary(result, .5, w)
        return engine.requests(), result


def test_exact_active_pair_increment_and_full_action_support():
    w = world(1)
    x = np.ones((1, 2), np.int32)
    calls = []

    def local(i, nodes, state):
        assert i == 0
        np.testing.assert_array_equal(nodes, [0, 1])
        calls.append(state[0])
        return nodes[0]

    rows, _ = run(w, x, dispatch=local, social=True)
    assert len(calls) == len(rows) >= 2
    # With unit capacity, backlog_s is the first job's true remaining work.
    # solo_s for the new job is conditional on size, without its future noise.
    l, w2 = calls[1][5], calls[1][4]
    assert l > 0
    assert calls[1][2] == pytest.approx(w2 + min(w2, l) + np.sqrt(w2*l))
    assert (rows[:, 9] == 0).all()


@pytest.mark.parametrize("whole", [False, True])
def test_incoming_work_counts_unissued_stages_without_physical_reservations(whole):
    w = world()
    x = np.array([[0, 1], [0, 1]], np.int32)
    calls = []

    def observe(stage, nodes, state):
        if stage == 0:
            calls.append(state[0])
        return nodes[0]

    rows, result = run(w, x, whole=whole, social=True, dispatch=observe, split=True)
    regular, old = run(w, x, whole=whole)
    # All uploads finish before any propagation can finish. The first block
    # includes both stages, then inbound commitments affect later choices.
    assert len(calls) >= 2 and calls[1][5] == 0.
    assert calls[0][2] == pytest.approx(2*calls[0][4])
    assert calls[1][2] > 2*calls[1][4]
    np.testing.assert_array_equal(rows, regular)
    for key in ("offered", "served", "traffic", "sent", "visits"):
        np.testing.assert_array_equal(result[key], old[key])


def test_staged_continuation_redecides_after_redeployment():
    w = world()
    x = np.array([[0, 1], [0, 1]], np.int32)
    y = np.array([[0, 1], [1, 0]], np.int32)
    with closing(Engine(w, 32, LIB, record=True, social=True)) as engine:
        current = engine.run(x, .4)
        assert current['refs'][0, 1] and not current['refs'][1, 1]
        assert current['offered'].sum() == 0
        summary(engine.run(y, .5, True), .5, w)
        rows = engine.requests()
    assert (rows[:, 9:11] == [1, 0]).all()
    assert (rows[:, 6] > 0).all()


def test_ideal_relaxes_only_placement_and_requires_all_positions():
    w = world()
    x = np.ones((2, 2), np.int32)
    reference, _ = run(w, x, social=True)
    w['ram'][0] = .1
    w['ssd'][1] = .1
    with pytest.raises(ValueError, match="physical budget"):
        run(w, x)
    with pytest.raises(ValueError, match="every position"):
        run(w, np.eye(2), ideal=True)
    relaxed, result = run(w, x, ideal=True, social=True)
    np.testing.assert_array_equal(reference, relaxed)
    assert result['meta'][28:30].tolist() == [1., 1.]


def test_policy_ignores_future_supply_and_keeps_uploads_paired():
    w = world()
    x = np.ones((2, 2), np.int32)
    regular, _ = run(w, x)
    social, _ = run(w, x, social=True)
    w['cpu'][1:, 0] = 4.
    w['bw'][1:, :] = 5.
    different_future, _ = run(w, x, social=True)
    assert not np.array_equal(social[:, 8], different_future[:, 8])
    np.testing.assert_array_equal(np.delete(social, 8, 1), np.delete(different_future, 8, 1))
    np.testing.assert_array_equal(regular[regular[:, 0].argsort(), :4], social[social[:, 0].argsort(), :4])
