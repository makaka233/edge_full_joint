"""Isolated wiring tests. No training demand or production checkpoint is read."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from comparison.legacy_dst import (Learners, Stream, BLOCK, stable, key,
                                   stop_required, probe_cost, SEED)
from simulation.demand import EVENTS
from simulation.environment import Runner
from simulation.reward import legal
from simulation.topology import SERVICES


def test_initial_parameters_and_first_draw():
    l = Learners()
    assert l.hashes() == json.loads(Path('research/LEGACY_DST01/initial.json').read_bytes())['hashes']
    assert key(SEED, 'DS', 0, 'traffic') == 3861000420
    layout, _, z, mu = l.proposal(torch.zeros(28, 32, 39), 0, 123, 124)
    rng = np.random.default_rng(stable('EXP019', 123, 'train', 124, 0, 'policy'))
    assert np.array_equal(z, mu + .5*rng.normal(size=896).astype('f'))
    assert legal(layout)


def test_callback_intervention_and_checkpoint(tmp_path):
    l = Learners()
    m, *_ = l.proposal(torch.zeros(28, 32, 39), 0, 123, 124)
    svc = next(s for s,c in enumerate(SERVICES) if m[c[0]].sum() > 1)
    raw = np.array([(.72, 31, 4, svc), (.75, 21, 6, svc)], dtype=EVENTS)
    base, openings = probe_cost(l.s, 1, m, raw, [.55])
    identity, order, x = openings[0]
    other, _ = probe_cost(l.s, 1, m, raw, intervention=identity+(int(order[1]),))
    assert np.isfinite([base, other]).all() and x.shape == (len(order), 14)
    sim = Stream(l.s, 1)
    restored = Runner()
    try:
        sim.install(m)
        sim.advance(raw, .750001)
        path = tmp_path/'native.bin'
        sim.checkpoint(path)
        restored.restore_physical(path)
        assert restored.active() == sim.engine.active() > 0
        assert np.array_equal(restored.read_layout(), m)
        sim.advance([], 3.)
        assert sim.last[0] > .75
    finally:
        restored.close()
        sim.close()


def test_scheduler_and_block_gradients_on_fixtures():
    l = Learners()
    start = l.hashes()
    x = np.zeros((2,14), dtype='f')
    x[1,0] = 1.
    l.learn_scheduler([(x, np.array([0., .1]))])
    assert l.counts['S'] == 8 and l.s.temperature < .5
    credits = [(l.proposal(torch.zeros(28,32,39), i, 123, 124)[1],
                l.baseline(torch.zeros(12))) for i in range(BLOCK)]
    with pytest.raises(ValueError):
        l.learn_block(credits, [-2.], [1.])
    l.learn_block(credits, [-2.]*8, np.arange(1,9)*7200)
    end = l.hashes()
    assert all(start[k] != end[k] for k in ('D','baseline','S_online'))
    assert all(start[k] == end[k] for k in ('T','T_target'))
    assert end['S_target'] == end['S_online']


def test_budget_per_arrival_cohort():
    assert not stop_required([[3000,2500,0,0],[2000,40,0,0]])
    assert stop_required([[3000,2501,0,0],[2000,0,0,0]])
