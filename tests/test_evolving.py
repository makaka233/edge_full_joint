import pickle

import numpy as np
import pytest

from simulation.demand import EvolvingDemand, H


def test_partition_checkpoints_and_history():
    model = EvolvingDemand(91)
    whole = model.read(0, H)
    assert len(whole) and np.all(np.diff(whole['t']) >= 0)
    assert whole['t'][0] >= 0 and whole['t'][-1] < H
    assert not model.summary(1).any()
    assert not model.node_demand(0, H).any()
    with pytest.raises(ValueError):
        model.summary(2)
    other = EvolvingDemand(91, steps=672)
    first = other.read(0, 731.95)
    other = pickle.loads(pickle.dumps(other))
    assert np.array_equal(whole, np.concatenate([first, other.read(731.95, H)]))
    model.advance()
    other.advance()
    expected = np.bincount(whole['src']*10+whole['svc'], minlength=320).reshape(32,10)/H
    assert np.array_equal(model.node_demand(H, 2*H), expected)
    np.testing.assert_allclose(model.summary(2)[:5]*40,
                               [expected.sum(), *expected.reshape(4,80).sum(1)], rtol=1e-6)
    tail = model.read(H, H+1.50001)
    full = other.read(H, 2*H)
    assert np.array_equal(tail, full[full['t'] < H+1.50001])
    assert np.array_equal(model.summary(2), other.summary(2))
    assert np.array_equal(model.read(H+1.50001, 2*H), full[len(tail):])


def test_sources_and_exogenous_randomness():
    model = EvolvingDemand(52)
    a = model.read(0,H)
    assert np.array_equal(np.unique(a['svc']), np.arange(10))
    ids = a['user'] % model.n
    personal = model.personal[ids]
    assert np.isin(a['svc'][personal], [0,1,7]).all()
    assert np.array_equal(a['svc'][~personal], model.base[ids[~personal]])
    fixed = ~model.mobile[ids]
    # A single fixed UID cannot move. Re-registration issues a new UID.
    pair = np.unique(a[fixed][['user','src']])
    assert len(pair) == len(np.unique(pair['user']))
    assert not np.array_equal(EvolvingDemand(53).read(0,H), a)
    with pytest.raises(ValueError):
        model.read(0,H)
