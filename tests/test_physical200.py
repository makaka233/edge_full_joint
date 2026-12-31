"""Whole world invariants, not a performance screen."""
from pathlib import Path

import numpy as np

from simulation.control199 import verify
from simulation.world200 import make
from simulation.joint200 import choose
from training.physical199 import Engine, observation, summary

LIB = Path("runs/results/REBUILD200/physical200.dll")


def exercise(w, seed, x, times, replacement=None):
    engine = Engine(w, seed*29+17, LIB)
    try:
        for i, t in enumerate(times):
            a = x if i == 0 else replacement if i == 1 else None
            rec = engine.run(a, t, warm=i == 0, drain=i == len(times)-1)
        j = summary(rec, times[-1], w)
        assert j['meta']['numeric_pass'] and rec['meta'][1] == 0
        return rec
    finally:
        engine.close()


def test_equivalence():
    s = 2003001
    w = make(s, 1)
    long = make(s, 3)
    for k in w:
        np.testing.assert_array_equal(w[k], long[k][:len(w[k])])
    a, b = [choose(observation(w), whole=h) for h in (True, False)]
    for x in (a,b):
        verify(w, x)
    np.testing.assert_array_equal(a,a[w['offset'][w['biz']]])
    first = exercise(w, s, a, [950])
    again = exercise(long, s, a, [190, 300, 350, 900, 950])
    for key, values in first.items():
        np.testing.assert_allclose(values, again[key], rtol=1e-11, atol=1e-9)
    other = exercise(w, s, b, [950])
    np.testing.assert_array_equal(first['stats'][:,[0,3,22,23]],other['stats'][:,[0,3,22,23]])
    np.testing.assert_array_equal(first['meta'][6:8], other['meta'][6:8])
    assert not np.array_equal(first['stats'][:,5], other['stats'][:,5])
    assert not first['visits'][a==0].any() and not other['visits'][b==0].any()
    u = make(s+1,1)
    isolated = exercise(u, s+1, np.eye(22,len(u['ram']),dtype=np.int32), [2])
    assert not np.array_equal(isolated['meta'][6:8], first['meta'][6:8])
    after = exercise(w, s, a, [950])
    for key in first:
        np.testing.assert_array_equal(first[key],after[key])


def test_redeployment():
    seed=2003002
    w=make(seed,1)
    old=np.eye(22,len(w['ram']),dtype=np.int32)
    new=np.roll(old,1,axis=1)
    switched=exercise(w,seed,old,[.5,.5,1.],new)
    fixed=exercise(w,seed,old,[1.])
    np.testing.assert_array_equal(switched['meta'][6:8], fixed['meta'][6:8])
    np.testing.assert_array_equal(switched['target'],new)
    assert switched['meta'][11]==44 and switched['stats'][:,6].sum()>0
    assert switched['visits'][old>0].sum() and switched['visits'][new>0].sum()


if __name__=="__main__":
    test_equivalence()
    test_redeployment()
    print("PASS prefix / streaming / conservation / isolation / activation")
