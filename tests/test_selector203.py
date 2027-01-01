"""Replay the frozen P20 proposal stream, no trial rollouts or learning."""
import json
import numpy as np
from simulation.selector203 import DIRECT,select,ranking
from simulation.joint203 import RoutedLoad
from simulation.simple203 import simple
from simulation.envelope203 import SEEDS
from training.physical203 import ROOT,observation,make


def test_no_trial_arms(monkeypatch):
    import training.physical203 as p
    def forbidden(*args,**kwargs):raise AssertionError('evaluation side channel')
    monkeypatch.setattr(p,'Engine',forbidden)
    w=make(SEEDS[0],1,'association')
    for arm in DIRECT:
        x,info=select(w,SEEDS[0],arm)
        assert not info['fallback'] and info['probes']==0
    # Include several distinct feasible matrices and the final short batch.
    pair=[select(w,SEEDS[0],a)[0] for a in DIRECT]
    pool=(pair*9)[:17]
    obs=observation(w)
    a,b=ranking(obs,pool)
    flow=RoutedLoad(obs)
    for i,x in enumerate(pool):
        v=flow.state(x)
        np.testing.assert_allclose(a[i],flow.rank(v).sum(),rtol=1.e-12)
        np.testing.assert_allclose(b[i],flow.score(x),rtol=1.e-12)
        assert b[i]>=a[i]-1.e-9


def test_immutable_proposals_and_targets(monkeypatch):
    import training.physical203 as p
    def forbidden(*args,**kwargs):raise AssertionError('evaluation side channel')
    monkeypatch.setattr(p,'Engine',forbidden)
    seed=2034402
    w=make(seed,1,'association')
    xs,identity=simple(w,seed,True,None,proposal_only=True)
    assert len(xs)==len(set(x.tobytes() for x in xs))==528
    assert all(c in identity for c in DIRECT.values())
    root=ROOT/'p20/site'
    if (root/f'{seed}_family.json').exists():
        rec=json.loads((root/f'{seed}_family.json').read_text())['open_probe_ms']
        assert [list(i) if i else None for i in identity]==[i['weights'] for i in rec['scores']]
        with np.load(root/f'{seed}_family.npz') as f:
            np.testing.assert_array_equal(xs[rec['selected']],f['target'][0])
