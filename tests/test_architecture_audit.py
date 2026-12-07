from types import SimpleNamespace

import numpy as np

from research.DST_ARCHITECTURE_AUDIT.chain_dispatch import ChainContinuation
from research.DST_ARCHITECTURE_AUDIT.mectf import CurrentWork


def test_chain_dispatch_updates_remaining_path_when_layout_changes():
    # Legal first-stage nodes tie immediately. The second stage can run on exactly one.
    routes = [[[], [0]], [[1], []]]
    world = SimpleNamespace(routes=routes, stages=np.array([[1., 0.], [2., 4.]]))
    sim = SimpleNamespace(deployment=np.array([[True, True], [False, True]]), w=world,
                          c=SimpleNamespace(services=[[0, 1]]))
    request = SimpleNamespace(arrival=SimpleNamespace(service=0), index=0)
    mask = sim.deployment[0]
    state = CurrentWork((1.,1.),(0.,0.),(0.,0.),(1.,1.),(0.,0.),routes[0],1.,0.)
    calc = ChainContinuation()
    assert calc.scores(state,mask,sim,request) == [(0,7.), (1,3.)]
    sim.deployment[1] = [True,False]
    assert calc.scores(state,mask,sim,request) == [(0,3.), (1,7.)]
    request.index = 1
    assert calc.scores(state,mask,sim,request) == [(0,1.), (1,1.)]
