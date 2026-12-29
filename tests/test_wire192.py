import numpy as np
import torch

from training.agent192 import ContextActor
from training.wire192 import Wire, panel


def test_active_terms():
    actor=ContextActor()
    z=torch.randn((22,32,18),dtype=torch.float64)
    b,c=actor(z)
    v,w=Wire(actor,8.)(z)
    assert torch.equal(v,b)
    for i in range(11):
        factor=8 if i in (4,6,8,10) else 1
        assert torch.equal(w[:,i],factor*c[:,i])
    assert torch.equal(actor(z)[1],c)


def test_resample():
    def sample(n,d):
        return dict(requests=n,delay=2*d,cpu_wire_radio=[d,d,0],startup=0,
                    backlog=1,elapsed_physical=86400)
    x=[dict(a=sample(n,1),b=sample(n,2)) for n in (1,4,10,100)]
    report=panel(x,'a','b')
    np.testing.assert_array_equal(report['paired95'],[[2,1,1,0,0]]*2)
    assert report['eligible']
    x[0]['a']['elapsed_physical']+=1000
    assert not panel(x,'a','b')['eligible']
