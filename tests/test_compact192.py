import inspect

import torch

from training import compact192 as control
from training import ensemble192 as full


def test_identical_simulation_and_training():
    assert control.run is full.run
    assert inspect.getsource(control.training)==inspect.getsource(full.training)
    assert control.optimize is full.optimize
    assert control.forecast_step is full.forecast_step
    assert control.learn_response is full.learn_response
    assert inspect.getsource(control.validate)==inspect.getsource(full.validate)


def test_fresh_initial():
    x,f,o,r=control.initial(192993)
    v,m,p,s=full.initial(192993)
    assert sum(z.numel() for z in x.parameters())==30
    assert sum(z.numel() for z in v.parameters())>3000
    for a,b in zip(f.parameters(),m.parameters()):
        torch.testing.assert_close(a,b,rtol=0,atol=0)
    assert o.state_dict()==p.state_dict()
    assert r.work and s.work and r.extend and s.extend
    assert not r.table.any() and not s.table.any()
    z=torch.randn(22,32,18,dtype=torch.float64)
    b,c=x(z)
    assert b.shape==(705,) and c.shape==(705,11)
    assert torch.equal(c[0].expand_as(c[:-1]),c[:-1])
    assert not c[-1].any()
