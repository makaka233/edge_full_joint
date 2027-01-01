import time
import torch
import numpy as np
from training.run204 import Actor, Physics, Features, make, observation, flat
from training.replay204 import Plan


def test_teacher():
    torch.manual_seed(113)
    torch.set_num_threads(1)
    rng=np.random.default_rng(94343)
    obs=observation(make(int(rng.integers(1,2**31)),1,'association'))
    a=Actor()
    f=Features(Physics(),obs)
    with torch.no_grad():
        sample=a.roll(obs,f,1009)
    start=time.perf_counter()
    old=a.roll(obs,f,1009,replay=sample['trace'])
    t=time.perf_counter()-start
    prob=torch.cat(old['dist']).detach()
    g=flat(old['logp'].sum(),a)
    slow=time.perf_counter()-start
    plan=Plan(obs,sample['trace'])
    h=plan.encode(f)
    start=time.perf_counter()
    lp,dist=plan.replay(a,h)
    r=time.perf_counter()-start
    u=flat(lp.sum(),a)
    fast=time.perf_counter()-start
    torch.testing.assert_close(g,u,rtol=1e-8,atol=1e-8)
    np.testing.assert_array_equal(sample['x'],plan.x)
    err=(dist.detach()-prob).abs().max().item()
    assert err<1.e-7
    torch.testing.assert_close(lp,sample['logp'],rtol=0.,atol=1.e-7)
    print('replay',plan.i,plan.n,'forward',t,r,'incl backward',slow,fast,'error',err,(g-u).abs().max().item())
