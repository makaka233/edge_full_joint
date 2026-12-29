import numpy as np
import pytest
import torch

from training.agent192 import ContextActor, M
from training.dependence192 import margins, modify, reorder, report, GROUPS, STEP


def test_joint_margins():
    x=np.random.default_rng(5).uniform(size=(32,8))
    x[0,:]=0
    x[:,3]=0
    y=margins(x)
    assert np.linalg.matrix_rank(y)==1
    assert np.all(margins(x*0)==0)
    for i in (0,1):
        np.testing.assert_allclose(x.sum(i),y.sum(i))
    with pytest.raises(ValueError):
        margins(-x)


def test_clock():
    h=np.arange(24*32*8).reshape(24,32,8)
    y=reorder(h)
    np.testing.assert_array_equal(y[-STEP:],h[-STEP:])
    np.testing.assert_array_equal(reorder(y),h)
    np.testing.assert_array_equal(h.sum(0),y.sum(0))
    assert not np.array_equal(h,y)


def test_readout():
    net=ContextActor()
    z=torch.randn(M,21,18,dtype=torch.float64)
    a,b=net(z)
    tie,_=modify(net,'interaction',44)
    t,v=tie(z)
    assert torch.equal(t,a) and torch.equal(v[-1],b[-1])
    u=v[:-1].reshape(M,21,11)
    torch.testing.assert_close(u[:,0],b[:-1].reshape(M,21,11).mean(1))
    torch.testing.assert_close(u,u[:,0:1].expand_as(u))
    twin,shift=modify(net,'identity',44)
    assert 0<shift<M and torch.equal(twin.token.weight,net.token.weight.roll(shift,0))
    assert torch.equal(net(z)[0],a)


def test_paired_screen():
    def row(idx):
        return {k:dict(requests=1+idx,total=(1+idx)*(1 if k=='base' else 2),
                    elapsed_physical=86400,changed_bits=[0],stable=True,backlog=0) for k in GROUPS}
    entries=[row(i) for i in range(24)]
    assert report(entries)['order']['passes_screen']
    entries[-1]['base']['backlog']=10001
    entries[-1]['base']['stable']=False
    output=report(entries)['order']
    assert not output['passes_screen']
    assert output['stable']['systems']==23 and output['all']['systems']==24
    assert not report(entries[:1])['identity']['passes_screen']
