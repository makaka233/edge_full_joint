import pytest
import torch

from edge_d.paired_readout import probes
from edge_joint.native7200.validation.urban_v5 import (
    TRAIN, TEST, SEEDS, DRAWS, fresh, cold, city_profile, draw, save_restore)


def test_probe_geometry_and_energy():
    all_keys = [key for case in (*TRAIN,TEST) for _,_,key in case]
    assert len(set(all_keys))==34
    assert len(set(sum(DRAWS,())))==64
    for keys in DRAWS:
        u = probes(keys)
        assert torch.equal(u,probes(keys)) and torch.equal(u[::2],-u[1::2])
        prod = u[::2]@u[::2].T
        assert (prod-torch.diag(prod.diag())).abs().max()<1e-12
    with pytest.raises(ValueError):
        probes([0]*8)


@pytest.mark.parametrize('seed',SEEDS)
def test_pair_gradient_and_restored_readout(seed,tmp_path):
    torch.set_num_threads(1)
    state = cold(city_profile()['hardware'])
    agent = fresh(seed,'B',state)
    m,_,scale = agent
    mat = m.basis
    assert (mat.T@mat-torch.eye(4)).abs().max()<1e-12
    assert abs(4*m.radius.item()**2-896*scale.sigma**2)<1e-14
    assert mat.reshape(28,32,4).mean(1).abs().max()<1e-12
    first = draw(fresh(seed,'A',state),state,'A',0)[0]
    assert torch.equal(first,draw(agent,state,'B',0)[0])
    assert sum(p.numel() for p in m.parameters() if p.requires_grad)==4
    u = probes(DRAWS[0])
    for i in range(0,8,2):
        a,b = (draw(agent,state,'B',0,j)[1] for j in (i,i+1))
        torch.testing.assert_close(a+b,2*first,rtol=0,atol=1e-14)
    rec = m.ascend(u,[2.]*8)
    assert rec['latent_kl']==0 and not m.a.count_nonzero()
    rec = m.ascend(u,[3.,1.]*4)
    assert rec['latent_kl']==pytest.approx(.5)
    torch.testing.assert_close(m.a, u[::2].sum(0)/u[::2].sum(0).norm())
    assert rec['max_direction_error']<1e-12
    back,_ = save_restore(tmp_path,agent,state,seed,'B',1,'synthetic')
    assert torch.equal(draw(back,state,'B',1)[0],draw(agent,state,'B',1)[0])
    with pytest.raises(ValueError):
        m.ascend(-u.abs(),[1.]*8)
    with pytest.raises(ValueError):
        m.ascend(u,[float('nan')]*8)
