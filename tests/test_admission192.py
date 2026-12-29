import numpy as np
import pytest
import torch
from training.admission192 import weights, Opening
from training.forecast192 import Forecast
from training.session192 import rates


def test_empirical_cold_only():
    rng=np.random.default_rng(1)
    x=rng.integers(3,110,(40,8,2))
    b=rng.random((8,2))
    y=(x*b).sum(-1)
    m=weights(x,y)
    np.testing.assert_allclose(m,b)
    obs=rng.integers(0,5,(32,8,2))
    f=Forecast()
    s=Opening(f,obs,m)
    h=torch.ones(1,8,32,8)
    torch.testing.assert_close(s(h,torch.tensor([8])),f(h,torch.tensor([8])),rtol=0,atol=0)
    np.testing.assert_allclose(s(h[:,:0],torch.tensor([0]))[0].numpy(),rates(obs,b))
    with pytest.raises(ValueError):
        s(h[:,:0],torch.tensor([8]))


def test_no_data_no_prior():
    f=Forecast()
    e=torch.zeros((1,0,32,8))
    z=torch.tensor([0])
    s=Opening(f,None,weights([],[]))
    torch.testing.assert_close(s(e,z),f(e,z),atol=0,rtol=0)
    with pytest.raises(ValueError):
        weights([None],[])
