import importlib.util
import pytest
import torch
if importlib.util.find_spec('training.geometry192'):
    from training.geometry192 import split
else:
    from training.geometry192_draft import split


def test_kl_chain():
    p=torch.tensor([[.2,.3,0.,0.,.5],[0.,0.,.1,.9,0.]],dtype=torch.float64)
    q=torch.tensor([[.1,.1,0.,0.,.8],[0.,0.,.8,.2,0.]],dtype=torch.float64)
    z=split(p.log(),q.log(),2)
    def kl(v,w):
        return sum(i*torch.log(torch.tensor(i/j,dtype=torch.float64)).item() for i,j in zip(v,w))
    assert z['row_kl']==pytest.approx(kl([.5,.5],[.2,.8]))
    assert z['node_kl']==pytest.approx(.5*kl([.4,.6],[.5,.5])+kl([.1,.9],[.8,.2]))
    assert z['kl']==pytest.approx(z['row_kl']+z['node_kl'])
    assert z['free']==2 and z['dominant']==0


def test_kl_forced_and_tiny():
    p=torch.tensor([[-torch.inf,-torch.inf,0.],[0.,-1800.,-torch.inf]],dtype=torch.float64)
    q=p.clone()
    q[1]=torch.tensor([-1800.,0.,-torch.inf])
    z=split(p,q,2)
    assert z['kl']==z['node_kl']==1800. and z['row_kl']==0.
    assert z['dominant']==z['free']==1
    q[0,1]=0.
    with pytest.raises(ValueError):
        split(p,q,2)
