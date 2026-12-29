import json

import torch
from torch import nn

from training.transfer192 import LAST, match, moved, plan


def test_bracket():
    class Geometry:
        def __init__(self,actor):
            self.old=actor.weight.detach().clone()

        def mean(self,x):
            a=self.old.log_softmax(1)
            b=x.weight.detach().log_softmax(1)
            return float((a.exp()*(a-b)).sum())

    net=nn.Linear(4,1,bias=False).double()
    c=Geometry(net)
    d=torch.tensor([1.,-.5,0.,1.],dtype=torch.float64)
    n=moved(net,d)
    m,r=match(net,n,-d,c)
    assert torch.equal(net.weight,c.old)
    assert abs(r['target']-c.mean(m))<1.e-5*c.mean(n)
    assert (net.weight.detach()-m.weight.detach()).flatten()@d<0


def test_source_indices():
    data=[json.dumps(dict(update=i,pair=[dict(severe=[i in [385,400,511,512]])]))+'\n'
          for i in range(1,LAST+2)]
    sick,ctrl=plan([line.encode() for line in data])
    assert sick==[385,400,511]
    assert len(ctrl)==len(set(ctrl))==12 and min(ctrl)>385 and max(ctrl)<511
    assert not set(ctrl).intersection(sick)
