from types import SimpleNamespace
import numpy as np
import importlib.util

if importlib.util.find_spec("training.complement192"):
    from training.complement192 import choices, scores, contrasts
else:
    from training.complement192_draft import choices, scores, contrasts


def test_supplement():
    x=np.zeros((22,4),np.uint8)
    x[:,0]=1
    pins=x.copy()
    pins[0,1]=1
    pins[5,3]=1
    s=SimpleNamespace(ram=np.r_[np.ones(22),23,1,1,2],disk=np.r_[np.ones(22),23,1,1,1])
    assert choices(s,pins,x,0)==[(),(1,),(2,),(1,2)]


def test_readout():
    p=scores(np.array([[2.,4.]]),np.ones((1,2)),np.arange(513)/512)
    np.testing.assert_allclose(p['value'],.5+2./3.)


def test_synergy():
    def item(pos,d):
        return dict(add=pos,stable=d<1,peak=12,cost=d,cpu=d,realized=dict(value=d),predicted=dict(value=-d))
    r,s=contrasts([item((),2),item((0,),3),item((3,),4),item((0,3),.8)])
    assert s['rescue']==s['reverse']==s['material']==1
    assert s['pair']['predicted']['sign_ok']==0
    assert abs(r[0]['interaction']+4.2)<1.e-8
