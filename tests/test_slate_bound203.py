"""Test a proof inequality independently of any placement policy."""
import numpy as np
from simulation.envelope203 import floor


def test_footprint_and_discount():
    # On either host each stage fits but their sum does not.
    routes=np.zeros((2,2,2),int)
    routes[0,1,0]=routes[1,0,1]=1
    w=dict(ram=np.ones(2),ssd=np.ones(2),r=np.array([.6,.6]),s=np.array([.2,.2]),
           work=np.full((2,2),.1),p=np.ones(2),cpu=np.ones((48,2))*4,
           routes=routes,bw=np.full((48,2),10.),data=np.array([1.,0.]),offset=[0,2])
    weights=[np.full((48,8),1./8)]
    x=[np.ones((2,2),int)]
    bare=floor(w,weights,x,np.zeros(4),0.)[0][0]
    assert abs(bare-48*.2)<1.e-9
    for d in [0.,.25,.5]:
        k=48*(.2+(1.-d)*.1)
        for prices in (np.zeros(8),np.arange(8)*.0001):
            charged,base=floor(w,weights,x,prices,0.,resident=True,wire_discount=d)
            np.testing.assert_allclose(base,[k])
            np.testing.assert_allclose(charged,[k])
    # Both stages fit, now the optimum can collocate and avoid transfer.
    w['ram'][:]=2.
    np.testing.assert_allclose(floor(w,weights,x,np.zeros(8),0.,resident=True)[0],[bare])
