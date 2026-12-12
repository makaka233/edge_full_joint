import numpy as np
import pytest

from edge_joint.native7200.validation.environment_b_build import inputs,routes
from edge_joint.native7200.validation.environment_b_pair import ROW
from edge_joint.native7200.validation.environment_b_fork import candidate,HARDWARE,paths


@pytest.mark.parametrize("hardware",HARDWARE)
def test_single_move(hardware):
    _,hw,_=inputs(hardware)
    delay=routes(hw)[2]
    x=paths(hw,delay)["chain"][0]
    batch=np.zeros(10,dtype=ROW)
    batch["service"]=np.arange(10)
    hosts=np.zeros((10,3),"u1")
    for i,chain in enumerate(hw["services"]):
        for j,k in enumerate(chain):
            hosts[i,j]=1+np.flatnonzero(x[k])[0]
    old=x.copy()
    y,z=candidate(x,hw,delay,batch,hosts,np.linspace(0,1,32))
    np.testing.assert_array_equal(old,x)
    assert (x!=y).sum()==2
    assert x[z["stage"],z["src"]] and y[z["stage"],z["dst"]]
    assert np.array_equal(y.sum(1),x.sum(1))
    assert np.array_equal(y,candidate(x,hw,delay,batch,hosts,np.linspace(0,1,32))[0])
    with pytest.raises(ValueError,match="No legal"):
        candidate(x,hw,delay,batch[:0],hosts[:0],np.zeros(32))
