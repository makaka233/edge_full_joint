import numpy as np
import pytest

from edge_joint.native7200.validation.environment_b_build import inputs,routes
from edge_joint.native7200.validation.environment_b_transfer import paths,HARDWARE


@pytest.mark.parametrize("key",HARDWARE)
def test_controls(key):
    _,hw,_=inputs(key)
    m=paths(hw,routes(hw)[2])
    a,b=m["base"][0],m["chain"][0]
    heads=[s[0] for s in hw["services"]]
    assert np.array_equal(a[heads],b[heads])
    assert np.array_equal(a.sum(1),b.sum(1))
    def overlap(x):
        return sum((x[i]&x[j]).sum() for s in hw["services"] for i,j in zip(s,s[1:]))
    assert overlap(b)>overlap(a)
    for t,x in enumerate(m["clock"]):
        np.testing.assert_array_equal(x,m["office" if 5<=t<9 else "base"][t])
    for chain in hw["services"]:
        for i,j in zip(chain,chain[1:]):
            assert hw["output_Mbit"][i]==hw["input_Mbit"][j]


def test_unknown_hardware_fails():
    with pytest.raises(ValueError,match="Unregistered"):
        inputs(0)
