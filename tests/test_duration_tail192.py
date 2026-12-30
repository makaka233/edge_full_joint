import numpy as np
import pytest

from research.REBUILD192.duration_tail import bounds


def test_boundaries():
    h=np.zeros(32768,dtype=np.int64)
    h[(24+7)*512]=2
    h[(24+6)*512]=1
    h[0]=1
    report=bounds(h,320.+1.e-8)
    t=report["tail"][128]
    assert t["count"]==2 and t["fraction"]==.5
    assert t["contribution"][0]==64. and t["contribution"][1]>64.
    assert t["cost_share"][0]<.8<t["cost_share"][1]


@pytest.mark.parametrize("case",["clipped","missing","low","high"])
def test_unresolved_histogram(case):
    h=np.zeros(32768,dtype=np.int64)
    h[24*512]=int(case!="missing")
    h[-1]=int(case=="clipped")
    with pytest.raises((ValueError,AssertionError,RuntimeError)):
        bounds(h,{"low":.5,"high":2.}.get(case,1.))
