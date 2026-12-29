import importlib.util
import numpy as np
import pytest
from training.agent192 import Response, contextual
if importlib.util.find_spec('training.neteffect192'):
    from training.neteffect192 import convert, response
else:
    from training.neteffect192_draft import convert, response


def test_readout_no_mutation():
    r=Response()
    r.work=True
    r.coef[0,0]=2
    r.table[1]=np.arange(513)
    a=response(r)
    np.testing.assert_array_equal(a.table[1],r.table[1])
    np.testing.assert_array_equal(r.table[0],0.)
    np.testing.assert_allclose(a.table[0],np.expm1(np.arange(513)/256))
    a.table[1,0]=2
    assert r.table[1,0]==0


@pytest.mark.parametrize("k",[0.,-4.,1.e5,1.e-6])
def test_compress_sum_not_parts(k):
    raw=np.zeros((67,5))
    raw[:-1,3]=np.arcsinh(40*k)
    raw[:-1,4]=np.arcsinh(40*3.)
    convert(raw)
    y=contextual(raw,np.ones(len(raw),bool),3)
    np.testing.assert_allclose(y[:-1,3]+y[:-1,5],np.arcsinh(k))
    np.testing.assert_allclose(y[:-1,4]+y[:-1,6],3.)
