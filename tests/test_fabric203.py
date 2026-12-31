"""Whole-system causal invariants. REBUILD203 P19, no policy learning."""
import numpy as np
from simulation.fabric203 import paired
from simulation.envelope203 import SEEDS
from simulation.simple203 import simple
from simulation.world203 import make


def test_matched_systems():
    for seed in SEEDS:
        a,b=paired(seed)
        ref=make(seed,1,'diverse')
        for key in ('p','ram','ssd','r','s','work','cpu','demand','data','inputs'):
            np.testing.assert_array_equal(a[key],ref[key])
        assert (a['routes']!=b['routes']).any()
        np.testing.assert_array_equal(simple(a,seed,False,None)[0],simple(b,seed,False,None)[0])
        assert max(a['supply_audit']['oversubscription'])<=3
        assert a['supply_audit']['whole_cover']


def test_prefix_consistency():
    w=make(2034403,1,'fabric1')
    v=make(2034403,2,'fabric1')
    for k in ('cpu','bw','demand','prop','routes'):
        np.testing.assert_array_equal(w[k],v[k][:len(w[k])])
