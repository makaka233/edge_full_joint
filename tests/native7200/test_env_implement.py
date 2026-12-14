"""ENV_SPEC01 configuration, demand and settlement checks."""
import json
import numpy as np
import pytest

from comparison.env_acceptance import totals
from simulation.demand import EvolvingDemand
from simulation.native.inputs import ENVIRONMENT as E, SERVICES as S
from simulation.native.paths import PROJECT
from simulation.reward import RAM_NODE, SSD_NODE, RAM_STAGE, SSD_STAGE

SPEC = json.loads((PROJECT/'research/ENV_SPEC01/spec.json').read_text(encoding='utf8'))


def test_catalogue_and_topology():
    assert {k: SPEC['catalogue'][k] for k in S} == S
    assert len(set(c['name'] for c in S['classes'])) == 10
    assert sum(map(len, S['services'])) == 28
    for i,c in enumerate(S['classes']):
        assert c['id'] == i and len(c['steps']) == len(S['services'][i])
    for k in ('cpu', 'ram_node', 'ssd_node', 'ap_mbps'):
        assert E[k] == SPEC['network'][k]
    rates = np.array(E['directed_bandwidth_mbps']).reshape(52,2)
    links = [[a,b,*r] for (a,b,_),r in zip(E['edges'],rates)]
    assert links == SPEC['network']['links']
    size = [(RAM_STAGE[c].sum(), SSD_STAGE[c].sum()) for c in S['services']]
    whole = np.array([(RAM_NODE>=m) & (SSD_NODE>=d) for m,d in size])
    assert np.nonzero(~whole.any(axis=0))[0].tolist() == [5,11,19,31]
    assert np.dot(whole.any(axis=0), E['cpu']) == 228
    assert all(np.any((RAM_STAGE<=RAM_NODE[i]) & (SSD_STAGE<=SSD_NODE[i]))
               for i in range(32))


def test_profile_fields_initialization_and_redraw():
    d = EvolvingDemand(126301)
    assert d.profile == 'normal' and d.rate_scale == 1.
    for name,x in d.cfg.items():
        spec = SPEC['demand']['stress' if name.endswith('_log_sd') else 'normal']
        assert x == spec[name]
    original = []
    for _,name,due,values in d.fields:
        lo,hi = SPEC['demand']['normal'][name+'_multiplier']
        assert np.all((lo<=values) & (values<=hi))
        original.append(values.copy())
        due.fill(0.)
    d._intensity(0.)
    for (_,name,due,values),before in zip(d.fields,original):
        lo,hi = SPEC['demand']['normal'][name+'_multiplier']
        assert np.all((lo<=values) & (values<=hi))
        assert np.all(due>0) and np.all(before!=values)
    with pytest.raises(ValueError):
        EvolvingDemand(126301, profile='other')


def test_original_stress_counts_and_chunk_independence():
    d = EvolvingDemand(7401, profile='stress')
    expected = np.load(PROJECT/'runs/results/D04/run01/closed_counts.npz')['7401'][0]
    d.read(0,7200)
    np.testing.assert_array_equal(d.counts, expected)
    a,b = EvolvingDemand(7401), EvolvingDemand(7401, profile='normal')
    assert a.identity == b.identity != d.identity
    one = a.read(0,600)
    split = np.concatenate([b.read(0,240), b.read(240,600)])
    np.testing.assert_array_equal(one,split)


def test_incomplete_class_has_no_published_latency():
    hist = np.array([0,0,0,1,1])
    x = np.array([3,2,.007,.001,.002,.001,.003])
    incomplete = totals(x,hist)
    assert incomplete['outstanding'] == 1
    assert incomplete['mean_ms'] is incomplete['p95_ms_bin'] is incomplete['p99_ms_bin'] is None
    x[0] = 2
    full = totals(x,hist)
    assert full['mean_ms'] == 3.5
    assert full['p95_ms_bin'] == full['p99_ms_bin'] == 4
    with pytest.raises(AssertionError):
        totals(x,hist+1)
