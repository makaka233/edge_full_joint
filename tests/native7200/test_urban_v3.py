"""Isolation of the sealed replay and accuracy gate. No native simulation."""
import pytest
import torch
from scipy import optimize
from edge_joint.native7200.validation import urban_v3 as v
from edge_joint.native7200.validation.urban_v3_step import candidate
from edge_joint.native7200.validation.urban_value_step import fresh


def test_locked_identity():
    ok = dict(status='CERTIFIED',objective=1,matrix_sha256='a',latent_sha256='b')
    assert v.repeat_ok(ok, ok)
    for k,val in dict(status='FAILED',objective=2,matrix_sha256='c',latent_sha256='d').items():
        assert not v.repeat_ok(ok,dict(ok,**{k:val}))


def test_uniform_gate_before_physics(tmp_path, monkeypatch):
    state = v.cold(v.city_profile()['hardware'])
    orig = fresh(15,state)
    row = candidate(15,state)
    with torch.no_grad():
        x = orig[0].scores(state).double()
        y = row[0].scores(state)
    assert torch.equal(x,y)
    learners = {(15,'I'):orig, (15,'B'):row}
    scores = {(15,'I'):x, (15,'B'):y}
    values = []

    def timeout(*args, options, **kwargs):
        values.append(options['mip_rel_gap'])
        return optimize.OptimizeResult(status=1,success=False,message='Time limit')

    monkeypatch.setattr(optimize,'milp',timeout)
    with pytest.raises(RuntimeError,match='No common'):
        v.bounded(tmp_path,v.city_profile()['hardware'],learners,scores)
    assert values==[i for i in v.BoundedDensityHead.gaps for _ in range(2)]
    assert len(list(tmp_path.glob('level*json')))==3


def test_registered_inputs():
    hw = v.city_profile()['hardware']
    for plan in [dict(gap=.001,actions={}),
                 dict(gap=.0001,actions={str(d):{} for _,_,d in v.TEST},evidence=[])]:
        with pytest.raises(ValueError):
            v.unpack(plan,hw)
    assert len(v.TEST)==2 and len(v.SEEDS)==2 and v.POLICIES=='IAB'
