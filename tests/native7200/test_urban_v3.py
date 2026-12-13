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


def test_archived_action_gate_and_drift():
    import json
    from copy import deepcopy

    hw = v.city_profile()['hardware']
    locked = v.ROOT/'run/locked.json'
    seal = json.loads(v._sealed(v.ROOT/'interrupted.json',v.INTERRUPTED))
    plan = json.loads(v._sealed(locked,seal['hashes']['locked.json']))
    groups = v.unpack(plan,hw)
    assert [len(items) for _,items,_ in groups]==[12,12]
    for key, value in [('policy','B'),('draw',123),('action_sha256','bad')]:
        broken = deepcopy(plan)
        broken['actions']['20271401']['s15_I_mean']['tag'][key] = value
        with pytest.raises(ValueError,match='locked'):
            v.unpack(broken,hw)


def test_public_evidence_identity():
    from edge_joint.native7200.validation import urban_v3_report as report
    from edge_joint.native7200.validation import urban_v3_audit as audit

    physical = v.ROOT/'physical'
    audit.verify_files(physical,audit.read(physical/'receipt.json')['hashes'],False)
    observed = report._read(physical)
    pairs, services, stages = report._compare(observed)
    assert (len(pairs),len(services),len(stages))==(24,240,672)
    assert all(p['changed_bits']==2*p['same_stage_moves']+p['count_changes'] for p in pairs)
    for pair in pairs:
        matched = [r for r in services if all(r[k]==pair[k] for k in
                   ('seed','demand','mode','comparison'))]
        assert sum(x['timeouts'] for x in matched)==pair['timeouts']
        assert abs(sum(x['weighted_ms'] or 0 for x in matched)-pair['penalized_ms'])<1e-7
