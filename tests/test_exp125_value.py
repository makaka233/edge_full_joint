"""Zero physical GS tests for EXP125 causal scaling and timing equivalence."""
import copy
import numpy as np
import torch
from edge_joint.core_value import FoundationGraphValue,FoundationValue,deployment_capacity_features,known_settlement_liability,FoundationValueV1


def state():
    s=dict(node=torch.zeros(3,28),stage=torch.zeros(2,20),relation=torch.zeros(2,3,8),
        link=torch.zeros(4,3),link_index=torch.tensor([[0,1,1,2],[1,0,2,1]]),
        serial_index=torch.tensor([[0],[1]]),global_features=torch.zeros(30),
        stage_spec=torch.ones(2,2),capacity=torch.full((3,2),4.))
    s['node'][:,0]=torch.tensor([.05,.1,.2]);s['stage'][:,0]=1.;s['stage'][:,16]=.125
    s['relation'][0,0,0]=1;s['relation'][1,0,0]=1
    return s


def test_cpu_lower_bound_uses_known_stage_work_and_capacity():
    s=state();old=s['relation'][...,0];balanced=old.clone();balanced[1,0]=0;balanced[1,2]=1
    f=deployment_capacity_features(s,old);g=deployment_capacity_features(s,balanced)
    assert np.isclose(np.expm1(float(f[0])),4.)
    assert np.isclose(np.expm1(float(g[0])),2.)
    assert f[0]>g[0]


def test_keep_candidate_invariance_and_noop_exact_zero():
    s=state();v=FoundationGraphValue(4);old=s['relation'][...,0];candidate=old.clone();candidate[1,2]=1
    _,q0=v(s,old);_,q1=v(s,candidate)
    assert torch.equal(q0[0],q0[1])
    assert torch.equal(q0[0],q1[0])
    assert not torch.equal(q1[0],q1[1])
    # The structure admits either preference; it does not hard-code RED or KEEP.
    initial=float((q1[1]-q1[0]).detach())
    with torch.no_grad():v.delta_head.weight.neg_()
    _,q2=v(s,candidate)
    assert np.isclose(float((q2[1]-q2[0]).detach()),-initial,atol=1e-7)


def test_popart_preserves_online_target_and_relative_outputs():
    s=state();old=s['relation'][...,0];c=old.clone();c[0,1]=1
    v=FoundationValue(8)
    before=[(m.value(s).detach(),m.q_values(s,c).detach()) for m in (v.online,v.target)]
    v.observe_targets([-100.,-1000.,-300.])
    for m,(bv,bq) in zip((v.online,v.target),before):
        torch.testing.assert_close(m.value(s),bv,rtol=0,atol=6e-5)
        torch.testing.assert_close(m.q_values(s,c),bq,rtol=0,atol=6e-5)
    assert v.moment_count==3
    assert float(v.online.return_scale)>300


def test_factual_update_restore_and_future_target_exclusion():
    s=state();old=s['relation'][...,0];c=old.clone();c[0,1]=1
    v=FoundationValue(3)
    data=[dict(state=s,candidate=c,action=0,target=-100.),dict(state=s,candidate=old,action=1,target=-110.)]
    log=v.update(data)
    assert log['actual_KEEP_samples']==1 and log['actual_REDEPLOY_samples']==1
    assert log['parameter_delta']>0 and v.moment_count==2
    restored=FoundationValue(99);restored.restore(v.state())
    np.testing.assert_array_equal(restored.q_values(s,c),v.q_values(s,c))
    # Merely evaluating a huge unseen target/state cannot update normalizers.
    prior=copy.deepcopy(v.state());v.q_values(s,c);v.value(s)
    assert v.moment_count==prior['moment_count']
    v.update(data);restored.update(data)
    np.testing.assert_array_equal(restored.q_values(s,c),v.q_values(s,c))
    ids=[id(p) for g in v.optimizer.param_groups for p in g['params']]
    assert len(ids)==len(set(ids))


def test_same_count_relocation_changes_q_and_cpu_features():
    s=state();v=FoundationGraphValue(14);a=s['relation'][...,0];b=a.clone();b[1,0]=0;b[1,2]=1
    assert a.sum()==b.sum()
    assert not torch.equal(v.q_values(s,a)[1],v.q_values(s,b)[1])
    assert not torch.equal(deployment_capacity_features(s,a),deployment_capacity_features(s,b))


def test_known_liability_decomposition_and_residual_statistics():
    s=state();s['global_features'][24]=np.log1p(10);s['global_features'][26]=np.log1p(20)
    model=FoundationValue(6);b=float(known_settlement_liability(s))
    assert np.isclose(b,-20/.99,atol=1e-5)
    with torch.no_grad():
        for p in model.online.parameters():p.zero_()
        for p in model.target.parameters():p.zero_()
    assert np.isclose(model.value(s),b)
    np.testing.assert_allclose(model.q_values(s,s['relation'][...,0]),[b,b])
    target=b-4.
    model.update([dict(state=s,candidate=s['relation'][...,0],action=0,target=target)])
    assert abs(model.moment_mean+4)<1e-5
    other=copy.deepcopy(s);other['global_features'][26]=np.log1p(30)
    assert known_settlement_liability(other)<known_settlement_liability(s)
    assert model.value(other)!=model.value(s)


def test_negative_v1_archive_remains_loadable_and_distinct():
    model=FoundationValueV1(3);restored=FoundationValueV1(4);restored.restore(model.state())
    np.testing.assert_array_equal(model.q_values(state(),state()['relation'][...,0]),restored.q_values(state(),state()['relation'][...,0]))
    assert model.state()['arm']!=FoundationValue(3).state()['arm']
