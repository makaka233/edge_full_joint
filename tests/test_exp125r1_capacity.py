"""Zero physical GS: original legal set, optimization and unit checks."""
import itertools

import numpy as np
import pytest

from edge_joint.joint_action_design import (decode_capacity_scores,workload_area_proxy,
    evaluate_capacity_layout,diagnose_legal_cpu_opportunity)


def small():
    return dict(relative_scores=np.array([[.3,-.3],[-.2,.2]]),marginal=np.array([.1,-.2]),
        curvature=np.array([.3,.4]),stage_resources=np.ones((2,2)),node_capacity=np.full((2,2),3.),
        work_rate=np.array([1.6,1.6]),cpu_capacity=np.array([2.,2.]),stage_job_work=np.array([.2,.3]))


def test_global_optimum_matches_exhaustive_legal_layouts():
    args=small();result=decode_capacity_scores(**args);best=-np.inf;bestx=None
    for bits in itertools.product((0,1),repeat=4):
        x=np.asarray(bits).reshape(2,2)
        if not x.any(1).all():continue
        flow=evaluate_capacity_layout(x,args['work_rate'],args['cpu_capacity'],args['stage_job_work'])
        count=x.sum(1);utility=(args['relative_scores']*x).sum()+np.sum(args['marginal']*count-args['curvature']*count*(count-1)/2)
        value=utility-flow['cost']
        if value>best:best=value;bestx=x
    assert result.objective==pytest.approx(best,abs=1e-7)
    np.testing.assert_equal(result.matrix,bestx)


def test_unavoidable_overload_remains_legal_and_finite():
    a=small();a['work_rate']=np.array([10.,10.]);result=decode_capacity_scores(**a)
    assert result.cpu_rho>1 and np.isfinite(result.objective)
    assert result.matrix.any(1).all()


def test_score_changes_locations_and_marginals_change_counts():
    a=small();a['relative_scores']=np.array([[30.,-30.],[-30.,30.]])
    one=decode_capacity_scores(**a)
    a['relative_scores']=-a['relative_scores'];other=decode_capacity_scores(**a)
    assert (one.matrix!=other.matrix).any()
    a['relative_scores']*=0;a['marginal']=np.array([10.,10.])
    many=decode_capacity_scores(**a)
    a['marginal']=np.array([-10.,-10.]);few=decode_capacity_scores(**a)
    assert many.matrix.sum()>few.matrix.sum()


def test_common_score_bias_does_not_change_action():
    a=small();x=decode_capacity_scores(**a).matrix
    a['relative_scores']+=.01
    np.testing.assert_equal(x,decode_capacity_scores(**a).matrix)


def test_reference_burst_work_units_and_fluid_integral():
    d=np.array([2.]);cpu=np.array([1.]);b=np.array([0.]);w=np.array([0.])
    p=workload_area_proxy(np.array([[2.]]),d,cpu,b,w)
    assert p['area'][0]==pytest.approx(24**2/2)
    assert p['seconds']==pytest.approx(6.)
    # Physical CU unit rescaling leaves the workload-time proxy unchanged.
    p2=workload_area_proxy(np.array([[20.]]),d*10,cpu*10,b,w*10)
    assert p2['seconds']==pytest.approx(p['seconds'])


def test_near_capacity_risk_is_not_scaled_linear_overload():
    low=workload_area_proxy(np.array([[.2]]),np.array([1.]),np.array([1.]),np.zeros(1),np.array([.2]))
    high=workload_area_proxy(np.array([[.95]]),np.array([1.]),np.array([1.]),np.zeros(1),np.array([.2]))
    assert high['cost']>low['cost']>0  # both have zero original overload penalty


def test_midpoint_integral_has_explicit_one_kink_error_bound():
    for load in (.01,.5,.95,1.,1.1,5.):
        p=workload_area_proxy(np.array([[load]]),np.array([1.]),np.array([1.]),np.zeros(1),np.array([.2]))
        assert np.all(p['quadrature_area_error']>=-1e-10)
        assert np.all(p['quadrature_area_error']<=p['quadrature_area_error_bound']+1e-10)
        fine=workload_area_proxy(np.array([[load]]),np.array([1.]),np.array([1.]),np.zeros(1),np.array([.2]),quadrature_points=2400)
        assert abs(fine['seconds']-p['exact_seconds'])<1e-5


def test_offline_opportunity_is_original_legal_minmax():
    a=small();r=diagnose_legal_cpu_opportunity(a['stage_resources'],a['node_capacity'],a['work_rate'],a['cpu_capacity'])
    assert r['success'] and r['rho']==pytest.approx(.8)
    assert r['matrix'].any(1).all()


def test_invalid_physical_inputs_rejected():
    a=small();a['stage_job_work']=np.array([-1.,.1])
    with pytest.raises(ValueError):decode_capacity_scores(**a)


def test_every_small_legal_layout_remains_representable():
    a=small();curve=a['curvature']
    # Full-range learned preferences can still select *every* original legal
    # action, including overload. No CPU action has become infeasible.
    for bits in itertools.product((0,1),repeat=4):
        target=np.asarray(bits).reshape(2,2)
        if not target.any(1).all():continue
        linear=1000.*np.where(target,1.,-1.)
        a['relative_scores']=linear
        a['marginal']=linear.mean(1)+curve*(target.sum(1)-.5)
        np.testing.assert_equal(decode_capacity_scores(**a).matrix,target)


def test_new_policy_preserves_distribution_logprob_and_rng_restore():
    import torch
    from edge_joint.core_deployment import FoundationPlacementPolicy,CoordinatedPlacementPolicy
    from tests.test_exp125_deployment import fixture
    state=fixture();state['stage'][:,0]=torch.tensor([.1,.2,.3])
    old=FoundationPlacementPolicy(7,stages=3,nodes=5)
    new=CoordinatedPlacementPolicy(7,stages=3,nodes=5)
    rng=np.random.default_rng(17);saved=rng.bit_generator.state
    a=old.sample(state,rng);rng.bit_generator.state=saved;b=new.sample(state,rng)
    torch.testing.assert_close(a['latent'],b['latent'],rtol=0,atol=0)
    torch.testing.assert_close(a['log_prob'],b['log_prob'],rtol=0,atol=0)
    assert not b['latent'].requires_grad and not b['score'].requires_grad
    layout=new.decode(b,state);assert layout.matrix.any(1).all()
    (-b['log_prob']).backward()
    assert new.marginal_bias.grad.abs().sum()>0


def test_real_optimizer_parameter_change_reaches_legal_action_mapping():
    import torch
    from edge_joint.core_deployment import CoordinatedPlacementPolicy
    from tests.test_exp125_deployment import fixture
    state=fixture();state['stage'][:,0]=torch.tensor([.1,.2,.3])
    model=CoordinatedPlacementPolicy(7,stages=3,nodes=5)
    draw=model.sample(state,np.random.default_rng(17));before=model.decode(draw,state)
    # Deliberate interface gradient; NOT an empirical reward or learning claim.
    optimizer=torch.optim.SGD([model.marginal_bias],lr=20.)
    optimizer.zero_grad();(-model.marginal_bias.sum()).backward();optimizer.step()
    after=model.decode(model.sample(state,np.random.default_rng(17)),state)
    assert after.matrix.sum()>before.matrix.sum()
