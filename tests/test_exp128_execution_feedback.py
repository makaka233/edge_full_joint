import numpy as np
import pytest
import torch

from edge_d.world import make_world
from edge_joint import adaptive_training as at, joint_timing as jt, matched_service as ms
from edge_joint.placement_state import execution_feedback


def test_d_initialization_identity_and_feedback_is_trainable():
    args=dict(arm='multi',configuration_seed=20261113)
    old = ms.Learners(20360128, **args)
    new = ms.Learners(20360128, execution_feedback=True, **args)
    env = make_world(20360128, 0)
    base = torch.rand(28,32,39)
    feedback = torch.rand(28,32,9)
    assert torch.equal(old.d.mean_from_features(base),new.d.mean_from_features(base,feedback))
    assert new.d.mean_from_features(base,feedback).shape==(92,)
    w=(new.d.global_feedback.weight,new.d.stage_feedback.weight)
    assert all(grad.abs().sum()>0 for grad in torch.autograd.grad(new.d.mean_from_features(base,feedback).sum(),w))
    with torch.no_grad():
        active=at.decode_placement(new.cfg,env,new.d.mean_from_features(base,feedback).numpy(),128).matrix
        old_matrix=at.decode_placement(old.cfg,env,old.d.mean_from_features(base).numpy(),128).matrix
    np.testing.assert_array_equal(active,old_matrix)
    assert active.any(1).all() and active.shape==(28,32) and active.dtype==bool
    assert np.all(active.T@env.spec<=env.capacity+1e-8)
    z=new.state()
    restored=ms.Learners(20360128,execution_feedback=True,**args)
    restored.restore(z)
    assert restored.hashes()==new.hashes()
    np.testing.assert_array_equal(restored.drng.normal(size=92),new.drng.normal(size=92))
    with pytest.raises(ValueError,match='execution contract'):
        old.restore(z)


def test_delayed_credit_is_conserved_with_keeping_and_final_deadline():
    gamma=.99
    rows=[dict(holding_cost=c,switch_cost=s,delay_cost=d) for c,s,d in
          ((.1,.02,3.),(.14,0.,2.),(.16,.02,9.))]
    release=[jt.release_credit(row,rows[i-1] if i else None,i==2,gamma) for i,row in enumerate(rows)]
    assert release[0][2]==0.
    assert release[1][2]==3.
    assert release[-1][2]==11.
    assert sum(r[0]*gamma**i for i,r in enumerate(release))==pytest.approx(
        -sum(sum(row.values())*gamma**i for i,row in enumerate(rows)))
    assert sum(cost+delay for _,cost,delay in release)==pytest.approx(sum(sum(r.values()) for r in rows))


def test_rejected_candidate_has_no_policy_gradient():
    a=torch.tensor(1.,requires_grad=True)
    keep=jt.adopted_score(a,False,.13)
    change=jt.adopted_score(a,True,.2)
    assert keep is None
    assert torch.autograd.grad(change,a)[0]==5.
    with pytest.raises(ValueError):
        jt.adopted_score(a,True,0.)


def test_feedback_features_require_observed_dispatch_and_are_causal():
    env=make_world(20360128,0)
    d=env.w.node_demand()
    empty=execution_feedback(env,None,d,0)
    assert empty.shape==(28,32,9) and empty.count_nonzero()==0
    selected=np.zeros((28,32),dtype=int);selected[0,0]=3
    matrix=np.zeros_like(selected,dtype=bool);matrix[0,0]=True
    row=dict(active_matrix=at.matrix_hex(matrix),dispatch_counts_by_stage_node=selected,start=0.,end=24.,
        cpu=[dict(work_served=0.,work_pending=0.)]*env.N,
        wired=[dict(utilization=0.)]*len(env.w.directed),feedback_demand=d.tolist(),s_policy_version=4)
    fx=execution_feedback(env,row,d,5)
    assert fx[0,0,0]==1. and fx[0,0,1]>0
    assert fx[0,1,0]==0. and fx[0,1,1]==0.
    assert fx[0,1,-1]==.5
    assert torch.equal(fx,execution_feedback(env,{**row,'future_reward':float('nan')},d,5))
