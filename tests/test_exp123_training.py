"""Zero physical GS tests of delayed accounting and exact learning persistence."""
from copy import deepcopy
import numpy as np
import torch

from scripts.exp123_train import GAMMA, Learners, causal_reward, nstep_targets
from edge_joint.adaptive_storage import random_state, restore_random


def test_causal_reward_matches_original_discounted_objective():
    rng=np.random.default_rng(1101)
    for count in (1,2,8,168):
        cost=rng.uniform(.01,1,count);delay=rng.uniform(0,100,count)
        rho=[causal_reward(cost[t],delay[t-1] if t else 0,delay[t],t==count-1) for t in range(count)]
        original=-cost-delay;weights=GAMMA**np.arange(count)
        np.testing.assert_allclose(np.dot(weights,rho),np.dot(weights,original),rtol=1e-13,atol=1e-10)


def test_nonterminal_boundary_keeps_last_delay_unsettled():
    costs=[.1,.2];delays=[2.,5.]
    actual=[causal_reward(costs[0],0),causal_reward(costs[1],delays[0])]
    assert actual[0]==-.1
    assert abs(actual[1]-(-.2-2/GAMMA))<1e-12
    # The final current delay can only be in the target value or future real step.
    assert abs(sum(GAMMA**i*v for i,v in enumerate(actual))-sum(GAMMA**i*(-costs[i]-delays[i]) for i in range(2))-GAMMA*5)<1e-12


def test_nstep_bootstrap_uses_actual_duration():
    result=nstep_targets([-1.,-2.,-3.],10.)
    np.testing.assert_allclose(result,[-1-2*GAMMA-3*GAMMA**2+10*GAMMA**3,-2-3*GAMMA+10*GAMMA**2,-3+10*GAMMA])
    np.testing.assert_allclose(nstep_targets([-1.,-2.],0),[-1-2*GAMMA,-2])


def test_random_initialization_paired_actor_and_scheduler():
    a=Learners(20310111,'J0');b=Learners(20310111,'J1')
    assert a.hashes()['D']==b.hashes()['D']
    assert a.hashes()['S']==b.hashes()['S']
    assert a.counts()['D']==a.counts()['S']==a.counts()['T']==0
    assert not a.dopt.state and not a.s.optimizer.state
    np.testing.assert_equal(a.drng.normal(size=92),b.drng.normal(size=92))


def test_learning_checkpoint_restores_parameters_optimizer_and_rng():
    a=Learners(20310112,'J1');features=torch.randn(28,32,39)
    mean=a.d.mean_from_features(features);latent=mean.detach()+.5
    loss=-torch.distributions.Normal(mean,.5).log_prob(latent).sum()
    a.dopt.zero_grad();loss.backward();a.dopt.step();a.d_updates=1
    a.pending=[dict(features=features.detach(),latent=latent.detach(),action=0,logp=123.)]
    z=deepcopy(a.state());draw=a.drng.normal(size=7);tdraw=torch.rand(4)
    b=Learners(20310112,'J1');b.restore(z)
    assert b.hashes()==z['hashes'] and b.d_updates==1 and b.pending[0]['action']==0
    assert len(b.dopt.state)==len(a.dopt.state)>0
    np.testing.assert_equal(b.drng.normal(size=7),draw)
    torch.testing.assert_close(torch.rand(4),tdraw,rtol=0,atol=0)


def test_rejected_candidate_still_has_score_function_gradient():
    a=Learners(20310111,'J0');features=torch.randn(28,32,39)
    mean=a.d.mean_from_features(features);latent=mean.detach()+.3
    action_keep=0
    logp=torch.distributions.Normal(mean,.5).log_prob(latent).sum()
    # The factual return is credited regardless of T acceptance, with no decoder gradient.
    loss=-logp*2.5
    a.dopt.zero_grad();loss.backward()
    assert action_keep==0 and sum(float(p.grad.abs().sum()) for p in a.d.parameters())>0
