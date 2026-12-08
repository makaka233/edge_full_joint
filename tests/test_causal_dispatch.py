from types import SimpleNamespace

import numpy as np
import torch

from edge_d._engine.edge_rl.physics import STransition
from research.S_LATENCY.dispatch import DispatchCost
from research.S_LATENCY.neural import CausalSchedulingAgent


def test_live_score_prior_replay_credit_and_checkpoint_roundtrip():
    ns = SimpleNamespace
    world = ns(nodes=np.array([[10.], [20.]]),
               stages=np.array([[.2, 1.], [.6, 2.], [1., .1]]),
               path_seconds_per_mbit=np.array([[0., .01], [.01, 0.]]))
    sim = ns(w=world, c=ns(services=[[0, 1, 2]]), now=.001,
             deployment=np.array([[1, 1], [1, 0], [0, 1]], bool),
             cpu_allocator='finish_pf', cpu_reference_work=.2, inflight_cpu=np.array([.1, .3]),
             cpu=[ns(jobs={}, capacity=10.), ns(jobs={1: ns(remaining=.5, rate=20.)}, capacity=20., last=0.)])
    req = ns(arrival=ns(service=0), index=0, source=0)
    mask = sim.deployment[0]
    base = np.zeros((2, 24), np.float32)
    base[:, 7] = mask
    rng = torch.get_rng_state()
    agent = CausalSchedulingAgent(20261113)
    assert torch.equal(torch.get_rng_state(), rng)
    obs = agent.observe_dispatch(sim, req, base, mask)
    np.testing.assert_allclose(obs[:, 25], [.111, .131])
    np.testing.assert_allclose(obs[:, 26], [0., .01])
    t = STransition(obs, mask, 1, -.3, obs, mask, True, False, 0, 1, 1, 0)
    assert abs(agent.learning_credit([t])[0].reward + .31) < 1e-7
    assert t.reward == -.3
    x = torch.tensor(obs[None])
    before = agent.team_q(x).detach()
    np.testing.assert_allclose(-before.numpy()[0], DispatchCost().scores(sim, req, base, mask), rtol=1e-6)
    agent.update([t, t])
    after = agent.team_q(x).detach()
    assert not torch.equal(before, after)
    clone = CausalSchedulingAgent(20261113)
    clone.load_state_dict(agent.state_dict())
    assert clone.updates == agent.updates == 1
    assert torch.equal(clone.team_q(x), after)
    assert torch.equal(clone.team_q(x, target=True), agent.team_q(x, target=True))
    # Placement changes can alter the optimal downstream path within the same simulator.
    sim.deployment[1] = [0, 1]
    updated = agent.observe_dispatch(sim, req, base, mask)
    np.testing.assert_allclose(updated[:, 25], [.10, .08])
