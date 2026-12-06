from dataclasses import replace
import pickle

import numpy as np
import pytest
import torch

from edge_d._engine.edge_rl.model import Arrival
from edge_d._engine.edge_rl.physics import Job, Request
from edge_d.placement import decode
from edge_d.replica_marginal import ConditionedReplicaScorer, frozen_s_probabilities, marginal_holding
from edge_d.world import make_world
from edge_joint.adaptive_physics import PeriodSimulator, footprint, switch_cost
from edge_joint.adaptive_training import S_CONDITIONED_DECODER, decode_placement, s_conditioned_strength
from edge_joint.placement_state import DispatchContext, DispatchPanel, counterfactual_s_observation
from edge_s.agent import SchedulingAgent


@pytest.fixture(scope='module')
def fixture():
    env = make_world(20261113, 0)
    latent = np.zeros(8, dtype=np.float32)
    base = decode(env, latent, 127, True, include_optional=False, link_priced=True,
                  stage_controls=np.zeros((env.K, 3))).matrix
    return env, base


def test_counterfactual_matches_original_builder_with_link_and_cpu_backlog(fixture):
    env, base = fixture
    sim = PeriodSimulator(env, base, None, 0, 3, False)
    chain = env.w.c.services[0]
    assert len(chain) > 1
    next_stage = chain[1]
    eligible = (~base[next_stage] & (base.T @ env.spec + env.spec[next_stage] <= env.capacity).all(1))
    chosen = np.flatnonzero(eligible)[0]
    candidate = base.copy()
    candidate[next_stage, chosen] = True
    for group in (sim.cpu, sim.wired):
        for i, resource in enumerate(group):
            resource.jobs[i] = Job((i + 1) * .011, .002, None)
            resource.last = sim.now - .013
    sim.inflight_cpu[:] = np.arange(env.N) / 15.
    old_ids = [list(r.jobs) for r in sim.resources]
    for index in (0, 1):
        request = Request(1, Arrival(sim.now - .034, 47, 3, 0), index=index, source=3)
        obs, mask = sim.observation(request)
        before = DispatchContext.capture(sim, request, obs)
        reconstructed = counterfactual_s_observation(env.w, before, base)
        np.testing.assert_array_equal(reconstructed[0], obs)
        np.testing.assert_array_equal(reconstructed[1], mask)
        rebuilt, legal = counterfactual_s_observation(env.w, before, candidate)
        # Reference only: refresh a second static observation with the original code.
        sim.change_deployment(candidate)
        reference, reference_mask = sim.observation(request)
        np.testing.assert_array_equal(rebuilt, reference)
        np.testing.assert_array_equal(legal, reference_mask)
        if index == 0:
            assert rebuilt[chosen, 12] == 1. and obs[chosen, 12] == 0.
        else:
            assert legal[chosen] and not mask[chosen]
        assert np.any(rebuilt[:, 20:22] != obs[:, 20:22])
        sim.change_deployment(base)
    assert old_ids == [list(r.jobs) for r in sim.resources]
    assert sim.events == sim.decisions == 0 and not sim.heap


class IndexPolicy:
    device = 'cpu'
    version = 1
    resource_q_prior = False

    def __init__(self, prefer_largest=False):
        self.prefer_largest = prefer_largest

    def team_q(self, x):
        if self.prefer_largest:
            return torch.arange(x.shape[1], dtype=x.dtype)[None].expand(x.shape[:2])
        return torch.zeros_like(x[..., 7])


def test_true_epsilon_and_first_legal_tie():
    obs = np.zeros((2, 7, 24), dtype=np.float32)
    obs[0, [2, 4, 5], 7] = 1.
    obs[1, [1, 6], 7] = 1.
    probs, indices = frozen_s_probabilities(IndexPolicy(), obs, .3)
    np.testing.assert_array_equal(indices, [2, 1])
    np.testing.assert_allclose(probs, [[0., 0., .8, 0., .1, .1, 0.], [0., .85, 0., 0., 0., 0., .15]])
    np.testing.assert_allclose(probs.sum(1), 1.)


def test_fixed_context_shift_and_exact_cost_or_insufficient(fixture):
    env, base = fixture
    sim = PeriodSimulator(env, base, None, 0, 1, False)
    for service, chain in enumerate(env.w.c.services):
        stage = chain[0]
        keep = np.flatnonzero(base[stage])[0]
        eligible = np.flatnonzero((np.arange(env.N) > keep) & ~base[stage]
                                  & (base.T @ env.spec + env.spec[stage] <= env.capacity).all(1))
        access = np.flatnonzero(env.w.node_demand()[:, service] > 0.)
        if len(eligible) and len(access):
            break
    node, src = int(eligible[-1]), int(access[0])
    req = Request(10, Arrival(sim.now - .01, 9, src, service), source=src)
    obs, _ = sim.observation(req)
    context = DispatchContext.capture(sim, req, obs)
    demand = env.w.node_demand()
    no_shift = ConditionedReplicaScorer(env, (context,), demand, IndexPolicy())
    _, records = no_shift.score(base, 1.)
    record = next(r for r in records if (r['stage'], r['node']) == (stage, node))
    assert record['chosen_probability'] == record['solo_saving'] == record['cpu_saving'] == record['link_saving'] == 0.
    assert record['estimated_reward'] == -marginal_holding(env)[stage, node]
    assert any(r['status'] == 'missing_stage_or_predecessor_context' and r['estimated_reward'] is None for r in records)
    new = base.copy()
    new[stage, node] = True
    shifted = ConditionedReplicaScorer(env, (context,), demand, IndexPolicy(True))
    response = shifted.compare(base, new)
    assert response.current_id != response.candidate_id
    assert response.stage_node_rate_delta[stage, node] == demand[src, service]
    np.testing.assert_allclose(response.stage_node_rate_delta.sum(1), 0., atol=1e-12)
    assert response.switch == switch_cost(env, base, new)
    assert response.holding_delta == env.cost['holding_weight'] * (footprint(env, new) - footprint(env, base))
    solo_cpu = shifted.cpu_time[stage, keep] - shifted.cpu_time[stage, node]
    solo_wire = (env.w.path_seconds_per_mbit[src, keep] - env.w.path_seconds_per_mbit[src, node]) * env.w.stages[stage, 1]
    assert response.solo_saving == pytest.approx((solo_cpu + solo_wire) * demand[src, service] / demand.sum())
    np.testing.assert_allclose(response.link_visit_rate_delta[stage],
        (env.w.path_incidence[src, node].astype(float) - env.w.path_incidence[src, keep]) * demand[src, service])
    empty = ConditionedReplicaScorer(env, (), demand, IndexPolicy()).compare(base, new)
    assert empty.solo_saving is None and empty.cpu_saving is None and empty.switch == response.switch


def test_panel_passive_capture_and_pickle(fixture):
    env, base = fixture
    agent = SchedulingAgent(127, resource_q_prior=True)
    sim = PeriodSimulator(env, base, agent.scheduler(np.random.default_rng(7)), 0, 1, False)
    panel = DispatchPanel(sim.now, sim.now + 24.)
    sim.s_dispatch_panel = panel
    req = Request(7, Arrival(sim.now - .07, 9, 3, 0), source=3)
    obs, mask = sim.observation(req)  # S interception only. No event ready() call.
    req.destination = agent.scheduler(np.random.default_rng(7))(obs, mask)
    panel.record_action(sim, req)
    restored, = pickle.loads(pickle.dumps(panel)).contexts()
    assert restored.action == req.destination and restored.version == sim.version
    rebuilt, legal = counterfactual_s_observation(env.w, restored, base)
    np.testing.assert_array_equal(rebuilt, obs)
    np.testing.assert_array_equal(legal, mask)
    assert sim.events == sim.decisions == 0 and not sim.heap


def test_separate_zero_origin_still_allows_positive_exploration():
    assert s_conditioned_strength(0., False) == 1.
    assert s_conditioned_strength(0., True) == 0.
    assert s_conditioned_strength(-1., True) == 0.
    assert 0. < s_conditioned_strength(.1, True) < s_conditioned_strength(1., True) < 2.


def test_conditioned_score_changes_admission_at_a_constructed_threshold(fixture):
    from types import SimpleNamespace

    env, base = fixture
    sim = PeriodSimulator(env, base, None, 0, 1, False)

    class KeepBaseNode(IndexPolicy):
        def team_q(self, x):
            stage = torch.round(x[:, 0, 11] * (env.K - 1)).long()
            preferred = torch.as_tensor(base.argmax(axis=1))[stage]
            return (torch.arange(env.N) == preferred[:, None]).to(x.dtype)

    contexts = []
    for service, chain in enumerate(env.w.c.services):
        access = int(np.flatnonzero(env.w.node_demand()[:, service] > 0.)[0])
        for index, stage in enumerate(chain):
            req = Request(stage, Arrival(sim.now - .01, 0, access, service), index=index, source=access)
            obs, _ = sim.observation(req)
            contexts.append(DispatchContext.capture(sim, req, obs))

    # Isolate candidate admission algebra on a synthetic threshold. The old
    # coverage construction ignores latent[4:7], so the base is identical.
    rng = np.random.default_rng(127)
    rng.standard_normal(base.shape)
    logistic = rng.logistic(size=base.shape)
    allowed = ~base & (env.spec[:, None] <= (env.capacity - base.T @ env.spec)[None] + 1e-9).all(2)
    stage, node = np.unravel_index(np.where(allowed, logistic, -np.inf).argmax(), base.shape)
    penalty = np.tanh(marginal_holding(env)[stage, node] / .1)
    action = np.zeros(92)
    action[4], action[5] = 3.5 - logistic[stage, node] + penalty / 2, -.35
    cfg = SimpleNamespace(d_decoder='link-priced', d_actor='structured', period_seconds=24.)
    legacy = decode_placement(cfg, env, action, 127).matrix
    cfg.d_decoder = S_CONDITIONED_DECODER
    result = decode_placement(cfg, env, np.r_[action, 0.], 127,
                              s_agent=KeepBaseNode(), s_contexts=contexts).matrix
    assert legacy[stage, node] and not result[stage, node] and result[base].all()
