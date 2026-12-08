"""Regression for learned-only dispatch scoring and the measured cost label contract."""
from types import SimpleNamespace

import numpy as np
import torch

from research.S_LEARNED.fit import group_loss, pack
from research.S_LEARNED.ranker import build_policy, candidate_features, FEATURE_NAMES


def test_inference_ranking_disappears_when_parameters_are_zero(tmp_path):
    node_cpu = np.array([10., 20., 13.])
    world = SimpleNamespace(nodes=node_cpu[:, None], stages=np.ones((2, 2)),
                            path_seconds_per_mbit=np.array([[0,.03,.02],[.03,0,.04],[.02,.04,0]]))
    sim = SimpleNamespace(cpu=[None] * 3, w=world, c=SimpleNamespace(services=[[0,1]]),
                          deployment=np.array([[1,1,1],[0,1,1]],dtype=bool))
    req = SimpleNamespace(arrival=SimpleNamespace(service=0),index=0)
    mask = sim.deployment[0].copy()
    obs = np.zeros((3,24),dtype=np.float32)
    obs[:,0] = node_cpu/20
    obs[:,8] = 1
    obs[:,15] = 1
    x = candidate_features(sim,req,obs,mask)
    model = build_policy(327)
    with torch.no_grad():
        np.testing.assert_allclose(model.costs(x), model(torch.from_numpy(x)).numpy(),atol=2e-6)
        for p in model.parameters():
            p.zero_()
    model.freeze()
    np.testing.assert_array_equal(model.costs(x), np.zeros(3))
    mask[0] = False
    assert model.choose(sim,req,obs,mask) == 1
    checkpoint = tmp_path/"model.pt"
    torch.save(dict(seed=327, kind="learned_dispatch_v1",features=list(FEATURE_NAMES),
                    state_dict=model.state_dict()),checkpoint)
    np.testing.assert_array_equal(build_policy(327,checkpoint).costs(x), np.zeros(3))


def test_physical_group_offsets_do_not_change_training_target():
    x = np.ones((3,len(FEATURE_NAMES)),dtype=np.float32)
    costs = np.array([0.025,0.1,0.2])
    packed = pack([(x,costs),(x[:2],costs[:2])])
    shifted = pack([(x,costs+23.),(x[:2],costs[:2]-2.)])
    torch.testing.assert_close(packed[1],shifted[1])
    torch.testing.assert_close(group_loss(packed[1]+25.,packed[1],packed[2]),
                               torch.tensor(0.),rtol=0,atol=1e-8)


def test_frozen_override_receives_raw_observation_of_outcome_checkpoint(monkeypatch):
    from research.S_LEARNED.joint import OutcomeScheduler
    from research.S_LEARNED.ranker import policy_context
    from scripts import exp088_run as timing

    learner = SimpleNamespace(s=OutcomeScheduler(127, SimpleNamespace()))
    obs = np.zeros((3, 24), dtype=np.float32)
    mask = np.ones(3, dtype=bool)
    request = object()

    class Physical:
        def ready(self, item, previous=None):
            adapter = getattr(learner.s, "observe_dispatch", None)
            view = obs if adapter is None else adapter(self, item, obs, mask)
            return learner.s.scheduler(np.random.default_rng(1))(view, mask)

    def choose(sim, item, view, legal):
        assert isinstance(sim, Physical) and item is request
        assert view is obs and legal is mask
        return 2

    monkeypatch.setattr(timing, "ForkableMeasuredSimulator", Physical)
    native = learner.s.observe_dispatch
    with policy_context(learner, SimpleNamespace(choose=choose)):
        assert timing.ForkableMeasuredSimulator().ready(request) == 2
    assert learner.s.observe_dispatch is native and learner.s.actions == 1
