from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import torch

from research.S_LEARNED.collect import Trial
from research.S_LEARNED.joint import COLD_GROUPS, COLD_TEMPERATURE, COLD_UPDATES, OutcomeScheduler
from research.S_LEARNED.ranker import FEATURE_NAMES, request_gumbels


def dispatch_fixture():
    cpu = np.array([2., 3., 5., 8., 121.])
    trial = object.__new__(Trial)
    trial.cpu = [None] * len(cpu)
    trial.w = SimpleNamespace(nodes=cpu[:,None], stages=np.ones((1,2)), traffic_key=618)
    trial.c = SimpleNamespace(services=[[0]])
    trial.deployment = np.array([[True, False, True, False, True]])
    trial.focal_action = None
    trial.sample_times = []
    mask = trial.deployment[0]
    obs = np.zeros((len(mask),24), dtype=np.float32)
    obs[:,0] = cpu/20
    obs[:,8] = 1
    return trial, mask, obs


def request(rid):
    arrival = SimpleNamespace(time=rid/19., user=rid%44, access=rid%5, service=0)
    return SimpleNamespace(id=rid, index=0, arrival=arrival)


def test_initial_probabilities_are_exchangeable_and_reproduced_by_frozen_and_counterfactual_paths():
    model = OutcomeScheduler(20261113, SimpleNamespace(), cold_start=True)
    trial, mask, obs = dispatch_fixture()
    trial.continuation_model = model.online
    native = model.scheduler(np.random.default_rng(1203))
    assert model.online.cold_temperature == COLD_TEMPERATURE
    x = np.random.default_rng(14).normal(size=(30,len(FEATURE_NAMES))).astype("float32")
    np.testing.assert_array_equal(model.online.costs(x), np.zeros(len(x)))
    hist = np.zeros(len(mask),dtype=int)
    for rid in range(3000):
        r = request(rid)
        if rid < 40:
            view = model.observe_dispatch(trial, r, obs, mask)
            chosen = native(view, mask)
            trial.current = r
            assert chosen == trial.choose(obs,mask) == model.online.choose(trial,r,obs,mask)
            assert chosen == native(view,mask)
        g = request_gumbels(model.seed,trial,r,len(mask))
        legal = np.flatnonzero(mask)
        hist[legal[np.argmax(g[legal])]] += 1
    assert np.all(np.abs(hist[mask]-1000) < 100)
    assert not hist[~mask].any()


def test_evidence_gates_annealing_and_exact_weighted_resume():
    s = OutcomeScheduler(3, SimpleNamespace(), cold_start=True)
    rng = np.random.default_rng(14)
    s.history.append((rng.normal(size=(4,len(FEATURE_NAMES))).astype("f"), np.array([0.,.2,.4,.8])))
    s.groups_measured = COLD_GROUPS
    s.update_temperature()
    assert s.online.cold_temperature == COLD_TEMPERATURE
    initial = deepcopy(s.online.state_dict())
    s.update_from_interventions()
    assert not torch.equal(initial["output.weight"], s.online.output.weight)
    assert s.online.cold_temperature == COLD_TEMPERATURE*(1-1/COLD_UPDATES)
    resumed = OutcomeScheduler(3, SimpleNamespace(), cold_start=True)
    resumed.load_state_dict(deepcopy(s.state_dict()))
    assert resumed.online.cold_temperature == s.online.cold_temperature
    assert resumed.update_from_interventions() == s.update_from_interventions()
    s.updates = COLD_UPDATES
    s.groups_measured = COLD_GROUPS//2
    s.update_temperature()
    assert s.online.cold_temperature == COLD_TEMPERATURE/2
    s.groups_measured = COLD_GROUPS
    s.update_temperature()
    trial, mask, obs = dispatch_fixture()
    view = s.observe_dispatch(trial,request(1),obs,mask)
    legal = np.flatnonzero(mask)
    winner = legal[np.argmin(s.online.costs(view[legal,24:-1]))]
    assert s.online.cold_temperature == 0 and s.scheduler(rng)(view,mask) == winner
    assert "cold_start" not in OutcomeScheduler(3,SimpleNamespace()).specification()


def test_resident_sampling_probability_and_frozen_continuation_match():
    trial, mask, obs = dispatch_fixture()
    legal = np.flatnonzero(mask)
    obs[legal,1] = [0, .1, .3]  # Native observation encodes resident jobs divided by ten.
    model = OutcomeScheduler(23, SimpleNamespace(), cold_start=True)
    trial.continuation_model = model.online
    hist = np.zeros(3, dtype=int)
    native = model.scheduler(np.random.default_rng(1))
    first = model.observe_dispatch(trial, request(0), obs, mask)
    measures = first[legal, 24:-1]
    np.testing.assert_allclose(model.online.sampled_costs(measures,np.zeros(3)),
                               COLD_TEMPERATURE*np.log([1.,2.,4.]))
    for rid in range(2400):
        r = request(rid)
        noise = request_gumbels(model.seed,trial,r,len(mask))[legal]
        j = int(np.argmin(model.online.sampled_costs(measures,noise)))
        hist[j] += 1
        if rid < 30:
            trial.current = r
            view = model.observe_dispatch(trial,r,obs,mask)
            assert legal[j] == native(view,mask) == model.online.choose(trial,r,obs,mask) == trial.choose(obs,mask)
    np.testing.assert_allclose(hist/hist.sum(), np.array([4.,2.,1.])/7., atol=.04)

    # Exposure to queue lengths is transient. Once mature, even nonzero noise cannot affect an action.
    model.groups_measured, model.updates = COLD_GROUPS, COLD_UPDATES
    model.update_temperature()
    np.testing.assert_array_equal(model.online.sampled_costs(measures,np.array([3e7,-5e8,84.])),
                                  model.online.costs(measures))
    assert measures.shape[1] == len(FEATURE_NAMES)


def test_historical_uniform_cold_checkpoint_has_no_queue_weight():
    a = OutcomeScheduler(18, SimpleNamespace(), cold_start=True, cold_sampling="uniform")
    state = deepcopy(a.state_dict())
    state["outcome_ranker"].pop("cold_sampling")
    b = OutcomeScheduler(18, SimpleNamespace(), cold_start=True, cold_sampling="uniform")
    b.load_state_dict(state)
    features = np.zeros((4,len(FEATURE_NAMES)),dtype=np.float32)
    features[:,5] = [0.,2.,18.,99.]
    np.testing.assert_array_equal(b.online.sampled_costs(features,np.zeros(4)), np.zeros(4))
    assert b.specification()["cold_sampling"] == "uniform"


def test_native_restore_switches_uniform_and_resident_on_the_same_active_learner():
    from edge_joint.matched_service import Learners
    from research.D_LEARNED.policy import install
    from research.S_LEARNED.joint import enable_outcome

    seed = 20261113
    trial, mask, obs = dispatch_fixture()
    obs[mask,1] = [0., .2, 1.8]
    def actions(learner):
        choose = learner.s.scheduler(np.random.default_rng(54))
        return [choose(learner.s.observe_dispatch(trial,request(i),obs,mask),mask) for i in range(30)]

    cases = {}
    for mode in ("uniform","resident-count"):
        learner = Learners(seed)
        install(learner)
        enable_outcome(learner,cold_start=True,cold_sampling=mode)
        sequence = actions(learner)
        saved = deepcopy(learner.state())
        if mode == "uniform":
            del saved["s"]["outcome_ranker"]["cold_sampling"]  # historical representation
        cases[mode] = saved, sequence
    # GS0 model tensors are identical. The sampler marker is what distinguishes these policies.
    assert cases["uniform"][0]["hashes"] == cases["resident-count"][0]["hashes"]
    assert cases["uniform"][1] != cases["resident-count"][1]
    for mode in ("uniform","resident-count","uniform"):
        saved, expected = cases[mode]
        learner.restore(saved)
        assert learner.s.specification()["cold_sampling"] == mode
        assert learner.hashes() == saved["hashes"] and learner.counts()["S_actions"] == 30
        assert actions(learner) == expected
        assert learner.counts()["S_actions"] == 60
