
import numpy as np
import pytest
import torch

from edge_joint import matched_service as native
from edge_joint import system_timing as system
from edge_joint.paired_timing_updates import transition, update_block
from scripts.joint_compare_frozen import file_hash, load_policy


def coded_layout(*, old=.9, new=.5, backlog=2.):
    raw = np.zeros(74)
    raw[[0, 8, 9, 10, 11, 15, 19, 26, 29, 39]] = [20, .1, .3, .3, backlog, old, new, .4, .4, 0.]
    return (np.sign(raw)*np.log1p(np.abs(raw))).tolist()


def learner(mode):
    native.install("multi")
    scales = dict(C0=2., P0=4., A0=672., bA=-1./167, mean_cost_C0=1./167,
                  mean_P_P0=1./167, b0=-2./167, source_steps=32)
    model = native.Learners(20261113,scales=scales)
    system.configure_system_timing(model.t,mode,10.)
    model.t.bind(dict(D=model.hashes()["D"], S=model.hashes()["S_online"]))
    return model


def test_system_gap_restores_in_normal_frozen_evaluator(tmp_path):
    model = learner("risk")
    obs = coded_layout(old=1.3)
    row = dict(period=2, holding_cost=.6, switch_cost=.4)
    released = dict(period=1, score_deadline=32., penalized_delays=[1.], requests=1,
                    delay_cost=22., reward_raw=-22.2)
    audit = dict(deployment_age_seconds=7200., command_age_seconds=7200.)
    item = transition(model, {"id":"case"},2, {"audit":audit},1,obs,obs,row,[released],48.)
    assert model.t.utilities([item]) == pytest.approx([-(1.+22.+2.2)/4])
    assert model.t.b == -1.
    pair = {"obs":obs, "ds_version":model.t.current_version, "arms":[
        {"rows":[{"reward_raw":-28.},{"reward_raw":-4.}]},
        {"rows":[{"reward_raw":-4.},{"reward_raw":-4.}]}]}
    assert system.branch_means(pair,"risk") == [-20.,-4.]
    assert system.branch_means(pair,"reward") == [-16.,-4.]
    before = model.t.online.correction.detach().clone()
    log, = update_block(model,pair,1)
    assert log["paired_target_gap"] == 4. and not torch.equal(model.t.online.correction, before)
    after = model.t.online.correction.detach().clone()
    # An unpaired factual DDQN step updates the critic without action drift,
    # even after Adam accumulated momentum in the paired coefficient group.
    model.t.update()
    assert torch.equal(after, model.t.online.correction)
    checkpoint = tmp_path / 'state.pt'
    torch.save(dict(seed=model.seed,state=model.state(),scales=model.t.scales,checkpoint_gs=40),checkpoint)
    recovered, identity = load_policy(dict(kind='checkpoint',path=str(checkpoint),sha256=file_hash(checkpoint)))
    assert identity['system_credit'] == model.t.system_credit
    assert identity['hashes'] == model.hashes()
    assert recovered.t.act(obs)[0:2] == model.t.act(obs)[0:2]
    assert recovered.t.replay.data == model.t.replay.data
    generic = native.Learners(model.seed)
    generic.restore(model.state())
    assert generic.t.act(obs)[0:2] == model.t.act(obs)[0:2]

    assert native.digest(recovered.t.optimizer.state_dict()) == native.digest(model.t.optimizer.state_dict())


def test_noop_layout_has_no_timing_bias_and_both_modes_initialize_equally():
    reward = learner("reward")
    risk = learner("risk")
    sample = coded_layout(old=.98, new=.6)
    assert reward.t.act(sample)[1] == risk.t.act(sample)[1]
    with torch.no_grad():
        reward.t.online.correction.copy_(torch.arange(9))
    obs = torch.as_tensor(coded_layout(old=.8,new=.8))
    obs[8] = 0.
    assert reward.t.online.action_gap(obs).item() == 0.
    assert system.pair_priority(coded_layout(old=1.2,new=.8))=='capacity_crossing'
    assert system.pair_priority(coded_layout(backlog=25))=='queued_load'
    assert system.pair_priority(sample) is None


def test_bounded_queue_migration_only_changes_two_interactions_and_restores(tmp_path):
    model = learner('risk')
    t = model.t
    obs = torch.tensor(coded_layout(old=.9, new=.5, backlog=100.))
    with torch.no_grad():
        t.online.correction[7] = 1.
        t.target.correction[7] = .23
    old_gap = t.online.action_gap(obs).item()
    original_state = {k: v.clone() for k,v in t.online.state_dict().items()}
    original_optimizer = native.digest(t.optimizer.state_dict())
    counts = model.counts()
    d_s = model.hashes()
    system.configure_system_timing(t, 'risk', 10.)
    assert t.online.action_gap(obs).item() == old_gap
    system.configure_system_timing(t, 'risk', 10., bounded_queue=True)
    # q = 100/20 = 5, stage pressure gain is 10*(.9-.5) / scale 4 = 1.
    new_gap = t.online.action_gap(obs).item()
    assert new_gap - old_gap == pytest.approx(5/6 - 5., abs=2e-5)
    assert all(torch.equal(v, t.online.state_dict()[k]) for k,v in original_state.items())
    assert set(t.online.state_dict()) - set(original_state) == {'bounded_queue'}
    assert model.hashes()['T'] != d_s['T']
    assert all(v==model.hashes()[k] for k,v in d_s.items() if k not in ('T','T_target'))
    assert model.counts()==counts and native.digest(t.optimizer.state_dict())==original_optimizer
    assert t.system_credit['queue_transform'] == system.BOUNDED_QUEUE
    system.configure_system_timing(t, 'risk', 10.)  # continuation with no new flag preserves it
    checkpoint = tmp_path/'bounded.pt'
    torch.save(dict(seed=model.seed,state=model.state(),scales=t.scales,checkpoint_gs=368),checkpoint)
    reloaded, ident = load_policy(dict(kind='checkpoint',path=str(checkpoint),sha256=file_hash(checkpoint)))
    assert ident['system_credit'] == t.system_credit and reloaded.hashes() == model.hashes()
    assert reloaded.t.act(obs.tolist())[0:2] == t.act(obs.tolist())[0:2]


def test_fitted_layout_gap_preserves_fees_and_round_trips(tmp_path):
    from copy import deepcopy
    import json
    from edge_joint.paired_layout_timing import FEATURES
    from research.DST_5040.timing_calibration import apply

    model = learner('reward')
    hashes = model.hashes()
    data = dict(seed=model.seed, features=FEATURES, scales=[1.] * 9, coefficients=[0.] * 9)
    data['coefficients'][3] = 1.
    config = tmp_path / 'timing.json'
    config.write_text(json.dumps(data))
    apply(model, config)
    obs = torch.tensor(coded_layout(old=.9, new=.4))
    want = np.log1p(.9) - np.log1p(.4) - .1 / 2
    assert model.t.online.action_gap(obs).item() * 4 == pytest.approx(want)
    assert set(k for k, v in model.hashes().items() if v != hashes[k]) == {'T', 'T_target'}
    equal = torch.tensor(coded_layout(old=.4, new=.4))
    equal[8] = 0.
    assert model.t.online.action_gap(equal).item() == 0.
    recovered = learner('reward')
    original = deepcopy(recovered.t.state())
    recovered.t.restore(model.t.state())
    assert recovered.hashes() == model.hashes()
    assert torch.equal(recovered.t.online(obs), model.t.online(obs))
    recovered.t.restore(original)
    assert recovered.hashes() == hashes


def test_online_layout_refits_use_only_past_pairs_and_resume_native_updates():
    from copy import deepcopy
    from edge_joint.online_timing_calibration import observe
    from edge_joint.paired_layout_timing import fit

    model = learner("risk")
    agent = model.t
    original = deepcopy(agent.state())
    original_tensors = model.hashes()
    examples = []
    refits = []
    for step in range(85):
        cycle, block = divmod(step, 21)
        end = (block + 1) * 8
        opening = end - 1
        obs = coded_layout(old=.4 + step / 60, new=.7)
        pair = dict(obs=obs, old_matrix="old", proposed_matrix="proposed",
                    ds_version=agent.current_version)
        pair["arms"] = []
        for action, layout in enumerate(("old", "proposed")):
            rows = [dict(period=opening+i, requests=3, trace_sha256=f"{cycle}/{opening+i}",
                         active_matrix=layout, holding_cost=.3, switch_cost=.1 if action and i == 0 else 0,
                         reward_raw=-5. + action * (step/100. - .2)) for i in range(2)]
            pair["arms"].append(dict(rows=rows))
        log = observe(agent, pair, cycle, end)
        examples.append(deepcopy(agent.paired_fit_history["rows"][-1]))
        if step == 61:
            saved_before = deepcopy(agent.state())
            agent.restore(saved_before)
            assert model.hashes() == original_tensors
        if log["refit"]:
            refits.append(log["seen"])
            scales, coefficients = fit(examples[-63:])
            assert agent.online.correction.tolist() == pytest.approx(coefficients.tolist(), abs=1e-6)
            assert agent.online.paired_layout_scales.tolist() == pytest.approx(scales.tolist())
            state = deepcopy(agent.state())
            restored = learner("risk").t
            restored.restore(state)
            assert torch.equal(agent.online(torch.tensor(obs)), restored.online(torch.tensor(obs)))
            assert restored.paired_fit_history == agent.paired_fit_history
        if step == 83:
            before = agent.online.correction.detach().clone()
            update_loss, _ = system.paired_loss(agent, pair)
            agent.optimizer.zero_grad()
            update_loss.backward()
            agent.optimizer.step()
            assert not torch.equal(before, agent.online.correction)
    assert refits == [63, 84]
    assert agent.paired_fit_history["seen"] == 85
    assert len(agent.paired_fit_history["rows"]) == 63
    assert model.hashes()["D"] == original_tensors["D"]
    assert model.hashes()["S_online"] == original_tensors["S_online"]
    with pytest.raises(ValueError, match="Duplicate"):
        observe(agent, pair, cycle, end)
    agent.restore(original)
    assert not hasattr(agent, "paired_fit_history")
    assert model.hashes() == original_tensors
