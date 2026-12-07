import torch

from edge_joint.joint_feedback import (
    deployment_log_probability,
    feedback_terms,
    paired_value_targets,
    redeploy_probability,
)


def test_gate_probability_uses_collection_epsilon_and_tie_break():
    values = torch.tensor([[2.0, 0.0], [1.0, 2.0], [3.0, 3.0]])
    torch.testing.assert_close(
        redeploy_probability(values, 0.2), torch.tensor([0.1, 0.9, 0.1])
    )
    torch.testing.assert_close(
        redeploy_probability(values, 0.0), torch.tensor([0.0, 1.0, 0.0])
    )


def test_closed_form_deployment_gradient_and_independent_timing_gradient():
    # For z ~ N(mu,1) and p=1/2 the expected gain is (mu^2 + 1 + mu)/2.
    # These two Gaussian quadrature nodes integrate its score gradient exactly.
    mean = torch.nn.Parameter(torch.tensor([0.25]))
    draw = torch.tensor([[1.25], [-0.75]])
    logp = deployment_log_probability(mean.expand_as(draw), draw, 1.0)
    timing_q = torch.nn.Parameter(torch.zeros(2, 2))
    keep = torch.tensor(8.0, requires_grad=True)
    p = torch.full((2,), 0.5, requires_grad=True)
    values = torch.stack((keep.expand(2), keep + draw[:, 0].square() + draw[:, 0]), dim=1)
    terms = feedback_terms(timing_q, logp, values, p)

    actor_grad = torch.autograd.grad(
        terms.deployment_loss, (mean, timing_q, keep, p), allow_unused=True
    )
    torch.testing.assert_close(actor_grad[0], torch.tensor([-0.75]))
    assert actor_grad[1:] == (None, None, None)
    timing_grad = torch.autograd.grad(
        terms.timing_loss, (timing_q, mean, keep, p), allow_unused=True
    )
    assert timing_grad[0][0, 1] < 0 and timing_grad[0][1, 1] > 0
    assert timing_grad[1:] == (None, None, None)


def test_double_dqn_branch_continuation_and_true_terminal():
    future = torch.tensor(
        [[[1.0, 4.0], [3.0, 2.0]], [[float("nan")] * 2] * 2]
    )
    target = torch.tensor(
        [[[3.0, 5.0], [4.0, 9.0]], [[float("nan")] * 2] * 2]
    )
    observed = torch.tensor([[1.0, 3.0], [10.0, 11.0]])
    values = paired_value_targets(observed, torch.tensor([0.9, 0.0]), future, target)
    torch.testing.assert_close(values, torch.tensor([[5.5, 6.6], [10.0, 11.0]]))


def native_actor_step(update_function, auxiliary=None):
    """Exercise the unchanged native optimizer and value path on an eight-row fixture."""
    from copy import deepcopy
    from types import SimpleNamespace
    from edge_joint.adaptive_training import Config, Gate

    torch.manual_seed(93)
    cfg = Config(seed=93, macro_mode="redeploy")
    d = torch.nn.Linear(2, 1, bias=False)
    gate = Gate()
    online = torch.nn.Linear(1, 1)
    s = SimpleNamespace(online=online, target=deepcopy(online), version=0, updates=0)
    opt = torch.optim.Adam(d.parameters(), lr=0.003)
    gate_opt = torch.optim.Adam(gate.parameters(), lr=0.001)
    rows, credit = [], []
    for period in range(8):
        rows.append(dict(start=period*24, score_deadline=(period+1)*24+8, gs=period+1,
                         reward_net=-1., action="REDEPLOY"))
        logp = torch.distributions.Normal(d(torch.tensor([1., 0.])).squeeze(), .5).log_prob(torch.tensor(.3))
        credit.append((None, logp, gate(torch.full((12,), period/8))[1]))
    args = {} if auxiliary is None else {"deployment_auxiliary": auxiliary}
    metrics = update_function(cfg,d,s,opt,[],gate,gate_opt,rows,credit,[],1,0,**args)
    return d.weight.detach(), gate.state_dict(), opt.state_dict(), metrics


def test_optional_credit_shares_native_adam_step():
    from edge_joint.adaptive_training import update

    native, gate, opt, metrics = native_actor_step(update)
    zero, same_gate, same_opt, _ = native_actor_step(update, lambda d: d.weight.sum()*0)
    torch.testing.assert_close(native, zero, atol=0, rtol=0)
    torch.testing.assert_close(gate, same_gate, atol=0, rtol=0)
    torch.testing.assert_close(opt, same_opt, atol=0, rtol=0)
    augmented, same_gate, different_opt, logs = native_actor_step(update, lambda d: d.weight[0,1])
    assert not torch.equal(augmented, native)
    torch.testing.assert_close(gate, same_gate, atol=0, rtol=0)
    assert different_opt["state"][0]["step"] == opt["state"][0]["step"] == 1
    assert "d_auxiliary_loss" not in metrics and "d_auxiliary_loss" in logs


def test_factual_and_paired_updates_share_the_long_timing_coordinate():
    from types import SimpleNamespace
    from edge_joint.lifecycle_learning import PlannedTiming
    from edge_joint.paired_timing_updates import branch_values, transition, update_block

    scales = {"C0": 2., "P0": 4., "b0": -.25}
    a = PlannedTiming(1,2,3,"B",scales)
    learner = SimpleNamespace(t=a)
    v = a.bind({"D":"d", "S":"s", "candidate":"sampled"})
    obs = [0.]*74
    successor = [0.]*73 + [165/167]
    pair = dict(obs=[0.]*73 + [166/167], next_obs=[successor, successor], first_cost=[1.,5.], first_released_p=[5.,1.],
                ds_version=v)
    with torch.no_grad():
        for model in (a.online, a.target):
            for param in model.parameters():
                param.zero_()
        a.target.value.bias.fill_(3.)
    _, targets = branch_values(a, pair)
    torch.testing.assert_close(targets, torch.tensor([1.5, .5]))

    row = {"holding_cost":1., "switch_cost":0.}
    audit = {"audit":{"deployment_age_seconds":7200., "command_age_seconds":7200.}}
    for p in range(2, 66):
        released = [dict(period=p-1, score_deadline=(p-1)*24+8,
                         penalized_delays=[1.], requests=1, delay_cost=.5)]
        a.decisions += 1
        tr = transition(learner, {"id":"scene"}, p, audit, 0, obs, obs, row, released, 24*p)
        assert tr.ds_version == v and tr.released_N == 1 and tr.released_P == 1
        if p == 8:
            assert not update_block(learner, None, 7)
            assert update_block(learner, pair, 7)[0]["source"] == "paired_warmup"
    logs = update_block(learner, pair, 8)
    assert len(logs) == 16 and a.updates == 17
    assert logs[0]["source"] == "factual_with_paired_gap"
    assert all("paired_bellman_loss" not in log for log in logs[1:])
    assert a.factual_clock == len(a.replay) == 64
    assert sum(a.exposures) == 16*64 and not hasattr(a, "auxiliary_objective")
    a.bind({"D":"updated", "S":"s", "candidate":"sampled"})
    import pytest
    with pytest.raises(ValueError, match="active D/S behavior version"):
        update_block(learner, pair, 8)
