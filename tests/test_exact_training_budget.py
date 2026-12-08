import json

import pytest

from edge_joint.paired_runner import training_period_limit


def test_5040_ends_after_nineteen_complete_joint_blocks_of_last_cycle():
    current_gs = 704
    periods = []
    while current_gs < 5040:
        run = training_period_limit(current_gs, 5040)
        periods.append(run)
        current_gs += 2 * run
    assert current_gs == 5040
    assert periods == [168] * 12 + [152]


@pytest.mark.parametrize("current,target", [(704, 704), (704, 703), (704, 719)])
def test_invalid_budget_does_not_split_a_native_episode(current, target):
    with pytest.raises(ValueError, match="complete"):
        training_period_limit(current, target)


def test_formal_5040_receipt_requires_every_native_update_and_scheduled_refit(tmp_path):
    from scripts.train_formal_joint import verify_completed_run

    # Fourteen full timing trajectories and nineteen blocks of the fifteenth.
    d_events = [dict(cycle=c, period=p) for c in range(15) for p in (56, 136)]
    pairs = [dict(fit=dict(seen=n, refit=n >= 63 and n % 21 == 0)) for n in range(1, 314)]
    (tmp_path / "online_deployment.jsonl").write_text("\n".join(map(json.dumps, d_events)))
    timing_file = tmp_path / "online_timing.jsonl"
    timing_file.write_text("\n".join(map(json.dumps, pairs)))
    counts = dict(D=317, S=20288, T=4860)
    receipt = dict(checkpoint_gs=5040, counts=counts)
    assert verify_completed_run(tmp_path, receipt, 5040) == dict(
        deployment_updates=30, timing_pairs=313, timing_refits=12)
    with pytest.raises(ValueError, match="Native gradient updates"):
        verify_completed_run(tmp_path, dict(receipt, counts=dict(counts, S=20224)), 5040)
    pairs[293]["fit"]["refit"] = False
    timing_file.write_text("\n".join(map(json.dumps, pairs)))
    with pytest.raises(ValueError, match="timing pairs or refits"):
        verify_completed_run(tmp_path, receipt, 5040)


@pytest.mark.parametrize("arm,target,periods,expected_updates", [
    ("direct-matrix", 176, 72, 5),
    ("direct-matrix", 368, 168, 17),
    ("prior-free-matrix", 176, 72, 5),
    ("location", 176, 72, 5),
])
def test_learned_schedule_first_cycle_counts_shadow_once(monkeypatch, tmp_path, arm, target, periods, expected_updates):
    from types import SimpleNamespace
    from edge_joint import paired_runner as runner
    from research.DST_ZERO_FRONTIER.train import Experiment, valid_budget, default_scheduler

    assert valid_budget("direct-matrix", target)
    assert valid_budget("location", target) == (target == 368)
    assert valid_budget("location", target, "outcome-ranker")
    assert default_scheduler("direct-matrix") == "cold-outcome-ranker"
    experiment = Experiment(arm, tmp_path/"snapshots", tmp_path, {0,32,64,96,112,144,176})
    s = SimpleNamespace(steps=32, seed=10, t=SimpleNamespace(scales={}),
                        s=SimpleNamespace(update_from_interventions=True), counts=lambda: {},
                        hashes=lambda: {}, state=lambda: {})
    monkeypatch.setattr(runner, "train_before_shadow", lambda *args: setattr(s, "steps", 64))
    snapshots, fits = [], []
    monkeypatch.setattr(experiment, "fit", lambda *args: None)
    monkeypatch.setattr(experiment, "snapshot", lambda learner, gs: snapshots.append(gs))
    monkeypatch.setattr(experiment, "refit_direct", lambda learner, candidate, cycle, period: fits.append((cycle,period)))
    def simulated_cycle(learner, root, worker, candidate, arm, cycle, **opts):
        assert opts["shadow_periods"] == 32 and opts["train_periods"] == periods and cycle == 0
        learner.steps += periods - opts["shadow_periods"]
        assert (periods - opts["shadow_periods"])//8 == expected_updates
        return periods, False, 0
    monkeypatch.setattr(runner, "timing_episode", simulated_cycle)
    saves, records = [], {}
    monkeypatch.setattr(runner, "publish", lambda path, value: saves.append(value))
    monkeypatch.setattr(runner.native, "write", lambda path, value: records.__setitem__(path.name, value))
    runner.run(s, tmp_path, tmp_path, {}, "paired", 1, staged_timing=True, until_gs=target,
               online_improvements=True, experiment=experiment)
    assert fits == ([(-1,64)] if arm == "direct-matrix" else [])
    assert snapshots == ([64] if arm in ("direct-matrix","prior-free-matrix") else [])
    assert saves[0]["checkpoint_gs"] == records["finished.json"]["checkpoint_gs"] == target
    assert (saves[0].get("kind") == "budget_boundary") == (periods < 168)


@pytest.mark.parametrize(("state", "expected"), [
    ({}, "native"),
    ({"causal_dispatch": {}}, "causal-ddqn"),
    ({"outcome_ranker": {}}, "outcome-ranker"),
    ({"outcome_ranker": {"cold_start": True}}, "uniform-outcome-ranker"),
    ({"outcome_ranker": {"cold_start": True, "cold_sampling": "resident-count"}}, "cold-outcome-ranker"),
])
def test_resume_uses_saved_scheduler(state, expected):
    from research.DST_ZERO_FRONTIER.train import resumed_scheduler
    assert resumed_scheduler(state) == expected


def test_pre_timing_snapshots_follow_real_episode_boundaries(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from edge_joint import paired_runner as runner

    learner = SimpleNamespace(episodes=4, steps=32, t=SimpleNamespace(updates=0, decisions=0),
                              hashes=lambda: {"T": "same", "T_target": "same"}, counts=lambda: {})
    def episode(learner, case, candidate):
        learner.steps += 8
        learner.episodes += 1
        return {"case": {"id": learner.episodes}}
    monkeypatch.setattr(runner, "ds_episode", episode)
    monkeypatch.setattr(runner, "record_native", lambda *args: None)
    monkeypatch.setattr(runner, "append", lambda *args: None)
    seen = []
    runner.train_before_shadow(learner, tmp_path, tmp_path, {}, "paired",
                               lambda current, gs: seen.append((gs, current.steps, current.episodes)))
    assert seen == [(40, 40, 5), (48, 48, 6), (56, 56, 7)]
    assert learner.steps == 64


def test_fleet_forwards_deployment_and_snapshot_options(monkeypatch, tmp_path):
    import json
    import sys
    from types import SimpleNamespace
    from research.DST_ZERO_FRONTIER import fleet

    root = tmp_path / "fleet"
    options = ["--arm", "prior-free-matrix", "--initial-active-probability", ".25",
               "--return-only-credit", "--center-initial-scores", "--windows", "64",
               "--snapshots", "0", "40", "48", "56", "64", "--seeds", "11", "--jobs", "1",
               "--root", str(root)]
    monkeypatch.setattr(sys, "argv", ["fleet", *options])
    monkeypatch.setattr(fleet, "prepare", lambda: None)

    def launch(child, **kwargs):
        assert child[child.index("-m") + 1] == "research.DST_ZERO_FRONTIER.train"
        for flag, value in (("--seed", "11"), ("--arm", "prior-free-matrix"),
                            ("--initial-active-probability", "0.25"), ("--windows", "64")):
            assert child[child.index(flag) + 1] == value
        assert "--center-initial-scores" in child and "--return-only-credit" in child
        start = child.index("--snapshots") + 1
        assert child[start:start + 5] == ["0", "40", "48", "56", "64"]
        worker = root / "training/workers/paired/11"
        worker.mkdir(parents=True)
        (worker / "finished.json").write_text(json.dumps({"stopped": False, "checkpoint_gs": 64}))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(fleet.subprocess, "run", launch)
    fleet.main()
    assert json.loads((root / "outcomes.json").read_text())[0]["seed"] == 11
