"""Short, read-only counterexamples for the COMPACT evidence gate."""
from copy import deepcopy
import io
import json

import numpy as np
import pytest
import torch

from research.REBUILD192 import compact_audit as ca


def test_registered_grid_and_isolation():
    assert ca.jobs(2, False) == []
    assert len(ca.jobs(48, False)) == 4
    jobs = ca.jobs(1536, False)
    assert len(jobs) == 30 and len(ca.GRID) == 17
    assert {(j["first"], u) for j in jobs if j["src"] == ca.LINEAR for u in j["at"]} == ca.GRID
    assert (36, 0) not in ca.GRID and (36, 48) not in ca.GRID
    assert ca.jobs(2, True)[0]["src"] == ca.CHECK
    with pytest.raises(ValueError):
        ca.jobs(1, True)
    with pytest.raises(ValueError):
        ca.fit_command("other")


class InMemory:
    """No run directory or fixture is created."""
    def __init__(self, name, data):
        self.name = name
        blob = io.BytesIO()
        torch.save(data, blob)
        self.data = blob.getvalue()

    def __truediv__(self, _):
        return self

    def read_bytes(self):
        return self.data


def test_separate_initial_actors_shared_demand_and_rejection_of_nonfresh_state():
    fresh = ca.initial(ca.LINEAR, ca.SEED)
    full = ca.initial(ca.FULL, ca.SEED)
    assert ca.shared.tensor_sha(fresh["actor"]) != ca.shared.tensor_sha(full["actor"])
    for key in ("forecast", "optimizer", "rng"):
        assert ca.shared.tensor_sha(fresh[key]) == ca.shared.tensor_sha(full[key])
    moments = {"gram": np.zeros((2, 32, 32)), "rhs": np.zeros((2, 32))}
    response = {k: torch.from_numpy(v.copy()) for k, v in moments.items()}
    response.update(coef=torch.zeros(2, 32, dtype=torch.double), table=torch.zeros(2, 513, dtype=torch.double))
    state = dict(seed=ca.SEED, update=0, counts=torch.empty(0, 8, dtype=torch.long), variant="H6_linear",
                 actor=fresh["actor"], forecast=fresh["forecast"], torch_rng=fresh["rng"],
                 response=response, optimizer=fresh["optimizer"])
    def inspect(data):
        run = {"path": InMemory(ca.LINEAR, data)}
        return ca.state(run, ca.SEED, 0, None, np.empty((0, 8), dtype=np.int64), fresh, moments)
    assert inspect(state)[0]["params"] == 30
    for key, value in (("variant", "H6"), ("seed", ca.CHECK_SEED), ("actor", full["actor"]),
                       ("counts", torch.zeros(2, 8, dtype=torch.long))):
        with pytest.raises(ValueError):
            inspect(dict(state, **{key: value}))
    changed = deepcopy(state)
    changed["actor"]["stop"] += .001
    with pytest.raises(ValueError, match="random initialization"):
        inspect(changed)
    changed = deepcopy(state)
    changed["response"]["rhs"][0, 2] = 5.
    with pytest.raises(ValueError):
        inspect(changed)


def test_optimizer_budget_and_slots():
    fresh = ca.initial(ca.LINEAR, ca.SEED)
    opt = deepcopy(fresh["optimizer"])
    opt["state"] = {i: dict(step=torch.tensor(8.), exp_avg=torch.zeros_like(z), exp_avg_sq=torch.zeros_like(z))
                    for i, z in enumerate(fresh["forecast"].values())}
    ca.optimizer(opt, fresh, 2)
    with pytest.raises(ValueError):
        ca.optimizer(opt, fresh, 1)
    opt["state"][2]["exp_avg_sq"].fill_(-1.)
    with pytest.raises(ValueError):
        ca.optimizer(opt, fresh, 2)
    del opt["state"][2]
    with pytest.raises(ValueError):
        ca.optimizer(opt, fresh, 2)


def test_same_mean_wrong_scenario_order_or_source():
    counts = np.arange(40*8, dtype=np.int64).reshape(40, 8)
    rates = np.ones((12, 32, 8))
    draws, ids, _ = ca.history.distribution("fit", 40, counts, rates[0].sum(0))
    obs = dict(rates=rates, market=draws, indices=ids)
    row = dict(split="fit", index=40, steps=12, seed=ca.SEED, observations=40, integration_error=0.)
    assert ca.history.market_check(obs, row, counts)["scenarios"] == 32
    with pytest.raises(AssertionError):
        ca.history.market_check(dict(obs, market=draws[::-1]), row, counts)
    with pytest.raises(AssertionError):
        ca.history.market_check(obs, dict(row, split="dev"), counts)
    with pytest.raises(ValueError):
        ca.history.market_check(dict(obs, indices=np.r_[40, ids[1:]]), row, counts)


def test_paired_training_externals_are_checked_even_if_policy_actions_differ(monkeypatch):
    runs = []
    for m in (ca.LINEAR, ca.FULL):
        log = dict(source_area_gap=[0.]*12, severe=[False]*12)
        runs.append(dict(path=InMemory(m, {}), updates=[dict(pair=[log])],
                         episodes=[dict(index=4, nodes=2, delay=1., backlog=0, m=m, arm=i) for i in range(2)]))
    changed = {}
    def mock_episode(path, row, counts):
        tape = dict(x=np.array([row["m"] == ca.FULL]), paths=np.array([row["arm"]]),
                    exposure=np.ones((12, 4)), history=np.ones((96, 32, 8), np.int32),
                    frames=np.zeros((96, 24)))
        ev = dict(external=5, rates_sha256="rates", integration="past")
        if row["m"] == ca.FULL and row["arm"] == 1:
            ev.update(changed)
        return tape, ev
    monkeypatch.setattr(ca, "episode", mock_episode)
    monkeypatch.setattr(ca.history, "replay_rates", lambda *args: None)
    monkeypatch.setattr(ca, "accumulate", lambda *args: None)
    args = (runs, 1, 0, np.empty((0, 8)), None, {m: {} for m in (ca.LINEAR, ca.FULL)})
    counts, proof = ca.training_pair(*args)
    np.testing.assert_array_equal(counts, np.full(8, 256))
    assert proof["sources"][ca.LINEAR][0]["x_sha256"] != proof["sources"][ca.FULL][0]["x_sha256"]
    for key in ("external", "rates_sha256", "integration"):
        changed.clear()
        changed[key] = "different"
        with pytest.raises(ValueError, match="unpaired inputs"):
            ca.training_pair(*args)


def sample_case(before, after, bad=-1):
    def rows(delays, full):
        result = []
        for i, value in enumerate(delays):
            severe = int(full and i == bad)
            result.append(dict(index=i, requests=10, total=value*10, delay=value,
                               severe=severe, backlog=severe*10001, cold_severe=severe,
                               drain_s=950*severe, stable=not severe))
        return dict(rows=result, stats={})
    return {ca.LINEAR: rows(before, False), ca.FULL: rows(after, True)}


def test_majority_wins_can_hide_failure_and_stable_subset_is_not_primary():
    p = sample_case([1.]*8, [.5]*7+[200.], bad=7)
    out = ca.compare(p)
    assert out["criteria"]["majority"] and not out["criteria"]["at_least_ten_percent"]
    assert out["all"]["weighted"]["change"] > 0 and out["both_stable"]["weighted"]["change"] < 0
    assert out["full_slower"] == out["lost_reliability"] == [7]
    assert out["leave_one_out_weighted"][7] < 0 and out["risk"]["severe"]["new"] == 1
    assert not out["criteria"]["nonincreasing_risk"]
    p[ca.FULL]["rows"][0]["requests"] += 1
    with pytest.raises(ValueError):
        ca.compare(p)


def test_gap_change_and_ambiguous_or_incomplete_evidence():
    initial = sample_case([2.]*8, [4.]*8)
    later = sample_case([1.]*8, [.8]*8)
    effect = ca.initial_gap(initial, later)
    assert effect["change_s"] == pytest.approx(-2.2)
    r = ca.compare(later)
    pairs = {f"{i}_{u}": deepcopy(r) for i, u in ca.GRID}
    training = {m: {"complete": True} for m in (ca.LINEAR, ca.FULL)}
    def status():
        return ca.decision(ca.BUDGET, training, pairs)["status"]
    assert status() == "positive_development_contrast_only"
    pairs["36_1536"]["criteria"]["stable_positive_evidence"] = False
    assert status() == "uncertain"
    pairs["36_1536"]["criteria"]["both_reliably_served"] = False
    assert status() == "reliability_not_established"
    pairs["36_1536"]["criteria"]["majority"] = False
    assert status() == "endpoint_not_met"
    training[ca.FULL]["complete"] = False
    assert status() == "incomplete"
    training[ca.FULL]["complete"] = True
    del pairs["0_0"]
    assert status() == "incomplete"
    assert not ca.sufficient({"systems": 1})


def test_compact_cannot_change_even_a_nonactor_lock_file(monkeypatch):
    monkeypatch.setattr(ca.ensemble, "verify_version", lambda *args: dict(added_commands=list(ca.EXTRA)))
    with pytest.raises(ValueError, match="changed compact"):
        ca.version({}, dict(revision=ca.LOCK, hashes={"dispatch192.py": "different"}),
                   {"dispatch192.py": "original"}, True)


def test_interface_only_if_archive_is_present():
    if not ((ca.folder(ca.FULL)/"run.json").is_file() and
            all((ca.folder(m)/"summary.json").is_file() for m in (ca.CHECK, "compact_check_eval"))):
        pytest.skip("untracked local interface records unavailable")
    report, states, pairs, evidence = ca.audit(2, interface=True)
    assert report["status"] == "interface_only" and not report["paired"]
    assert (len(states), len(pairs), len(evidence)) == (3, 4, 4)
    assert report["training"][ca.CHECK]["deployments"] == 96
    assert report["single"]["86_2"][ca.CHECK]["severe"] == 1
    json.dumps((report, states, pairs, evidence), allow_nan=False)
