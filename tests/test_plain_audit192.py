"""Synthetic H8 audit witnesses. No experiment files, simulator or learned state."""
from copy import deepcopy
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from research.REBUILD192 import plain_audit as audit
from training.agent192 import Response


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            yield
    finally:
        torch.set_num_threads(previous)


def test_registered_bundles_do_not_pair_extra_checkpoints():
    assert audit.THROUGH == (48, 256, 512, 1000, 1280, 1536)
    for n in audit.THROUGH:
        jobs = list(audit.jobs(n))
        for m in audit.METHODS:
            cells = [(j["first"], u) for j, keep in jobs if j["src"] == m for u in keep]
            assert len(cells) == len(set(cells))
            assert set(cells) == {(first, u) for first, u in audit.compact.GRID if u <= n}
    by_name = {job["name"]: (job["at"], keep) for job, keep in jobs}
    assert by_name["h8_dev_0_48"] == ([0, 8, 24, 48], [0, 48])
    assert by_name["h8_dev_24_1000"] == ([992, 1000], [1000])
    assert by_name["plain_dev_0_48"] == ([0, 48], [0, 48])
    assert by_name["plain_dev_24_1000"] == ([1000], [1000])
    assert by_name["h8_dev_36_1000"] == ([1000], [1000])
    assert "h8_dev_36_48" not in by_name


def test_version_anchor_does_not_allow_replacement():
    locked = {"stagebalance192.py": "sealed", "plain192.py": "control"}
    proof = {"added_commands": ["independent", *audit.EXTRA]}
    audit.check_version(proof, locked, locked, audit.LINEAR)
    with pytest.raises(ValueError):
        audit.check_version(proof, {**locked, "plain192.py": "other"}, locked, audit.LINEAR)
    with pytest.raises(ValueError):
        audit.check_version(dict(added_commands=list(audit.full.EXTRA)), locked, locked, audit.LINEAR)
    with pytest.raises(ValueError):
        audit.check_version(proof, {"stagebalance192.py": "sealed"}, locked, audit.FULL)


def test_independent_initial_actors_and_common_demand():
    moments = dict(gram=np.zeros((2, 32, 32)), rhs=np.zeros((2, 32)))
    pair = {}
    for m, k in zip(audit.METHODS, (audit.compact.LINEAR, audit.compact.FULL)):
        fresh = audit.compact.initial(k, audit.SEED)
        sample = dict(actor=fresh["actor"], forecast=fresh["forecast"], optimizer=fresh["optimizer"],
                      torch_rng=fresh["rng"], update=0, seed=audit.SEED, response=Response().state(),
                      population=torch.zeros((0, 8, 2), dtype=torch.int64),
                      counts=torch.zeros((0, 8), dtype=torch.int64), variant=audit.VARIANTS[m])

        def check(s):
            return audit.state(s.copy(), m, 0, fresh, sample["counts"].numpy(),
                               sample["population"].numpy(), moments)
        pair[m], actor = check(sample)
        assert actor.numel() == (30 if m == audit.LINEAR else 3387)
        with pytest.raises(ValueError):
            check(dict(sample, variant="H7"))
        with pytest.raises(AssertionError):
            check(dict(sample, population=torch.zeros((1, 8, 2), dtype=torch.int64)))
        wrong = deepcopy(sample)
        next(iter(wrong["actor"].values())).flatten()[0] += .01
        with pytest.raises(ValueError):
            check(wrong)
    assert audit.common_fields(pair) == ["actor"]
    for field in ("forecast", "optimizer", "torch_rng", "seed", "update"):
        altered = deepcopy(pair)
        altered[audit.LINEAR]["fields"][field] = "changed"
        with pytest.raises(ValueError):
            audit.common_fields(altered)


def test_post_update_history_and_optimizer_clock_without_learning():
    fresh = audit.compact.initial(audit.compact.LINEAR, audit.SEED)
    opt = deepcopy(fresh["optimizer"])
    for i, param in enumerate(fresh["forecast"].values()):
        opt["state"][i] = dict(step=torch.tensor(4.), exp_avg=torch.zeros_like(param),
                               exp_avg_sq=torch.zeros_like(param))
    counts = np.arange(16, dtype=np.int64).reshape(2, 8)
    pop = np.arange(32, dtype=np.int64).reshape(2, 8, 2)
    moments = dict(gram=np.zeros((2, 32, 32)), rhs=np.zeros((2, 32)))
    sample = dict(actor=fresh["actor"], forecast=fresh["forecast"], optimizer=opt,
                  torch_rng=fresh["rng"], update=1, seed=audit.SEED, response=Response().state(),
                  population=torch.from_numpy(pop), counts=torch.from_numpy(counts), variant="H8_linear")

    def check(c, p):
        return audit.state(sample.copy(), audit.LINEAR, 1, fresh, c, p, moments)
    record, _ = check(counts, pop)
    assert record["optimizer_steps"] == 4
    with pytest.raises(AssertionError):
        check(counts[::-1], pop)
    with pytest.raises(AssertionError):
        check(counts, pop[::-1])
    opt["state"][0]["step"] = torch.tensor(3.)
    with pytest.raises(ValueError):
        check(counts, pop)


@pytest.mark.parametrize("u", [0, 3])
def test_same_opening_independent_actions_and_demand_replay(monkeypatch, u):
    rng = np.random.default_rng(87)
    snapshot = rng.integers(1, 6, (32, 8, 2), dtype=np.int64)
    pop = rng.integers(1, 80, (2*u, 8, 2), dtype=np.int64)
    counts = rng.integers(10, 300, (2*u, 8), dtype=np.int64)
    beta = audit.login.coefficients(pop, counts)
    rates = np.ones((2, 32, 8))*.01
    if u:
        rates[0] = np.maximum(0, (snapshot*beta).sum(-1))/7200.
    market, ids, _ = audit.history.distribution("dev", 24, counts, rates[0].sum(0))
    net = lambda h, lengths: torch.full((1, 32, 8), .01, dtype=torch.double)
    monkeypatch.setattr(audit.login, "opening", lambda split, ix: snapshot)
    monkeypatch.setattr(audit.login, "tape", lambda path, m, row: path.content)
    path = SimpleNamespace(read_bytes=lambda: b"synthetic")
    path.content = dict(opening=snapshot.copy(), history=np.ones((16, 32, 8), dtype=np.int32),
                        offered=np.ones((2, 3, 88)), rates=rates, market=market, indices=ids,
                        paths=np.zeros(3), x=np.zeros(3), logp=np.zeros(3), frames=np.zeros(3))
    row = dict(seed=0, split="dev", index=24, steps=2, nodes=22, observations=2*u,
               integration_error=0., requests=4096, hash=888, arm=0, backlog=20,
               actor_s=0., engine_s=0., wall_s=0., delay=.5)
    obj = audit.Inputs("dev", 24, counts, beta, net)
    obj.check(audit.LINEAR, path, row)
    path.content["x"][0] = 1.
    obj.check(audit.FULL, path, row)
    assert set(obj.info["methods"]) == set(audit.METHODS)
    assert obj.info["arrivals"] == [256]*8
    for key in ("opening", "rates", "history", "market", "offered"):
        changed = deepcopy(path)
        changed.content[key][...] += 1
        with pytest.raises((ValueError, AssertionError)):
            obj.check(audit.FULL, changed, row)
    with pytest.raises(ValueError):
        obj.check(audit.FULL, path, dict(row, hash=889))


def point(delays, backlogs, drains):
    rows = []
    for i, (d, b, t) in enumerate(zip(delays, backlogs, drains, strict=True)):
        rows.append(dict(index=i, requests=i+1, total=d*(i+1), delay=d, cold_severe=0,
                         backlog=b, severe=int(b > 10000), drain_s=t, maximum=d*2.,
                         stable=b <= 10000 and t <= 900))
    stats = audit.duration.point(rows)
    stats["expiring_after_900"] = sum(t > 900 for t in drains)
    return dict(rows=rows, stats=stats)


def test_unstable_systems_retained_and_risk_not_averaged_out():
    before = point([1.]*5, [5, 20, 21, 10000, 5], [0.]*5)
    after = point([.5, .6, .7, .8, 20.], [6, 12, 18, 21, 10001], [0., 0., 0., 901., 0.])
    r = audit.compare({audit.LINEAR: before, audit.FULL: after})
    assert r["all"]["systems"] == 5 and r["both_stable"]["systems"] == 3
    assert r["both_at_most_20"]["systems"] == 2
    assert r["all"]["weighted"]["change"] > 0 and r["all"]["median"]["change"] < 0
    assert r["lost_reliability"] == [3, 4] and r["full_slower"] == [4]
    assert r["risk"]["severe"][audit.FULL] == 1 and r["risk"]["severe"][audit.LINEAR] == 0
    assert not r["criteria"]["full_stable"] and r["criteria"]["majority"]
    assert "h6_linear" not in json.dumps(r, allow_nan=False)
    after["rows"][3]["requests"] += 1
    with pytest.raises(ValueError):
        audit.compare({audit.LINEAR: before, audit.FULL: after})


def test_incomplete_grid_and_uncertain_results_never_pass():
    points = {m: point([d]*6, [2]*6, [1.]*6) for m, d in zip(audit.METHODS, (1., .8))}
    result = audit.compare(points)
    panel = {f"{i}_{u}": deepcopy(result) for i, u in audit.compact.GRID}
    info = {m: {"summary": {"updates": 1536}} for m in audit.METHODS}

    def status(n=1536):
        return audit.decision(n, info, panel)["status"]
    assert status() == "positive_development_contrast_only"
    assert status(1280) == "incomplete"
    info[audit.LINEAR]["summary"] = None
    assert status() == "incomplete"
    info[audit.LINEAR]["summary"] = {"updates": 1536}
    panel["36_1536"]["criteria"]["mean_supported_95"] = False
    assert status() == "uncertain"
    panel["36_1536"]["criteria"]["majority"] = False
    assert status() == "endpoint_not_met"
    panel["36_1536"]["criteria"]["full_stable"] = False
    assert status() == "reliability_not_established"
    del panel["24_0"]
    assert status() == "incomplete"
