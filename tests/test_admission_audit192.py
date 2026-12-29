"""H7 audit checks. No actual run directories, World or optimizer steps."""
import io
from pathlib import Path
import subprocess

import numpy as np
import pytest
import torch

from research.REBUILD192 import admission_audit as audit
from training import session192, admission192, ensemble192


def sample(n=6):
    rng = np.random.default_rng(31)
    pop = rng.integers(0, 40, size=(n, 8, 2), dtype=np.int64)
    counts = rng.integers(0, 200, size=(n, 8), dtype=np.int64)
    return pop, counts


def test_prearrival_oracle_matches_adapter():
    s = audit.provision(audit.draw("audit", 777))
    actual = session192.sensor(s)
    oracle = audit.opening("audit", 777)
    np.testing.assert_array_equal(oracle, actual)
    np.testing.assert_array_equal(oracle.sum(-1), s.sources)
    assert not oracle.flags.writeable


@pytest.mark.parametrize("n", [0, 2, 8, 34])
def test_snapshot_and_forecast_oracle(n):
    pop, counts = sample(n)
    if n:
        pop[:, 2] = 0
        counts[:, 1] = 0
    obs = np.ones((32, 8, 2), dtype=np.int64)
    beta = audit.coefficients(pop, counts)
    expected = admission192.weights(pop, counts)
    if n:
        np.testing.assert_array_equal(beta, expected)
    else:
        assert beta is expected is None
    raw = np.arange(3*32*8, dtype=float).reshape(3, 32, 8)
    tape = dict(opening=obs.copy(), rates=raw.copy())
    if n:
        tape["rates"][0] = session192.rates(obs, expected)
    audit.replay_opening(tape, obs, beta, raw)
    for target, where in (("opening", (0, 0, 1)), ("rates", (0, 0, 1)), ("rates", (1, 0, 1))):
        tape[target][where] += 1
        with pytest.raises(AssertionError):
            audit.replay_opening(tape, obs, beta, raw)
        tape[target][where] = obs[where] if target == "opening" else (
            raw[where] if where[0] or not n else session192.rates(obs, expected)[0, 1])


def test_ap_clamp_before_aggregation_and_no_sign_constraint():
    pop = np.tile(np.array([[[1, 1]], [[0, 1]]], dtype=np.int64), (1, 8, 1))
    counts = np.tile(np.array([[1], [3]], dtype=np.int64), (1, 8))
    beta = audit.coefficients(pop, counts)
    np.testing.assert_allclose(beta, np.tile([-2, 3], (8, 1)))
    obs = np.zeros((32, 8, 2), dtype=np.int64)
    obs[0, :, 0] = obs[1, :, 1] = 1
    rates = session192.rates(obs, beta)
    np.testing.assert_allclose(rates.sum(0)*7200, 3)
    audit.replay_opening(dict(opening=obs, rates=rates[None]), obs, beta, np.zeros((1, 32, 8)))
    with pytest.raises(ValueError):
        audit.coefficients(pop[:1], counts[:1])


def test_batch_freezes_history_and_only_appends_unique_systems(monkeypatch):
    pop, counts = sample(4)
    pop[2:], counts[2:] = -1, -1
    original = counts[:2].copy()
    beta = audit.coefficients(pop[:2], original)
    runs = {m: dict(updates=[None, dict(rates=3., demand_loss=1.)]) for m in audit.METHODS}

    def synthetic(runs, u, pair, prior, b, net, moments, rates):
        assert u == 2 and b is beta
        np.testing.assert_array_equal(prior, original)
        assert (counts[2:] == -1).all() and (pop[2:] == -1).all()
        for m in rates:
            rates[m].extend([np.full(12, 2.), np.full(12, 4.)])
        return np.full((8, 2), pair), np.full(8, pair+10), {"pair": pair}

    monkeypatch.setattr(audit, "training_pair", synthetic)
    seen = set()
    rows = audit.append_batch(runs, 2, pop, counts, beta, None, None, seen)
    assert rows == [{"pair": 0}, {"pair": 1}] and len(seen) == 2
    np.testing.assert_array_equal(pop[2:, 0, 0], [0, 1])
    np.testing.assert_array_equal(counts[2:, 0], [10, 11])
    with pytest.raises(ValueError, match="duplicate"):
        audit.append_batch(runs, 2, pop, counts, beta, None, None, seen)
    stored = dict(variant="H7", counts=torch.from_numpy(counts), population=torch.from_numpy(pop))
    audit.check_sample(stored.copy(), audit.H7, 2, pop, counts)
    for field in ("population", "counts"):
        changed = {**stored, field: stored[field].clone()}
        changed[field][3] = changed[field][2]
        with pytest.raises(AssertionError):
            audit.check_sample(changed, audit.H7, 2, pop, counts)


def test_market_rejects_current_sample_and_duplicate():
    _, prior = sample(4)
    mean = np.arange(1., 9.)
    market, ids = ensemble192.integrate("fit", 62, prior, mean)
    row = dict(index=62, split="fit", steps=12, observations=4, integration_error=0., seed=audit.SEED)
    tape = dict(indices=ids.copy(), market=market, rates=np.tile(mean/32, (1, 32, 1)))
    audit.history.market_check(tape, row, prior)
    for invalid in (ids[0], 4):
        tape["indices"][1] = invalid
        with pytest.raises(ValueError, match="future"):
            audit.history.market_check(tape, row, prior)


def test_path_inventory_rejects_repeated_cells_and_bad_stop():
    row = dict(steps=2, nodes=2, copies=22.)
    x = np.zeros((2, 22, 2), dtype=np.uint8)
    x[:, :, 0] = 1
    a = dict(x=x, paths=np.tile(np.arange(0, 45, 2), 2), count=np.array([23, 23]), logp=np.zeros(46))
    audit.check_actions(a, row)
    a["paths"][0] = 2
    with pytest.raises(AssertionError):
        audit.check_actions(a, row)
    a["paths"][-1] = 1
    with pytest.raises(ValueError, match="paths"):
        audit.check_actions(a, row)


@torch.inference_mode()
def test_random_start_state_in_memory(monkeypatch):
    fresh = audit.compact.initial(audit.H6, audit.SEED)
    pop, counts = sample(0)
    moments = dict(gram=np.zeros((2, 32, 32)), rhs=np.zeros((2, 32)))
    response = {k: torch.from_numpy(v) for k, v in moments.items()}
    response.update(coef=torch.zeros(2, 32, dtype=torch.float64), table=torch.zeros(2, 513, dtype=torch.float64))
    original = Path.read_bytes
    fake = {}
    monkeypatch.setattr(Path, "read_bytes", lambda p: fake[p] if p in fake else original(p))
    records = []
    for m in audit.METHODS:
        obj = dict(actor=fresh["actor"], forecast=fresh["forecast"], optimizer=fresh["optimizer"],
                   response=response, torch_rng=fresh["rng"], seed=audit.SEED, update=0,
                   variant="H6" if m == audit.H6 else "H7", counts=torch.from_numpy(counts))
        if m == audit.H7:
            obj["population"] = torch.from_numpy(pop)
        buff = io.BytesIO()
        torch.save(obj, buff)
        path = Path("virtual")/m
        fake[path/"w00000.pt"] = buff.getvalue()
        record, _, _ = audit.state(dict(path=path), 0, None, pop, counts, fresh, moments)
        records.append(record)
    assert records[0]["fields"] == records[1]["fields"]


def test_frozen_source_chain_from_git_only():
    rev = audit.history.REV
    paths = subprocess.check_output(["git", "--no-replace-objects", "ls-tree", "-r", "--name-only",
                                     rev, "training", "simulation/edge192"], cwd=audit.compat.ROOT,
                                    text=True).splitlines()
    names = [Path(p).name for p in paths if
             (Path(p).parent == Path("training") and p.endswith("192.py")) or
             (Path(p).parent == Path("simulation/edge192") and p.endswith((".cpp", ".hpp")))]
    _, hashes = audit.duration.field_blobs(rev, tuple(sorted(names+["catalog192.py", "world192.py"])))
    assert audit.digest(audit.compat.canonical(hashes)) == audit.history.MANIFEST
    full = dict(hashes=hashes, revision=rev, dll="synthetic")
    locked, entry = audit.anchor(full)
    h7 = dict(hashes=locked, revision=audit.LOCK, dll="synthetic")
    meta = {audit.H6: full, audit.H7: h7}
    proof = audit.version(meta, locked, audit.H7, h7)
    assert proof["evaluation_entry_sha256"] == entry
    with pytest.raises(ValueError):
        audit.version(meta, locked, audit.H7, {**h7, "hashes": {**locked, "admission192.py": "wrong"}})
    with pytest.raises(ValueError):
        audit.version(meta, locked, audit.H7, {**h7, "dll": "different"})


@pytest.mark.parametrize("n", [48, 512, 1000, 1536])
def test_full_pairs_and_grid(n):
    jobs = list(audit.jobs(n))
    for m in audit.METHODS:
        slots = [(j["first"], u) for j in jobs if j["src"] == m for u in j["at"]]
        expected = [(first, u) for first, (_, _, grid) in audit.duration.PANELS.items() for u in grid if u <= n]
        assert sorted(slots) == sorted(expected)
        if n == 1536:
            assert len(slots) == 44 and sum(audit.duration.PANELS[f][0] for f, _ in slots) == 512


def test_independent_benefit_risk_and_missing_grid():
    x = dict(weighted_s=10., median_s=10., severe=2, expiring_after_900=1)
    y = dict(weighted_s=9., median_s=9., severe=1, expiring_after_900=1, stable=False)
    entry = dict(h6=x, h7=y, all=dict(weighted=dict(paired_95=[-.24, -.01]), improved=5, systems=8))
    verdict = audit.endpoint(entry)
    assert verdict["benefit"] and not verdict["stable"]
    assert not audit.endpoint({**entry, "h7": {**y, "severe": 3}})["benefit"]
    assert not audit.endpoint({**entry, "all": {**entry["all"], "improved": 4}})["benefit"]
    comparisons = {f"1536_{f}": entry for f in audit.duration.PANELS}
    reports = {m: dict(status="unstable_long_final") for m in audit.METHODS}
    result = audit.result(reports, comparisons, dict(pending=[], unpaired=[]))
    assert result["development_benefit"] and not result["final_panels_stable"]
    pending = audit.result(reports, comparisons, dict(pending=["h7_dev_0_512"], unpaired=[]))
    assert pending["status"] == "incomplete" and pending["development_benefit"] is None
    a = dict(severe=1, cold_severe=1, drain_s=950., stable=False)
    b = dict(severe=0, cold_severe=0, drain_s=0., stable=True)
    r = audit.risks([a, b], [b, b], 1000)["severe"]
    assert (r["h6"], r["h7"], r["removed"], r["new"]) == (1, 0, 1, 0)


@torch.inference_mode()
def test_paired_day_in_memory(monkeypatch):
    """Read synthetic archives through the real balance, forecast, panel and timing checks."""
    first, u, t = 0, 8, 12
    pop, counts = sample(2*u)
    beta = audit.coefficients(pop, counts)
    snapshot = np.ones((32, 8, 2), np.int64)
    monkeypatch.setattr(audit, "opening", lambda split, index: snapshot)
    n = t*8
    f = np.zeros((n, 24))
    f[:, :4], f[:, 17] = 1, 1
    f[:, 18:20] = np.arange(1, n+1)[:, None]*900
    f[-1, 20:23] = n
    h = np.zeros((n, 32, 8), np.int32)
    h[:, 0, 0] = 1
    hist = np.zeros(32768, np.int64)
    hist[24*512] = n
    net = audit.history.Forecast().eval()
    baseline = np.array([net(torch.from_numpy(h[None, :8*i]).float(), torch.tensor([8*i]))[0].numpy()
                         for i in range(t)], float)
    offered = np.zeros((t, 3, 33))
    offered[:, 2] = 1
    resources = np.zeros((33, 6))
    resources[0, 2] = n
    exp = np.zeros((t, 34))
    exp[:, 0] = 8
    stages = int(np.diff(audit.FIRST)[0])
    base = dict(x=np.ones((t, 22, 1), np.uint8), paths=np.tile(np.arange(23), t),
                logp=np.zeros(23*t), count=np.full(t, 23), history=h, hist=hist, frames=f, pulls=np.zeros(1),
                resources=resources, pairs=np.array([[[n*stages]]]), exposure=exp, measured=np.zeros((t, 1)),
                offered=offered, load=np.zeros(t))
    common = dict(requests=n, total=n, delay=1., elapsed_physical=7200*t, backlog=0, maximum=1.,
                  drain=0, decisions=n*stages, copies=22., nodes=1, hash=12, raw_return=-1., startup=0.,
                  split="dev", arm=0, steps=t, update=None, observations=2*u, integration_error=0.,
                  actor_s=1., wall_s=2., engine_s=1.,
                  **{k: audit.paired.percentile(hist, p) for k, p in audit.paired.TAIL.items()})
    files, group, marker = {}, {}, {}
    for m in audit.METHODS:
        label = f"{m}-{u}-base"
        path = Path("virtual")/m
        marker[m] = dict(sha256=label)
        docs = {}
        rates = baseline.copy()
        if m == audit.H7:
            rates[0] = session192.rates(snapshot, beta)
        for i in range(12):
            docs[i] = {label: [dict(**common, index=i, seed=audit.history.address("dev", i, "eval"))]}
            market, indices = ensemble192.integrate("dev", i, counts, rates[0].sum(0))
            buff = io.BytesIO()
            np.savez(buff, **base, rates=rates, market=market, indices=indices,
                     **({"opening": snapshot} if m == audit.H7 else {}))
            files[path/f"{i}_{label}_0.npz"] = buff.getvalue()
        summary = dict(cases=12, requests=12*n, severe=0, peak=0, median=1., delay=1., copies=22.)
        group[m] = dict(source=m, path=path, docs=docs, hashes={label: label}, summary={label: summary})
    original, load = Path.read_bytes, np.load
    monkeypatch.setattr(Path, "read_bytes", lambda p: files[p] if p in files else original(p))
    monkeypatch.setattr(np, "load", lambda p, **opts: load(io.BytesIO(files[p]), **opts))
    panels, ext, comparisons, evidence = audit.evaluation(
        {(first, u): group}, {u: marker}, counts, {u: (net.state_dict(), beta)}, 1000)
    day = audit.duration.analyze(first, panels[audit.H7][first], list(range(u+1)), 1000)
    assert day["timing"]["status"] == "incomplete" and len(evidence) == len(ext) == 12
    assert comparisons["8_0"]["all"]["weighted"]["change"] == 0.
    assert all(n == 12 for n in comparisons["8_0"]["identical_systems"].values())
    audit.compat.canonical([comparisons, evidence, day])
