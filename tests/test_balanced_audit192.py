"""H8 vs H7 proof tests. No simulator, training or real evidence directories."""
from copy import deepcopy
import io
from pathlib import Path
import subprocess

import numpy as np
import pytest
import torch

from research.REBUILD192 import balanced_audit as audit
from training import agent192, stagebalance192, session192, ensemble192


def sample(n):
    rng = np.random.default_rng(31)
    return (rng.integers(0, 40, (n, 8, 2), dtype=np.int64),
            rng.integers(0, 200, (n, 8), dtype=np.int64))


def test_zero_table_probabilities_and_full_gradient():
    # In the first batch all eight response-derived columns vanish. Exercise
    # both uncovered and already deployed rows with uneven legal support.
    rng = np.random.default_rng(481)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(88)
        actor = agent192.ContextActor()
    n = 4
    z = torch.from_numpy(rng.normal(size=(22, n, 18)))
    size = 22*n
    ids = np.r_[np.arange(22)*n, size].astype(np.int64)
    mask = np.ones((len(ids), size+1), bool)
    mask[:-1, -1] = False
    mask[:, 1] = False
    for t in range(1, len(ids)):
        mask[t, ids[:t]] = False
    dynamic = np.zeros((len(ids), size+1, 11))
    dynamic[:, :-1, :3] = rng.normal(size=(len(ids), size, 3))
    x = np.zeros((22, n), np.uint8)
    x[:, 0] = 1
    data = (z, mask, dynamic, ids, np.zeros(len(ids)), x, np.zeros(n))
    score = torch.from_numpy(rng.normal(size=len(ids)))

    def compute(trace):
        lp, all_lp = trace(*data).replay(actor)
        grad = torch.autograd.grad(lp@score, tuple(actor.parameters()))
        return lp, all_lp, torch.cat([g.flatten() for g in grad])

    before = compute(agent192.Trace)
    after = compute(stagebalance192.AdjustedTrace)
    for a, b in zip(before, after, strict=True):
        torch.testing.assert_close(a, b, rtol=1.e-12, atol=1.e-12)
    assert before[2].norm() > 0
    # Positive control. A nonzero first-replica response can change row mass.
    dynamic[0, :n, 5] = 1.
    assert not torch.allclose(compute(agent192.Trace)[0], compute(stagebalance192.AdjustedTrace)[0])


def test_first_batch_log_tolerance_and_exact_physical_paths():
    row = dict(actor_s=1., engine_s=2., wall_s=3., max_logit_spread=5., integration_error=1.e-10,
               requests=3, total=1., backlog=10001)
    tape = dict(logp=np.array([-2., -1., -3.]), paths=np.array([3, 2, 7]),
                frames=np.zeros((8, 24)), x=np.ones((1, 1, 2), np.uint8))
    ref = audit.first_signature(row, tape)
    row["wall_s"] += 1.
    tape["logp"][1] += 1.e-9
    record = audit.first_match(ref, audit.first_signature(row, tape))
    assert 0 < record["max_logp_abs"] < 1.e-7 and record["first_logp_abs"] == 0
    for key in ("frames", "paths", "x"):
        altered = deepcopy(tape)
        altered[key].flat[0] += 1
        with pytest.raises(ValueError):
            audit.first_match(ref, audit.first_signature(row, altered))
    with pytest.raises(ValueError):
        audit.first_match(ref, audit.first_signature({**row, "total": 1.+1.e-11}, tape))
    tape["logp"][0] += 1.01e-7
    with pytest.raises(AssertionError):
        audit.first_match(ref, audit.first_signature(row, tape))


def test_gradient_tolerances_and_step_direction():
    pair = dict(norm=2.e8, contribution_norm=[2.e8, 1.], max_error=1.e-15, largest_part=.9,
                severe_part=.9, source_area_gap=[1., 0.], severe=[True, False])
    a = dict(raw_norm=4.e8, direction_norm=.9, cosine=.75, delta=.036,
             pair=[deepcopy(pair), deepcopy(pair)], seconds=1., physics_loss=2.)
    b = deepcopy(a)
    b["pair"][0]["norm"] += .01
    b["pair"][1]["max_error"] = 1.e-13
    b["delta"] += 1.e-15
    b["seconds"] = 3.
    assert audit.first_update(a, b)["pairs"][0]["max_abs"]["norm"] > 0
    with pytest.raises(ValueError):
        audit.first_update(a, {**b, "physics_loss": 1.})
    b["pair"][1]["contribution_norm"][1] += .01
    with pytest.raises(AssertionError):
        audit.first_update(a, b)
    origin = torch.zeros(2, dtype=torch.double)
    u = torch.tensor([.01, -.02], dtype=torch.double)
    audit.first_step(origin, {audit.H7: u, audit.H8: u+1.e-15})
    with pytest.raises(AssertionError):
        audit.first_step(origin, {audit.H7: u, audit.H8: -u})


def test_prior_release_and_h8_git_only():
    rev = audit.history.REV
    paths = subprocess.check_output(["git", "--no-replace-objects", "ls-tree", "-r", "--name-only",
                                     rev, "training", "simulation/edge192"], cwd=audit.compat.ROOT,
                                    text=True).splitlines()
    names = [Path(p).name for p in paths if
             (Path(p).parent == Path("training") and p.endswith("192.py")) or
             (Path(p).parent == Path("simulation/edge192") and p.endswith((".cpp", ".hpp")))]
    _, hashes = audit.duration.field_blobs(rev, tuple(sorted(names+["catalog192.py", "world192.py"])))
    full = dict(hashes=hashes, revision=rev, dll="test")
    locked, _ = audit.prior.anchor(full)
    baseline, entry = audit.anchor(locked)
    h7 = dict(hashes=locked, revision=audit.prior.LOCK, dll="test")
    h8 = dict(hashes=baseline, revision=audit.LOCK, dll="test")
    meta = {audit.history.H6: full, audit.H7: h7, audit.H8: h8}
    proof = audit.prior.version(meta, locked, audit.H8, h8)
    audit.check_version(proof, baseline, baseline)
    assert proof["evaluation_entry_sha256"] == entry
    with pytest.raises(ValueError):
        audit.check_version(proof, {**baseline, "stagebalance192.py": "wrong"}, baseline)
    with pytest.raises(ValueError):
        audit.check_version({**proof, "added_commands": list(audit.prior.EXTRA)}, baseline, baseline)


def test_duplicate_batch_inputs_are_excluded(monkeypatch):
    pop, counts = sample(4)
    pop[2:], counts[2:] = -1, -1
    frozen = counts[:2].copy()
    beta = audit.prior.coefficients(pop[:2], counts[:2])
    runs = {m: dict(updates=[None, dict(rates=3., demand_loss=1.)]) for m in audit.METHODS}

    def pair(runs, u, i, previous, b, net, moments, rates):
        np.testing.assert_array_equal(previous, frozen)
        assert b is beta and (counts[2:] == -1).all()
        for m in rates:
            rates[m].extend([np.full(12, 2.), np.full(12, 4.)])
        return np.full((8, 2), i), np.full(8, i+10), {"pair": i}

    monkeypatch.setattr(audit, "training_pair", pair)
    seen = set()
    audit.append_batch(runs, 2, pop, counts, beta, None, None, seen)
    np.testing.assert_array_equal(counts[2:, 0], [10, 11])
    with pytest.raises(ValueError, match="duplicate"):
        audit.append_batch(runs, 2, pop, counts, beta, None, None, seen)
    data = dict(variant="H8", counts=torch.from_numpy(counts), population=torch.from_numpy(pop))
    audit.check_sample(data.copy(), audit.H8, 2, pop, counts)
    with pytest.raises(ValueError):
        audit.check_sample(data.copy(), audit.H7, 2, pop, counts)
    with pytest.raises(AssertionError):
        audit.check_sample(data.copy(), audit.H8, 2, pop[::-1], counts)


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
    entry = dict(h7=x, h8=y, all=dict(weighted=dict(paired_95=[-.24, -.01]), improved=5, systems=8))
    verdict = audit.endpoint(entry)
    assert verdict["benefit"] and not verdict["stable"]
    assert not audit.endpoint({**entry, "h8": {**y, "severe": 3}})["benefit"]
    assert not audit.endpoint({**entry, "all": {**entry["all"], "improved": 4}})["benefit"]
    comparisons = {f"1536_{f}": entry for f in audit.duration.PANELS}
    reports = {m: dict(status="unstable_long_final") for m in audit.METHODS}
    result = audit.result(reports, comparisons, dict(pending=[], unpaired=[]))
    assert result["development_benefit"] and not result["final_panels_stable"]
    pending = audit.result(reports, comparisons, dict(pending=["h8_dev_0_512"], unpaired=[]))
    assert pending["status"] == "incomplete" and pending["development_benefit"] is None
    a = dict(severe=1, cold_severe=1, drain_s=950., stable=False)
    b = dict(severe=0, cold_severe=0, drain_s=0., stable=True)
    r = audit.risks([a, b], [b, b], 1000)["severe"]
    assert (r["h7"], r["h8"], r["removed"], r["new"]) == (1, 0, 1, 0)


@pytest.mark.parametrize("u", [0, 8])
@torch.inference_mode()
def test_paired_day_in_memory(monkeypatch, u):
    """Read synthetic archives through the real balance, forecast, panel and timing checks."""
    first, t = 0, 12
    pop, counts = sample(2*u)
    beta = audit.prior.coefficients(pop, counts)
    snapshot = np.ones((32, 8, 2), np.int64)
    monkeypatch.setattr(audit.prior, "opening", lambda split, index: snapshot)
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
    stages = int(np.diff(audit.prior.FIRST)[0])
    base = dict(x=np.ones((t, 22, 1), np.uint8), paths=np.tile(np.arange(23), t),
                logp=np.zeros(23*t), count=np.full(t, 23), history=h, hist=hist, frames=f, pulls=np.zeros(1),
                resources=resources, pairs=np.array([[[n*stages]]]), exposure=exp, measured=np.zeros((t, 1)),
                offered=offered, load=np.zeros(t))
    common = dict(requests=n, total=n, delay=1., elapsed_physical=7200*t, backlog=0, maximum=1.,
                  drain=0, decisions=n*stages, copies=22., nodes=1, hash=12, raw_return=-1., startup=0.,
                  split="dev", arm=0, steps=t, update=None, observations=2*u, integration_error=0.,
                  max_logit_spread=2., actor_s=1., wall_s=2., engine_s=1.,
                  **{k: audit.paired.percentile(hist, p) for k, p in audit.paired.TAIL.items()})
    files, group, marker = {}, {}, {}
    for m in audit.METHODS:
        label = f"{m}-{u}-base"
        path = Path("virtual")/m
        marker[m] = dict(sha256=label)
        docs = {}
        rates = baseline.copy()
        if u:
            rates[0] = session192.rates(snapshot, beta)
        for i in range(12):
            docs[i] = {label: [dict(**common, index=i, seed=audit.history.address("dev", i, "eval"))]}
            market, indices = ensemble192.integrate("dev", i, counts, rates[0].sum(0))
            buff = io.BytesIO()
            np.savez(buff, **base, rates=rates, market=market, indices=indices,
                     opening=snapshot)
            files[path/f"{i}_{label}_0.npz"] = buff.getvalue()
        summary = dict(cases=12, requests=12*n, severe=0, peak=0, median=1., delay=1., copies=22.)
        group[m] = dict(source=m, path=path, docs=docs, hashes={label: label}, summary={label: summary})
    original, load = Path.read_bytes, np.load
    monkeypatch.setattr(Path, "read_bytes", lambda p: files[p] if p in files else original(p))
    monkeypatch.setattr(np, "load", lambda p, **opts: load(io.BytesIO(files[p]), **opts))
    panels, ext, comparisons, evidence = audit.evaluation(
        {(first, u): group}, {u: marker}, counts, {u: (net.state_dict(), beta)}, 1000)
    day = audit.duration.analyze(first, panels[audit.H8][first], list(range(u+1)), 1000)
    assert day["timing"]["status"] == "incomplete" and len(evidence) == len(ext) == 12
    assert comparisons[f"{u}_0"]["all"]["weighted"]["change"] == 0.
    assert all(n == 12 for n in comparisons[f"{u}_0"]["identical_systems"].values())
    audit.compat.canonical([comparisons, evidence, day])


@torch.inference_mode()
def test_first_update_in_memory(monkeypatch):
    """Run the two-pair loop with synthetic records and in-memory states only."""
    fresh = audit.compact.initial(audit.history.H6, audit.SEED)
    net = audit.history.Forecast().eval()
    net.load_state_dict(fresh["forecast"])
    h = np.zeros((96, 32, 8), np.int32)
    h[:, 0, 0] = 1
    rates = np.stack([net(torch.from_numpy(h[None, :8*i]).float(), torch.tensor([8*i]))[0].numpy()
                      for i in range(12)]).astype(float)
    q = np.ones((32, 8, 2), np.int64)
    a = dict(history=h, rates=rates, market=rates[:1].sum(1), opening=q,
             indices=np.empty(0, dtype=np.int64), offered=np.zeros((12, 3, 1)),
             x=np.ones((12, 22, 1), np.uint8), paths=np.tile(np.arange(23), 12),
             count=np.full(12, 23), logp=np.zeros(23*12), load=np.zeros((12, 1)),
             exposure=np.zeros((12, 2)), measured=np.zeros((12, 1)), frames=np.zeros((96, 24)))
    rows = []
    for i in (0, 1):
        idx = audit.history.address("fit", audit.SEED, ("estate", 1, i))
        for arm in (0, 1):
            rows.append(dict(seed=audit.SEED, steps=12, split="fit", index=idx, arm=arm, hash=idx,
                             requests=96, total=96., delay=1., backlog=0, nodes=1, observations=0,
                             integration_error=1.e-13, max_logit_spread=3., wall_s=1., engine_s=1., actor_s=1.))
    pair = dict(norm=2., max_error=1.e-13, contribution_norm=[1.]*12, largest_part=.1,
                severe_part=0., source_area_gap=[0.]*12, severe=[False]*12)
    updates = [dict(update=1, delta=.02, raw_norm=2., cosine=1., direction_norm=.5, cumulative=1.,
                    pair=[pair, pair], rates=float(np.mean([rates.sum((1, 2))]*4)), demand_loss=0., peak=0)]

    def prefix(path, n):
        return dict(path=path, updates=updates, episodes=rows, info=dict(summary=None))

    disk = {}
    for m in audit.METHODS:
        folder = Path("virtual")/m
        for row in rows:
            disk[folder/f"e00001_{row['index']}_{row['arm']}.npz"] = b"synthetic"
        for u in (0, 1):
            actor = deepcopy(fresh["actor"])
            opt = deepcopy(fresh["optimizer"])
            if u:
                next(iter(actor.values())).view(-1)[0] += .02 if m == audit.H7 else .02+1.e-15
                for i, v in enumerate(fresh["forecast"].values()):
                    opt["state"][i] = dict(step=torch.tensor(4.), exp_avg=torch.zeros_like(v),
                                           exp_avg_sq=torch.zeros_like(v))
            response = {k: torch.zeros(shape, dtype=torch.double) for k, shape in
                        (("gram", (2, 32, 32)), ("rhs", (2, 32)), ("coef", (2, 32)), ("table", (2, 513)))}
            state = dict(variant="H7" if m == audit.H7 else "H8", seed=audit.SEED, update=u,
                         actor=actor, forecast=fresh["forecast"], optimizer=opt, torch_rng=fresh["rng"],
                         response=response, counts=torch.from_numpy(np.tile(h[:8].sum((0, 1)), (2*u, 1))),
                         population=torch.from_numpy(np.tile(q.sum(0), (2*u, 1, 1))))
            raw = io.BytesIO()
            torch.save(state, raw)
            disk[folder/f"w{u:05d}.pt"] = raw.getvalue()
    original = Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda p: disk[p] if p in disk else original(p))
    monkeypatch.setattr(audit, "folder", lambda name: Path("virtual")/name)
    monkeypatch.setattr(audit.field, "prefix", prefix)
    monkeypatch.setattr(audit.prior, "opening", lambda split, index: q)
    monkeypatch.setattr(audit.prior, "tape", lambda path, m, row: a)
    info, states, clocks, counts, forecasts, samples = audit.training(1, {0})
    assert len(samples) == len(counts) == 2
    assert clocks == {m: [0, 1] for m in audit.METHODS}
    assert states[1]["different_fields"] == ["actor"]
    assert states[1]["first_update"]["step"]["difference_l2"] < 1.e-12
    assert audit.initial_summary(samples)["sampled_choices"] == 48*23
    audit.compat.canonical([info, states, samples])
