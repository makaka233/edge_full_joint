"""Frozen H2 control-variate audit. No training, checkpoint writes or policy changes.

From the project root with the H2 native library already available:
python -B -m research.REBUILD192.paired_cv --run h2_cv_a --workers 2

One deployment then full drain. Given the fixed exogenous tape, g = dA*dS/2
is a paired estimator of the gradient of expected *total* residence time.
For each prefix let m = q(a) - sum(p*q), M = sum(m), C = sum(grad(sum(p*q))).
For a pair, Z = (dM*dS - C_left - C_right)/2 has expectation zero. Different
prefix cross terms vanish by conditioning on the later prefix (both m and
the score are conditional mean zero), and cross-arm terms by independence.
Each q is frozen. The log-probability derivative is only through the actor.
"""
import argparse
import copy
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from simulation.catalog192 import draw, key, provision
from simulation.world192 import OUT, SRC, STEP, World
from training.agent192 import estimate, sample
from training.management192 import config
from training.run192 import start, write
from training.validate192 import get


SOURCE, CHECKPOINT = "h2_signed", 48
SYSTEMS = (19293201, 19293202, 19293203, 19293204)
CALIBRATION, HOLDOUT = 40, 60
NAMES = ("full_response", "within_row")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frozen():
    src = OUT / SOURCE
    meta = json.loads((src / "run.json").read_text("utf8"))
    final = json.loads((src / "summary.json").read_text("utf8"))
    if final["updates"] != CHECKPOINT or final["episodes"] != 192 or final["deployments"] != 2304:
        raise ValueError("H2 source incomplete or different budget")
    if not {"--context", "--extend", "--metered"} <= set(meta["argv"]):
        raise ValueError("wrong source policy")
    files = [*SRC.glob("*.cpp"), *SRC.glob("*.hpp"),
             SRC.parent / "world192.py", SRC.parent / "catalog192.py"]
    files.extend(Path("training") / (name + "192.py")
                 for name in ("agent", "noise", "forecast", "management"))
    for path in files:
        if sha(path) != meta["hashes"][path.name]:
            raise ValueError(f"H2 dependency changed: {path}")
    dll = OUT / "native" / meta["dll"]
    if sha(dll) != json.loads(dll.with_suffix(".json").read_text("utf8"))["sha"]:
        raise ValueError("H2 library mismatch")
    net, fore, response, factor, digest = get(SOURCE, CHECKPOINT, "base")
    if factor or not response.extend:
        raise ValueError("incompatible replay")
    return (net, fore, response), dict(source=SOURCE, checkpoint=CHECKPOINT,
        revision=meta["revision"], dll=meta["dll"], weights_sha256=digest,
        script_sha256=sha(Path(__file__)))


def moments(pick, full, q, ids, params):
    """q shape [2, prefixes, choices], including the STOP column."""
    def derivative(value, retain):
        terms = torch.autograd.grad(value, params, retain_graph=retain)
        return torch.cat([v.flatten() for v in terms]).detach().numpy()

    score = derivative(pick.sum(), True)
    conditional = (full.exp()[None] * q).sum(-1)
    chosen = q[:, torch.arange(len(ids)), ids]
    innovation = (chosen - conditional.detach()).sum(-1).numpy()
    comp = np.stack([derivative(v, k + 1 < len(q))
                     for k, v in enumerate(conditional.sum(-1))])
    return score, innovation, comp


def replay(net, tr):
    pick, full = tr.replay(net)
    err = float(np.max(np.abs(pick.detach().numpy() - tr.logp)))
    if err > 1e-7 or not np.isfinite(err):
        raise ArithmeticError("behavior probability mismatch")
    mask = torch.from_numpy(tr.mask)
    if not torch.equal(full.isfinite(), mask):
        raise ArithmeticError("legal support mismatch")
    np.testing.assert_allclose(full.detach().exp().sum(-1).numpy(), 1., atol=1e-12, rtol=0)
    d = torch.from_numpy(tr.dynamic)
    relative = d[..., 3:5].sum(-1)
    q = torch.stack((relative + d[..., 5:7].sum(-1), relative)).masked_fill(~mask, 0.)
    if d.shape[-1] != 11 or q[:, :, -1].count_nonzero() or not q.isfinite().all():
        raise ArithmeticError("unexpected contextual features")
    # All illegal columns are zeroed before summation, including empty rows.
    row_sums = q[1, :, :-1].reshape(len(tr.ids), *tr.x.shape).sum(-1)
    if row_sums.abs().max() > 1e-9:
        raise ArithmeticError("within-row response not centered")
    return err, moments(pick, full, q, torch.from_numpy(tr.ids), tuple(net.parameters()))


def paired(area_gap, left, right):
    sa, ma, ca = left
    sb, mb, cb = right
    score_gap = sa - sb
    g = .5 * area_gap * score_gap
    z = .5 * ((ma - mb)[:, None] * score_gap - ca - cb)
    if not (np.isfinite(g).all() and np.isfinite(z).all()):
        raise FloatingPointError("nonfinite paired vectors")
    return g, z


def enumeration():
    """A two-action toy with active stopping and variable path lengths."""
    theta = torch.tensor(0., dtype=torch.double, requires_grad=True)
    paths = []
    for a, b in ((0, 0), (1, 0), (1, 1)):
        logits = torch.logit(torch.tensor([.4, .65], dtype=torch.double))
        odds = logits + theta * torch.tensor([1., -.7], dtype=torch.double)
        logp = torch.stack((odds * 0., odds), dim=1)[:1+a].log_softmax(-1)
        ids = torch.tensor([a, b])[:1+a]
        picked = logp[torch.arange(1+a), ids]
        q = torch.tensor([[[0., 7.], [0., 3.]], [[1., 2.], [3., -4.]]],
                         dtype=torch.double)[:, :1+a]
        paths.append((float(picked.detach().sum().exp()), (6., 1., 5.)[a+b],
                      moments(picked, logp, q, ids, (theta,))))
    # J = 6*(1-p) + p*(1+4*r), with p'=0.24 and r'=-0.7*0.65*0.35.
    truth = .24 * (-5 + 4*.65) + .4 * 4 * (-.7*.65*.35)
    mean = np.zeros(3)
    for pa, a, left in paths:
        for pb, b, right in paths:
            g, z = paired(a-b, left, right)
            mean += pa * pb * np.r_[g, (g - z).ravel()]
    np.testing.assert_allclose(mean, truth, rtol=0, atol=1e-12)
    return dict(exact=truth, raw_and_two_corrected=mean)


def variance(vectors):
    centered = vectors - vectors.mean(0)
    return float(np.sum(centered ** 2) / (len(vectors) - 1))


def bootstrap(vectors, weights):
    # Trace of the unbiased covariance for each resample of entire pairs.
    x = vectors - vectors.mean(0)
    gram = x @ x.T
    n = len(x)
    return (weights @ gram.diagonal() - ((weights @ gram)*weights).sum(1)/n) / (n-1)


def diagnose(index, g, z, coeff):
    raw = variance(g)
    rng = np.random.default_rng(key("audit", index, "paired_cv_bootstrap"))
    weights = rng.multinomial(HOLDOUT, np.full(HOLDOUT, 1/HOLDOUT), size=2000)
    base = bootstrap(g, weights)
    raw_sq = np.sum(g*g, axis=1)
    result = dict(raw_variance_trace=raw, raw_top_sq_share=raw_sq.max()/raw_sq.sum()
                  if raw_sq.sum() else None, methods={})
    for k, name in enumerate(NAMES):
        corrected = g - coeff[k] * z[:, k]
        value = variance(corrected)
        other = bootstrap(corrected, weights)
        ratios = other[base > 0] / base[base > 0]
        sq = np.sum(corrected**2, axis=1)
        change = sq - raw_sq
        i = int(np.argmax(change))
        result["methods"][name] = dict(coefficient=coeff[k], variance_trace=value,
            variance_ratio=value/raw if raw else None,
            bootstrap_ratio_95=np.quantile(ratios, [.025, .975]) if len(ratios) else None,
            bootstrap_undefined=len(base)-len(ratios), increased_norm_pairs=int((change > 0).sum()),
            largest_squared_norm_change=dict(pair_zero_based=i+CALIBRATION,
                raw_sq=raw_sq[i], corrected_sq=sq[i], change=change[i]),
            sample_mean_shift_norm=np.linalg.norm((corrected-g).mean(0)),
            sample_control_mean_norm=np.linalg.norm(z[:, k].mean(0)))
    return result


def audit(index, models, folder):
    begin = time.perf_counter()
    net, fore, response = copy.deepcopy(models)
    s = provision(draw("audit", index))
    tape = s.exogenous(STEP)
    args = dict(tape=tape, management=config(s, 100.))
    with torch.no_grad():
        rates = estimate(fore, np.zeros((0, 32, 8), np.int32)).double().numpy()
    rows, vectors, controls = [], [], []
    actor_s = engine_s = backward_s = 0.
    first_history = None
    target = folder / str(index)
    target.mkdir()
    with (target / "arms.jsonl").open("x", encoding="utf8") as records:
        for pair in range(CALIBRATION + HOLDOUT):
            arms, areas = [], []
            for arm in range(2):
                seed = key("audit", index, ("paired_cv", pair, arm))
                with World(s, STEP, **args) as w:
                    tick = time.perf_counter()
                    tr = sample(w, net, response, rates, np.random.default_rng(seed))
                    actor_s += time.perf_counter() - tick
                    tick = time.perf_counter()
                    w.advance(tr.x)
                    row = w.summary()
                    engine_s += time.perf_counter() - tick
                    if first_history is None:
                        first_history = w.history.copy()
                    if not np.array_equal(first_history, w.history) or (
                            rows and rows[0]["hash"] != row["hash"]):
                        raise ArithmeticError("different exogenous input")
                    if not np.array_equal(w.previous, tr.x):
                        raise ArithmeticError("executed action differs")
                    areas.append(float(w.exposure[0].sum()))
                    tick = time.perf_counter()
                    err, stats = replay(net, tr)
                    arms.append(stats)
                    backward_s += time.perf_counter() - tick
                    row.update(pair=pair, arm=arm, seed=seed, fit=pair < CALIBRATION,
                               copies=int(tr.x.sum()), forced=bool(tr.mask[-1].sum() == 1),
                               logp_error=err, innovation=stats[1].tolist(),
                               area=areas[-1], underflow=tr.underflow)
                    rows.append(row)
                    records.write(json.dumps(row, allow_nan=False) + "\n")
                    np.savez_compressed(target / f"p{pair:03d}_{arm}.npz",
                        x=tr.x, ids=tr.ids, logp=tr.logp, frames=w.out, hist=w.hist,
                        exposure=w.exposure, resources=w.resources_sum, pulls=w.pulls)
            g, z = paired(areas[0] - areas[1], *arms)
            vectors.append(g)
            controls.append(z)
            if pair + 1 == CALIBRATION:
                raw, cv = np.stack(vectors), np.stack(controls)
                numer = np.einsum("ip,ikp->k", raw, cv)
                denom = (cv**2).sum((0, 2))
                coeff = np.divide(numer, denom, out=np.zeros_like(numer), where=denom > 0)
                write(target / "calibration.json", dict(names=NAMES, coefficients=coeff,
                      sum_inner=numer, sum_squares=denom, fit_pairs=CALIBRATION))
                records.flush()
    vectors, controls = np.stack(vectors), np.stack(controls)
    np.savez(target / "vectors.npz", g=vectors, z=controls, coefficients=coeff,
             history=first_history, rates=rates, cdf=tape[0], capacities=tape[1])
    result = diagnose(index, vectors[CALIBRATION:], controls[CALIBRATION:], coeff)
    test = rows[2*CALIBRATION:]
    result.update(index=index, requests_per_arm=rows[0]["requests"], request_hash=rows[0]["hash"],
        max_logp_error=max(r["logp_error"] for r in rows),
        underflow=sum(r["underflow"] for r in rows),
        holdout_delay_s=sum(r["total"] for r in test)/sum(r["requests"] for r in test),
        holdout_severe_arms=sum(r["backlog"] > 10000 for r in test),
        holdout_worst_arm=max(test, key=lambda r:r["total"]),
        actor_s=actor_s, engine_s=engine_s, backward_s=backward_s, wall_s=time.perf_counter()-begin)
    write(target / "summary.json", result)
    print(index, {k:v["variance_ratio"] for k,v in result["methods"].items()}, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=1)
    args = parser.parse_args()
    if not args.run.isidentifier() or not args.run.startswith("h2_cv_"):
        raise ValueError("a new h2_cv_* name is required")
    begin = time.perf_counter()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    check = enumeration()
    models, meta = frozen()
    folder = start(args)
    if json.loads((folder / "run.json").read_text("utf8"))["dll"] != meta["dll"]:
        raise ValueError("different native library")
    write(folder / "protocol.json", dict(**meta, audit_systems=SYSTEMS, deployment_hours=2,
        pairs_calibration=CALIBRATION, pairs_holdout=HOLDOUT, methods=NAMES, enumeration=check,
        metric="trace of sample covariance of raw total-area actor gradient on held-out pairs",
        uncertainty="paired bootstrap conditional on the fitted coefficient and fixed tape",
        limits="one cold decision per arm, no gradient steps, no test of generalization"))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(lambda i: audit(i, models, folder), SYSTEMS))
    write(folder / "summary.json", dict(systems=results, wall_s=time.perf_counter()-begin,
          pairs=len(results)*(CALIBRATION+HOLDOUT), requests_executed=sum(
              r["requests_per_arm"]*2*(CALIBRATION+HOLDOUT) for r in results)))


if __name__ == "__main__":
    main()
