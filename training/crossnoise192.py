"""H6 two-arm score audit, entered via study192 crossnoise. See CROSS_NOISE.md."""
import argparse
import json
import os
from pathlib import Path
import time

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector

from research.REBUILD192 import compatibility as compat, cross_noise_report as analysis
from research.REBUILD192 import ensemble_audit as provenance, h6_audit as history
from research.REBUILD192.paired_runs import digest, folder, read
from simulation.catalog192 import key
from training import impact192, transfer192
from training.ensemble192 import frozen
from training.learn192 import vector
from training.run192 import start, write

SOURCE = "h6_joint"
SEED, STEPS, END = 192941, 12, 640
require = analysis.require


def plan(updates):
    """Select complete source updates, before examining any individual scores."""
    require(len(updates) == END and all(r["update"] == j for j, r in enumerate(updates, 1)),
            "need the exact committed prefix")
    result = {}
    for split, begin, count in (("fit", 385, 7), ("holdout", 513, 19)):
        flags, controls = [], []
        for i in range(begin, begin+128):
            severe = np.array([x["severe"] for x in updates[i-1]["pair"]])
            require(severe.shape == (2, STEPS) and severe.dtype == bool, "bad severity")
            (flags if severe.any() else controls).append(i)
        require(len(flags) == count, "unexpected severe census")
        seed = key("audit", begin, "crossnoise_control")
        sample = np.random.default_rng(seed).permutation(controls)[:count].tolist()
        result[split] = [dict(update=u, severe=u in flags, split=split,
                              inclusion=1. if u in flags else count/len(controls),
                              weight=1. if u in flags else len(controls)/count)
                         for u in sorted(flags+sample)]
        if split == "fit":
            result["probe"] = [flags[0], sample[0]]
    return result


def tape_path(row):
    return folder(SOURCE)/f"e{row['update']:05d}_{row['index']}_{row['arm']}.npz"


def past(episodes):
    """A single historical b per step. No actor decisions or fitted model."""
    cumulative = []
    for row in episodes[4*256:4*384]:
        with np.load(tape_path(row), allow_pickle=False) as data:
            area = data["exposure"].sum(axis=1)
        require(area.shape == (STEPS,) and (area >= 0).all(), "invalid historical exposure")
        np.testing.assert_allclose(area.sum(), row["total"], rtol=2.e-8)
        cumulative.append(area[::-1].cumsum()[::-1])
    matrix = np.stack(cumulative)
    require(matrix.shape == (512, STEPS) and np.isfinite(matrix).all(), "wrong historical window")
    return dict(first=257, last=384, episodes=len(matrix), sha=digest(matrix.tobytes()),
                mean=matrix.mean(axis=0).tolist())


@torch.enable_grad()
def arm_scores(actor, traces):
    """One complete path score per deployment. Do not change parameter.grad."""
    params = tuple(actor.parameters())
    error, scores = 0., []
    for tr in traces:
        pick, _ = tr.replay(actor)
        lp = pick.detach().numpy()
        require(lp.shape == tr.logp.shape and np.isfinite(lp).all() and np.isfinite(tr.logp).all(),
                "invalid path replay")
        error = max(error, float(np.max(np.abs(lp-tr.logp))))
        require(error <= 1.e-7, "path mismatch")
        grad = torch.autograd.grad(pick.sum(), params)
        scores.append(parameters_to_vector(grad).detach().numpy())
    scores = np.stack(scores)
    require(scores.dtype == np.float64 and np.isfinite(scores).all(), "invalid actor score")
    return scores, error


def verify_batch(record, arrays, b, displacement):
    scores, area, peaks, errors = (arrays[k] for k in ("scores", "area", "peaks", "errors"))
    require(scores.shape == (2, 2, STEPS, len(displacement)) and area.shape == peaks.shape == scores.shape[:3]
            and errors.shape == (2, 2) and np.isfinite(peaks).all() and (peaks >= 0).all()
            and ((errors >= 0.) & (errors <= 1.e-7)).all(), "wrong replay shape or error")
    terms = analysis.terms(scores, area, b)
    raw = terms["raw"]
    for i, pair in enumerate(record["pair"]):
        gap = np.cumsum((area[i, 0]-area[i, 1])[::-1])[::-1]
        inc = -np.diff(np.r_[gap, 0.])
        np.testing.assert_array_equal(inc, pair["source_area_gap"])
        np.testing.assert_array_equal((peaks[i] > 10000).any(0), pair["severe"])
        np.testing.assert_allclose(errors[i].max(), pair["max_error"], rtol=0., atol=1.e-13)
        pieces = inc[:, None]*np.cumsum(.5*(scores[i, 0]-scores[i, 1]), axis=0)
        np.testing.assert_allclose(np.linalg.norm(pieces, axis=1), pair["contribution_norm"],
                                   rtol=1.e-8, atol=1.e-5)
        np.testing.assert_allclose(np.linalg.norm(raw[i]), pair["norm"], rtol=1.e-8, atol=1.e-5)
    step = analysis.unit(raw).mean(axis=0)
    total = raw.sum(axis=0)
    np.testing.assert_allclose(np.linalg.norm(total), record["raw_norm"], rtol=1.e-8, atol=1.e-5)
    cosine = analysis.unit(total)@analysis.unit(step)
    np.testing.assert_allclose([np.linalg.norm(step), cosine, np.linalg.norm(displacement)],
                               [record["direction_norm"], record["cosine"], record["delta"]],
                               rtol=1.e-9, atol=1.e-12)
    np.testing.assert_allclose(.04*step, displacement, rtol=1.e-9, atol=1.e-13)
    return terms, float(np.max(abs(.04*step-displacement)))


def source_arm(row, counts):
    path = tape_path(row)
    tape = history.tape(path, row, counts)
    info = dict(file=path.name, sha=digest(path.read_bytes()), external=history.identity(row, tape),
                market=history.market_check(tape, row, counts), rates=digest(tape["rates"].tobytes()))
    area = tape["exposure"].sum(axis=1)
    peak = tape["frames"][:, 4].reshape(STEPS, 8).max(1)
    return info, area, peak, tape["history"][:8].sum((0, 1))


def canonical_row(row):
    # Convert the native simulator's NumPy scalars just as add_json does.
    return compat.row_bytes(json.loads(json.dumps(row, allow_nan=False, default=lambda x: x.tolist())))


def collect(u, model, rows):
    scores, errors = [], []
    for case, row in zip(impact192.worlds(u), rows, strict=True):
        ep = transfer192.archive(case, model, u)
        require(canonical_row(ep.row) == compat.row_bytes(row), "non-timing ledger mismatch")
        s, error = arm_scores(model[0], ep.traces)
        scores.append(s)
        errors.append(error)
        del ep
    return np.stack(scores).reshape(2, 2, STEPS, -1), np.array(errors).reshape(2, 2)


def batch(spec, logs, baseline, out, reuse=None):
    tick = time.perf_counter()
    u = spec["update"]
    old, before = frozen(SOURCE, u-1)
    new, after = frozen(SOURCE, u)
    rows = logs["episodes"][4*u-4:4*u]
    info, area, peaks, counts = zip(*(source_arm(row, old[3]) for row in rows))
    for a, b in zip(info[::2], info[1::2]):
        require(all(a[k] == b[k] for k in ("external", "market", "rates")), "different common inputs")
    np.testing.assert_array_equal(new[3][:-2], old[3])
    np.testing.assert_array_equal(new[3][-2:], np.stack(counts[::2]))
    metadata = dict(**spec, before=before, after=after, arms=list(info))
    name = f"scores_{u:05d}.npz"
    label = f"row_{u:05d}.json"
    path = out/name
    if reuse is None:
        scores, errors = collect(u, old, rows)
        arrays = dict(scores=scores, errors=errors, area=np.stack(area).reshape(2, 2, STEPS),
                      peaks=np.stack(peaks).reshape(2, 2, STEPS))
    else:
        record = read(reuse/label)
        require(all(record[k] == v for k, v in metadata.items()) and not record["reused"],
                "probe checkpoint or archive mismatch")
        content = (reuse/name).read_bytes()
        require(record["score_sha"] == digest(content), "probe score checksum")
        import io
        with np.load(io.BytesIO(content), allow_pickle=False) as f:
            require(sorted(f.files) == ["area", "errors", "peaks", "scores"], "probe array keys")
            arrays = dict(f)
        np.testing.assert_array_equal(arrays["area"], np.stack(area).reshape(2, 2, STEPS))
        np.testing.assert_array_equal(arrays["peaks"], np.stack(peaks).reshape(2, 2, STEPS))
    require(arrays["scores"].dtype == np.float64 and vector(old[0]).numel() == 3387,
            "unexpected actor or dtype")
    displacement = (vector(old[0])-vector(new[0])).numpy()
    terms, error = verify_batch(logs["updates"][u-1], arrays, baseline, displacement)
    severe_arms = (arrays["peaks"] > 10000).any(2)
    require(bool(severe_arms.any()) == spec["severe"], "bad sampling stratum")
    if reuse is None:
        np.savez_compressed(path, **arrays)
    else:
        with path.open("xb") as f:
            f.write(content)
    metadata.update(score_sha=digest(path.read_bytes()), max_error=float(arrays["errors"].max()),
                    severe_arms=severe_arms.tolist(), displacement_error=error,
                    reused=reuse is not None, seconds=time.perf_counter()-tick)
    write(out/label, metadata)
    print(f"{u} {'verified probe' if reuse is not None else 'replayed'} {metadata['seconds']:.2f}s", flush=True)
    return dict(**spec, severe_pairs=severe_arms.any(1).tolist(), terms=terms), metadata


def probe_source(path, inputs, meta):
    report = read(path/"summary.json")
    run = read(path/"run.json")
    provenance.verify_version(meta, SOURCE, run)
    ids = inputs["sample"]["probe"]
    require(run["argv"][1:3] == ["study192", "crossnoise"] and report["stage"] == "probe"
            and report["ids"] == ids and report["run_sha"] == digest((path/"run.json").read_bytes())
            and report["inputs_sha"] == digest((path/"inputs.json").read_bytes())
            and read(path/"inputs.json") == inputs, "different probe inputs or provenance")
    for i in ids:
        require(report["row_sha"][str(i)] == digest((path/f"row_{i:05d}.json").read_bytes()),
                "probe evidence changed")
    return digest((path/"summary.json").read_bytes())


def parse(argv):
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--stage", required=True, choices=("probe", "full"))
    p.add_argument("--reuse")
    p.add_argument("--workers", type=int, default=1, choices=(1,))
    args = p.parse_args(argv)
    require((args.stage == "full") == (args.reuse is not None) and args.run != args.reuse,
            "full requires a distinct, completed timing probe")
    require(args.run.isidentifier() and not folder(args.run).exists(), "use a fresh output folder")
    return args


def main(argv=None):
    args = parse(argv)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    tick = time.perf_counter()
    meta, _ = provenance.training_sources()
    logs = history.prefix(folder(SOURCE), END, SEED, 1536)
    sample = plan(logs["updates"])
    baseline = past(logs["episodes"])
    files = [Path(__file__), Path(analysis.__file__), Path(analysis.__file__).with_name("CROSS_NOISE.md"),
             Path(transfer192.__file__), Path(impact192.__file__)]
    inputs = dict(sample=sample, past=baseline, prefix=logs["info"], source=SOURCE,
                  source_run_sha=digest((folder(SOURCE)/"run.json").read_bytes()),
                  files={f.name: digest(f.read_bytes()) for f in files})
    probe = folder(args.reuse) if args.reuse else None
    probe_sha = probe_source(probe, inputs, meta) if probe else None
    out = start(args)
    run = read(out/"run.json")
    version = provenance.verify_version(meta, SOURCE, run)
    require(run["argv"][1:3] == ["study192", "crossnoise"], "use project entry point")
    write(out/"inputs.json", inputs)
    report = dict(stage=args.stage, workers=1, probe=args.reuse, probe_sha=probe_sha,
                  run_sha=digest((out/"run.json").read_bytes()), version=version,
                  inputs_sha=digest((out/"inputs.json").read_bytes()), ids=[], row_sha={}, timing={})

    def execute(spec):
        u = spec["update"]
        reuse = probe if u in sample["probe"] else None
        data, log = batch(spec, logs, baseline["mean"], out, reuse)
        report["ids"].append(u)
        report["row_sha"][u] = digest((out/f"row_{u:05d}.json").read_bytes())
        report["timing"][u] = log["seconds"]
        return data

    if args.stage == "probe":
        by_id = {spec["update"]: spec for spec in sample["fit"]}
        for u in sample["probe"]:
            execute(by_id[u])
        report["rough_remaining_seconds_at_probe_mean"] = 25.*sum(report["timing"].values())
    else:
        fit = [execute(spec) for spec in sample["fit"]]
        write(out/"calibration.json", analysis.fit(fit))
        locked = digest((out/"calibration.json").read_bytes())
        cal = read(out/"calibration.json")
        write(out/"fit.json", analysis.summary(fit, cal))
        holdout = [execute(spec) for spec in sample["holdout"]]
        require(locked == digest((out/"calibration.json").read_bytes()), "modified calibration")
        report["calibration_sha"] = locked
        results = analysis.summary(holdout, cal)
        write(out/"holdout.json", results)
        report["verdict"] = analysis.verdict(cal, results)
        report["primary"] = results["methods"]["primary"]
    report["seconds"] = time.perf_counter()-tick
    report["score_file_bytes"] = sum(p.stat().st_size for p in out.glob("scores_*.npz"))
    write(out/"summary.json", report)
    print(f"{out.name} {report.get('verdict', 'timing only')} {report['seconds']:.2f}s", flush=True)
