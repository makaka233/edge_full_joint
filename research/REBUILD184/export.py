"""Export inference-only REBUILD184 checkpoints. Never train or resume.

python -B research/REBUILD184/export.py --sources G1 G2
python -B research/REBUILD184/export.py --sources checkG --check

The requested run's own manifest determines the final update. An explicit
--step before the end, or a verify184 run with --check, stays in a separate
diagnostic directory. The loader for either format is agents.policy184.load.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from agents.policy184 import load
from training.assess178 import _check_action
from training.run178 import uniform_seed
from training.run179 import read_tracks

ROOT = PROJECT / "runs" / "results" / "REBUILD184"
ACTOR_FILES = ("agents/policy184.py", "agents/policy183.py", "agents/reach178.py")


def read(path):
    return json.loads(path.read_text("utf8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_tensors(reference, actual):
    if actual.keys() != reference.keys():
        raise ValueError("state dictionary mismatch")
    for name, x in reference.items():
        y = actual[name]
        if x.dtype != y.dtype or not torch.equal(x, y) or not torch.isfinite(y).all():
            raise ValueError(f"changed or nonfinite tensor {name}")


def load_verified(path, payload):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if (data.keys() != payload.keys() or data["step"] != payload["step"]
            or data["variant"] != payload["variant"]):
        raise ValueError("expected only net, step and variant")
    check_tensors(payload["net"], data["net"])
    net = load(path)
    check_tensors(payload["net"], net.state_dict())
    return net


@torch.no_grad()
def replay(folder, step, full, compact):
    # The k-th archive was drawn BEFORE the k-th update. Validate its
    # behavior using k-1, then compare full and compact k on identical inputs.
    draws = 0
    error = 0.
    traces = []
    for k in sorted({1, step}):
        prior = folder / f"step_{k-1:04d}.pt"
        trace = folder / f"episode_{k:04d}.npz"
        model = load(prior).train()
        traces.append(dict(batch=k, trace_sha256=sha(trace), prior_sha256=sha(prior)))
        trajectories = read_tracks(trace)
        if len(trajectories) != 4 or any(len(path) != 3 for path in trajectories):
            raise ValueError(f"unexpected episode shape {trace}")
        for trajectory in trajectories:
            for item in trajectory:
                args = (item["s"], item["seed"], item["prev"])
                kw = dict(sign=item["sign"], categorical_seed=item["category"])
                ref = item["action"]
                fresh = model.draw(*args, **kw)
                forced = model.draw(*args, **kw, record=ref)
                for result in (fresh, forced):
                    _check_action(result)
                    for key in ("x", "actions", "z", "choices", "forced"):
                        np.testing.assert_array_equal(result[key], ref[key])
                    for key in ("logp", "logz"):
                        diff = float(np.max(np.abs(np.asarray(result[key]) - ref[key])))
                        if not math.isfinite(diff) or diff > 1.e-7:
                            raise ArithmeticError(f"behavior mismatch {trace}, {key}: {diff}")
                        error = max(error, diff)
                # Use the ordinary inference API. It has neither access to
                # the oracle table nor knowledge of the paired training draw.
                observed = {k:v for k,v in item["s"].items() if k != "factor"}
                args = (observed, item["seed"], item["prev"])
                a, b = full.draw(*args), compact.draw(*args)
                unmasked = full.draw(item["s"], item["seed"], item["prev"])
                _check_action(a)
                _check_action(b)
                if a.keys() != b.keys():
                    raise ValueError("different output schema")
                for key in a:
                    np.testing.assert_array_equal(a[key], b[key])
                    np.testing.assert_array_equal(a[key], unmasked[key])
                draws += 1
    return dict(draws=draws, behaviour_draws=draws, behaviour_max_log_error=error,
                traces=traces, exported_policy_exact=True, factor_unobserved=True)


def export(source, step=None, check=False):
    folder = ROOT / source
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", source) or folder.resolve().parent != ROOT.resolve():
        raise ValueError("invalid training directory")
    run = read(folder/"run.json")
    cfg = run["config"]
    variant = cfg["variant"]
    if (cfg["run"] != source or cfg["command"] != ("verify184" if check else "train184")
            or run["init"] != "random" or cfg["mode"] != 7
            or variant not in ("graph", "pair", "blind")
            or run["initial_seed"] != uniform_seed(184, cfg["seed"], 0, 2)):
        raise ValueError("training identity mismatch")
    horizon = int(cfg["updates"])
    step = horizon if step is None else step
    if not 1 <= step <= horizon:
        raise ValueError("step outside the declared training run")
    if step == horizon:
        status = read(folder/"complete.json")
        if status["steps"] != horizon or status["deployments"] != 12*horizon:
            raise ValueError("training run not complete")
    terminal = not check and step == horizon
    target = ROOT / ("inference" if terminal else f"E_exportC{step}")
    if target.resolve().parent != ROOT.resolve():
        raise ValueError("unsafe export directory")
    for name in (*ACTOR_FILES, "training/assess178.py", "training/run179.py", "training/run178.py",
                 "training/flow184.py", "simulation/catalog184.py", "simulation/edge184/operators.json"):
        if sha(PROJECT/name) != run["sources"][name]:
            raise ValueError(f"expected frozen policy or replay implementation for {name}")
    for name in ("edge184/frame.hpp", "edge184/engine.cpp"):
        if sha(PROJECT/"simulation"/name) != run["native"][name]:
            raise ValueError(f"wrong workload revision for {name}")
    src = folder / f"step_{step:04d}.pt"
    src_digest = sha(src)
    data = torch.load(src, map_location="cpu", weights_only=True)
    if data["step"] != step or data["variant"] != variant or "optimizer" not in data:
        raise ValueError("checkpoint identity mismatch")
    payload = {k: data[k] for k in ("net", "variant", "step")}
    full = load(src)
    check_tensors(payload["net"], full.state_dict())
    if (not math.isclose(float(full.temperature), 1., abs_tol=1.e-14, rel_tol=0)
            or sum(p.numel() for p in full.parameters()) != run["parameters"]):
        raise ValueError("checkpoint temperature or parameter count mismatch")
    dest = target / f"{source}_{step:04d}.pt"
    target.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=target) as work:
        candidate = dest if dest.exists() else Path(work)/dest.name
        if candidate != dest:
            torch.save(payload, candidate)
        compact = load_verified(candidate, payload)
        checks = replay(folder, step, full, compact)
        if sha(src) != src_digest:
            raise ValueError("checkpoint changed during export")
        if candidate != dest:
            with dest.open("xb") as out:
                out.write(candidate.read_bytes())
    load_verified(dest, payload)
    result = dict(study="REBUILD184", run=source, seed=cfg["seed"], step=step, variant=variant,
                  role="terminal" if terminal else "export-check",
                  run_sha256=sha(folder/"run.json"), horizon=horizon,
                  source_commit=run["version"], source_sha256=src_digest,
                  source_bytes=src.stat().st_size, file=dest.name,
                  inference_sha256=sha(dest), inference_bytes=dest.stat().st_size,
                  dll_sha256=run["dll_sha256"], policy_sources={k: run["sources"][k] for k in ACTOR_FILES},
                  export_sha256=sha(Path(__file__)), torch=str(torch.__version__),
                  parameters=sum(p.numel() for p in compact.parameters()), temperature=float(compact.temperature),
                  all_tensors_exact=True, optimizer_in_export=False, **checks)
    report = dest.with_suffix(".json")
    if report.exists():
        if json.loads(report.read_text("utf8")) != result:
            raise FileExistsError(f"preserving conflicting evidence at {report}")
    else:
        with report.open("x", encoding="utf8") as out:
            json.dump(result, out, allow_nan=False, indent=2)
    print(dest, result["draws"], result["behaviour_max_log_error"], result["inference_sha256"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sources", nargs="+", required=True)
    p.add_argument("--step", type=int, help="default is each run's predeclared final step")
    p.add_argument("--check", action="store_true", help="verify184 runs only, never publish terminal models")
    args = p.parse_args()
    if len(set(args.sources)) != len(args.sources):
        p.error("duplicate source")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for name in args.sources:
        export(name, args.step, args.check)


if __name__ == "__main__":
    main()
