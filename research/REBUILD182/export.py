"""Export compact, inference-only REBUILD182 weights and check archived draws.

From the project root: python -B research/REBUILD182/export.py
Use --sources G1 for one model. --step 32 is a separate tool check.
The loader is agents.policy182.load(path). No simulation or parameter updates.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from agents.policy182 import load
from training.assess178 import _check_action
from training.run179 import read_tracks

ROOT = PROJECT / "runs" / "results" / "REBUILD182"
SOURCES = ("G1", "G2", "L1", "L2")
ACTOR_FILES = ("agents/policy182.py", "agents/policy180.py", "agents/policy178.py", "agents/reach178.py")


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
    for k in (1, step):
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
                a, b = full.draw(*args, **kw), compact.draw(*args, **kw)
                _check_action(a)
                _check_action(b)
                if a.keys() != b.keys():
                    raise ValueError("different output schema")
                for key in a:
                    np.testing.assert_array_equal(a[key], b[key])
                draws += 1
    return dict(draws=draws, behaviour_draws=draws, behaviour_max_log_error=error,
                traces=traces, exported_policy_exact=True)


def export(source, step):
    folder = ROOT / source
    target = ROOT / ("inference" if step == 1280 else "E_export32")
    run = json.loads((folder/"run.json").read_text("utf8"))
    cfg = run["config"]
    variant = "graph" if source.startswith("G") else "shared"
    if (cfg["run"] != source or cfg["command"] != "train182" or run["init"] != "random"
            or cfg["seed"] != 182000 + int(source[1]) or cfg["mode"] != 7
            or cfg["variant"] != variant or cfg["updates"] != 1280):
        raise ValueError("training identity mismatch")
    for name in ACTOR_FILES:
        if sha(PROJECT/name) != run["sources"][name]:
            raise ValueError(f"expected frozen policy implementation for {name}")
    src = folder / f"step_{step:04d}.pt"
    src_digest = sha(src)
    data = torch.load(src, map_location="cpu", weights_only=True)
    if data["step"] != step or data["variant"] != variant:
        raise ValueError("checkpoint identity mismatch")
    payload = {k: data[k] for k in ("net", "variant", "step")}
    full = load(src)
    check_tensors(payload["net"], full.state_dict())
    if not math.isclose(float(full.temperature), .18 + .82*math.exp(-step/55.), abs_tol=1.e-14, rel_tol=0):
        raise ValueError("checkpoint temperature mismatch")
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
    result = dict(study="REBUILD182", run=source, seed=cfg["seed"], step=step, variant=variant,
                  role="terminal" if step == 1280 else "export-check",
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
    p.add_argument("--sources", nargs="+", choices=SOURCES, default=SOURCES)
    p.add_argument("--step", type=int, choices=(32, 1280), default=1280)
    args = p.parse_args()
    if len(set(args.sources)) != len(args.sources):
        p.error("duplicate source")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for name in args.sources:
        export(name, args.step)


if __name__ == "__main__":
    main()
