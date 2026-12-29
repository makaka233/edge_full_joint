"""Export inference-only REBUILD188 checkpoints. Never train or resume.

python -B research/REBUILD188/export.py --sources G1 G2
python -B research/REBUILD188/export.py --sources auditG --check

The requested run's own manifest determines the final update. An explicit
--step before the end, or a verify188 run with --check, stays in a separate
diagnostic directory. The loader for either format is agents.policy188.load.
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
from agents.policy188 import load
from training.assess178 import _check_action
from training.run178 import uniform_seed
from training.run179 import read_tracks
from simulation.catalog187 import table187

ROOT = PROJECT / "runs" / "results" / "REBUILD188"
ACTOR_FILES = ("agents/policy188.py", "agents/reach178.py")


def read(path):
    return json.loads(path.read_text("utf8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def registered(source, cfg):
    if (source not in ("G1", "T1", "G2", "T2") or cfg["seed"] != 188000+int(source[1])
            or cfg["variant"] != ("graph" if source[0] == "G" else "pair")
            or cfg["updates"] != 2048):
        raise ValueError("unexpected official run, seed, variant or final step")


def catalog(run):
    # The published 188 runner pins an exact private copy of the 187 engine.
    # Bind to the recorded identity, never build or execute a DLL here.
    dll = ROOT / run["dll"]
    manifest = dll.with_suffix(".json")
    if (dll.resolve().parent != ROOT.resolve() or manifest.resolve().parent != ROOT.resolve()
            or not re.fullmatch(r"agentd187_[0-9a-f]+\.dll", run["dll"])
            or sha(dll) != run["dll_sha256"] or sha(manifest) != run["manifest_sha256"]):
        raise ValueError("engine identity mismatch")
    meta = read(manifest)
    if meta["sha256"] != run["dll_sha256"] or meta["sources"] != run["native"]:
        raise ValueError("engine manifest mismatch")
    if hashlib.sha256(np.ascontiguousarray(table187()).tobytes()).hexdigest() != run["table_sha256"]:
        raise ValueError("workload identity mismatch")


def evidence(folder, step, run):
    """Bind behavior replay to the checkpoints and trajectories logged at sampling time."""
    files = {0: run["initial_sha256"]}
    traces = {}
    with (folder/"updates.jsonl").open(encoding="utf8") as records:
        for k in range(1, step+1):
            row = json.loads(next(records, "null"))
            if (not row or row["step"] != k or row["checkpoint"] != f"step_{k:04d}.pt"
                    or row["trace"] != f"episode_{k:04d}.npz" or row["temperature"] != 1. or row["mode"] != run["config"]["mode"]
                    or row["scored"] != 9 or row["length"] != 9 or row["deployments"] != 9*k
                    or row["periods"] != 3 or row["paths"] != 4 or row["extra"] != int(k%4 != 0)
                    or not 0 <= row["replay"] <= 1.e-7):
                raise ValueError(f"missing or inconsistent update {k} in {folder}")
            files[k] = row["checkpoint_sha256"]
            traces[k] = row["trace_sha256"]
    for k in {0, step-1, step}:
        path = folder/f"step_{k:04d}.pt"
        if files[k] != sha(path):
            raise ValueError(f"checkpoint identity mismatch {path}")
    for k in {1, step}:
        path = folder/f"episode_{k:04d}.npz"
        if traces[k] != sha(path):
            raise ValueError(f"trajectory identity mismatch {path}")
    return files[step]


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


def unique_draws(trajectories, batch, seed):
    """Four full paths contain nine physical decisions plus three shared prefix copies."""
    for lane, path in enumerate(trajectories):
        for t, item in enumerate(path):
            branch = lane if lane == t+1 else 0
            keys = tuple(int(np.random.SeedSequence([188, seed, role, batch, t, branch])
                             .generate_state(1)[0]) for role in (3, 4))
            if keys != (item["seed"], item["category"]) or item["sign"] != 1:
                raise ValueError(f"unexpected draws at {(batch, lane, t)}")
            if lane and t < lane-1:
                main = trajectories[0][t]
                np.testing.assert_array_equal(item["fp"], main["fp"])
                for attr in ("s", "action", "y"):
                    for key in main[attr]:
                        np.testing.assert_array_equal(main[attr][key], item[attr][key])
                continue
            yield item


def legal(state, action):
    _check_action(action)
    x = np.asarray(action["x"])
    if (x.shape != (22, 32) or not np.isin(x, (0, 1)).all() or not x.any(1).all()
            or np.any(x.T @ state["stages"][:, 6:8] > state["nodes"][:, 1:3])):
        raise ValueError("illegal deployment")


@torch.no_grad()
def replay(folder, step, full, compact, seed):
    # The k-th archive was drawn BEFORE the k-th update. Validate its
    # behavior using k-1, then compare full and compact k on identical inputs.
    draws = 0
    error = 0.
    traces = []
    for k in sorted({1, step}):
        prior = folder / f"step_{k-1:04d}.pt"
        trace = folder / f"episode_{k:04d}.npz"
        model = load(prior)
        traces.append(dict(batch=k, trace_sha256=sha(trace), prior_sha256=sha(prior)))
        trajectories = read_tracks(trace)
        if len(trajectories) != 4 or any(len(path) != 3 for path in trajectories):
            raise ValueError(f"unexpected episode shape {trace}")
        items = list(unique_draws(trajectories, k, seed))
        if len(items) != 9:
            raise ValueError("expected exactly nine scored decisions")
        for item in items:
            args = (item["s"], item["seed"], item["prev"])
            kw = dict(sign=item["sign"], categorical_seed=item["category"])
            ref = item["action"]
            fresh = model.draw(*args, **kw)
            forced = model.draw(*args, **kw, record=ref)
            for result in (fresh, forced):
                legal(item["s"], result)
                for key in ("x", "actions", "z", "choices", "forced"):
                    np.testing.assert_array_equal(result[key], ref[key])
                for key in ("logp", "logz"):
                    diff = float(np.max(np.abs(np.asarray(result[key]) - ref[key])))
                    if not math.isfinite(diff) or diff > 1.e-7:
                        raise ArithmeticError(f"behavior mismatch {trace}, {key}: {diff}")
                    error = max(error, diff)
            scored = model.score(item["s"], item["prev"], fresh).numpy()
            diff = float(np.max(np.abs(scored-ref["logp"])))
            if not math.isfinite(diff) or diff > 1.e-7:
                raise ArithmeticError(f"policy score replay error {trace}: {diff}")
            error = max(error, diff)
            # Per-stage work is observable in 188. Only a single work
            # multiplier per stage is needed, shared across all 32 hosts.
            observed = dict(item["s"])
            factor = observed["factor"]
            if factor.shape != (22,32) or np.ptp(factor,axis=1).max() != 0.:
                raise ValueError("an execution coefficient depends on the host")
            observed["factor"] = np.broadcast_to(factor[:,:1], (22,32))
            args = (observed, item["seed"], item["prev"])
            a, b = full.draw(*args), compact.draw(*args)
            original = full.draw(item["s"], item["seed"], item["prev"])
            legal(observed, a)
            legal(observed, b)
            if a.keys() != b.keys():
                raise ValueError("different output schema")
            for key in a:
                np.testing.assert_array_equal(a[key], b[key])
                np.testing.assert_array_equal(a[key], original[key])
            draws += 1
    return dict(draws=draws, behaviour_draws=draws, behaviour_max_log_error=error,
                archive_entries=12*len(traces), verified_shared_prefix_copies=3*len(traces),
                traces=traces, exported_policy_exact=True, stage_factor_host_independent=True)


def export(source, step=None, check=False):
    folder = ROOT / source
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", source) or folder.resolve().parent != ROOT.resolve():
        raise ValueError("invalid training directory")
    run = read(folder/"run.json")
    cfg = run["config"]
    variant = cfg["variant"]
    if (cfg["run"] != source or cfg["command"] != ("verify188" if check else "train188")
            or run["init"] != "random" or cfg["mode"] != 14 or cfg["workers"] < 1
            or run["rng_experiment"] != 188
            or variant not in ("graph", "pair")
            or run["initial_seed"] != uniform_seed(188, cfg["seed"], 0, 2)):
        raise ValueError("training identity mismatch")
    if not check:
        registered(source, cfg)
    horizon = int(cfg["updates"])
    step = horizon if step is None else step
    if not 1 <= step <= horizon:
        raise ValueError("step outside the declared training run")
    catalog(run)
    src_digest = evidence(folder, step, run)
    if step == horizon:
        status = read(folder/"complete.json")
        if (status["steps"] != horizon or status["deployments"] != 9*horizon
                or status["checkpoint_sha256"] != src_digest):
            raise ValueError("training run not complete")
    terminal = not check and step == horizon
    target = ROOT / ("inference" if terminal else f"E_export{step}")
    if target.resolve().parent != ROOT.resolve():
        raise ValueError("unsafe export directory")
    for name in ACTOR_FILES + ("training/assess178.py", "training/run179.py", "training/run178.py"):
        if sha(PROJECT/name) != run["sources"][name]:
            raise ValueError(f"expected frozen policy or replay implementation for {name}")
    src = folder / f"step_{step:04d}.pt"
    data = torch.load(src, map_location="cpu", weights_only=True)
    if data["step"] != step or data["variant"] != variant or not {"optimizer", "control", "fit"} <= data.keys():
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
        checks = replay(folder, step, full, compact, cfg["seed"])
        if sha(src) != src_digest:
            raise ValueError("checkpoint changed during export")
        if candidate != dest:
            with dest.open("xb") as out:
                out.write(candidate.read_bytes())
    load_verified(dest, payload)
    result = dict(study="REBUILD188", mode=cfg["mode"], run=source, seed=cfg["seed"], step=step, variant=variant,
                  role="terminal" if terminal else "export-check",
                  run_sha256=sha(folder/"run.json"), horizon=horizon,
                  source_commit=run["version"], source_sha256=src_digest,
                  source_bytes=src.stat().st_size, file=dest.name,
                  inference_sha256=sha(dest), inference_bytes=dest.stat().st_size,
                  dll=run["dll"], dll_sha256=run["dll_sha256"], policy_sources={k: run["sources"][k] for k in ACTOR_FILES},
                  manifest_sha256=run["manifest_sha256"], table_sha256=run["table_sha256"],
                  queue_definition=run["queue_definition"], served_definition=run["served_definition"],
                  endpoint="last CPU completion", initial_sha256=run["initial_sha256"],
                  export_sha256=sha(Path(__file__)), torch=str(torch.__version__),
                  parameters=sum(p.numel() for p in compact.parameters()), temperature=float(compact.temperature),
                  all_tensors_exact=True, optimizer_in_export=False, control_in_export=False, **checks)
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
    p.add_argument("--check", action="store_true", help="verify188 runs only, never publish terminal models")
    args = p.parse_args()
    if len(set(args.sources)) != len(args.sources):
        p.error("duplicate source")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for name in args.sources:
        export(name, args.step, args.check)


if __name__ == "__main__":
    main()
