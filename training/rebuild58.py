"""Shared Agent-D acceptance runner. See research/REBUILD57/PROTOCOL.md."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from time import time

import numpy as np
import torch

from agents.deployment.global_graph import GlobalActor, PrefixCost
from .environment import load_library, read_catalog, read_routes
from .global_rollout import Lane, collect, restore_checkpoint, write_checkpoint
from .global_update import update
from .remote import exclusive, is_active
from .rollout import atomic, digest

ROOT = Path("runs/results/REBUILD58")
CONFIG = Path("configs/rebuild58.json")


@dataclass(frozen=True)
class Trial:
    run: Path
    engine: Path
    expected_sha: str | None = None

    def engine_hash(self):
        actual = digest(self.engine)
        if self.expected_sha is not None and actual != self.expected_sha:
            raise ValueError("unexpected REBUILD61 engine hash")
        return actual

    def load(self):
        self.engine_hash()
        dll = load_library(self.engine)
        if not hasattr(dll, "rebuild58_risk"):
            raise ValueError("wrong engine")
        catalog = read_catalog(dll)
        if self.expected_sha is not None:
            if dll.rebuild60_version() != 600 or sorted(catalog.links[:, 2]) != (
                    [2000]*64 + [4000]*32 + [8000]*8):
                raise ValueError("expected indexed service with 2/4/8 Gbps links")
        return dll, catalog, read_routes(dll)


TRIALS = {
    "rebuild58": Trial(ROOT/"first", ROOT/"engine.dll"),
    "rebuild62": Trial(ROOT.parent/"REBUILD62"/"first", Path("tests/fixtures/rebuild62/engine.dll"),
                       "6e36c06b4cfe6f3526ca449078aacb1c033e13acba779da86e2db7129d10fe3f"),
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def plan(resume, trial, *, preview=False):
    cfg = read(CONFIG)
    if trial.expected_sha is not None:
        if sys.platform != "win32" or sys.maxsize <= 2**32 or platform.machine().lower() not in ("amd64", "x86_64"):
            raise RuntimeError("Windows x64 Python required")
        if digest(CONFIG) != "6368eabf98491ffc6c4fc85cdaf17c00616cc9930899cedeed526c16ba6d1df3":
            raise ValueError("expected the original REBUILD58 configuration")
    if (cfg["window"], cfg["lanes"], cfg["batch"], cfg["updates"], cfg["versions"],
            cfg["wall_seconds"]) != (168, 8, 4, 168, [0, 84, 168], 21600):
        raise ValueError("unapproved training budget")
    manifest = trial.run/"manifest.json"
    if manifest.exists() != resume:
        raise ValueError("new run requires an empty plan; use resume for the same run")
    prior = read(manifest) if resume else None
    sha = prior["source_commit"] if prior else subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True).strip()
    subprocess.run(["git", "diff", "--quiet", sha, "--", "agents/deployment",
                    "training", "simulation/native", "configs/rebuild58.json"], check=True)
    start = prior["start"] if prior else time()
    info = dict(source_commit=sha, config=cfg, start=start, deadline=start+cfg["wall_seconds"],
                torch=str(torch.__version__), python=platform.python_version(), numpy=np.__version__,
                engine=trial.engine_hash(), config_sha=digest(CONFIG),
                streams="external=base+16*(lane+8*episode); NumPy=[model_seed,external,period,58]")
    if trial.expected_sha is not None:
        info.update(engine_path=trial.engine.as_posix(), bandwidth_mbps=[2000, 4000, 8000])
    if prior and info != prior:
        raise ValueError("changed binary, software or config")
    if not resume and not preview:
        atomic(manifest, info)
    return info


def preflight(trial):
    existing = (trial.run/"manifest.json").exists()
    info = plan(existing, trial, preview=True)
    _, catalog, routes = trial.load()
    GlobalActor(catalog, routes)
    PrefixCost(catalog, routes)
    print(json.dumps(dict(commit=info["source_commit"], python=info["python"], torch=info["torch"],
                          numpy=info["numpy"], logical_cpus=os.cpu_count(),
                          free_gib=round(shutil.disk_usage(".").free/2**30, 2),
                          engine_sha256=info["engine"], bandwidth_mbps=info["bandwidth_mbps"],
                          config=info["config"], existing_run=existing), indent=2))
    print("Preflight OK. No training started.")


def status(run, stage, **fields):
    atomic(run/"status.json", dict(stage=stage, pid=os.getpid(),
                                  time=datetime.now().isoformat(), **fields))


def restore_models(state, actor, critic, opts):
    actor.load_state_dict(state["actor"])
    critic.load_state_dict(state["critic"])
    for opt, saved in zip(opts, state["optimizers"], strict=True):
        opt.load_state_dict(saved)


def train(ctx, lanes, actor, critic, pool, run):
    cfg, catalog, deadline = ctx
    folder = run/"train"
    folder.mkdir(exist_ok=True)
    opts = (torch.optim.Adam(actor.parameters(), lr=cfg["learning_rate"]),
            torch.optim.Adam(critic.parameters(), lr=cfg["critic_lr"]))
    version = 0
    if (folder/"latest.pt").exists():
        state = restore_checkpoint(folder, lanes)
        restore_models(state, actor, critic, opts)
        version = state["generation"]
        # A crash can separate an atomic checkpoint from its small JSON reports.
        restore_reports(run, version, state.get("update_record"))
        del state
    if version in cfg["versions"]:
        atomic(run/f"actor-{version}.pt", actor.state_dict())
    while version < cfg["updates"]:
        start = time()
        blocks = collect(pool, lanes, actor, catalog, version, folder, version*4+1, 4,
                         deadline, lambda **s: status(run, "training", **s))
        stats = update(actor, critic, opts, catalog, blocks, version, cfg["max_grad_norm"])
        for row in stats["samples"]:
            if row["boot"] is not None:
                lanes[row["lane"]].previous_estimate = row["boot"]
        version += 1
        if version <= 2:
            for net in ("actor", "critic"):
                if not stats[net]["displacement"] or (version == 2 and not stats[net]["graph_norm"]):
                    raise RuntimeError(f"pilot {net} did not learn through the readout")
        stats.update(version=version, batch_s=time()-start)
        write_checkpoint(folder, version, lanes, actor=actor.state_dict(), critic=critic.state_dict(),
                         optimizers=[opt.state_dict() for opt in opts], update_record=stats)
        if version == 1:
            restored = restore_checkpoint(folder, lanes)
            restore_models(restored, actor, critic, opts)
            stats["restored"] = True
        if version in cfg["versions"]:
            atomic(run/f"actor-{version}.pt", actor.state_dict())
        stats.update(batch_s=time()-start)
        atomic(folder/f"update-{version:03d}.json", stats)
        brief = {k: stats[k] for k in ("version", "batch_s", "failures", "mean_reward", "mean_replicas")}
        print("committed", brief, flush=True)
        status(run, "committed", **brief)
        if version == 2:
            atomic(run/"pilot.json", [read(folder/"update-001.json"), stats])
        if time() >= deadline:
            raise TimeoutError("deadline after committed update")


def restore_reports(run, version, record):
    folder = run/"train"
    path = folder/f"update-{version:03d}.json"
    if record and not path.exists():
        if record["version"] != version:
            raise RuntimeError("checkpoint report mismatch")
        if version == 1:
            record["restored"] = True
        atomic(path, record)
    if version == 2 and not (run/"pilot.json").exists():
        atomic(run/"pilot.json", [read(folder/"update-001.json"), read(path)])


def evaluate(ctx, lanes, actor, pool, version, run):
    _, catalog, deadline = ctx
    folder = run/f"eval-{version}"
    folder.mkdir(exist_ok=True)
    actor.load_state_dict(torch.load(run/f"actor-{version}.pt", map_location="cpu", weights_only=True))
    actor.eval()
    generation = 0
    if (folder/"latest.pt").exists():
        generation = restore_checkpoint(folder, lanes)["generation"]
    while any(lane.final is None for lane in lanes):
        if generation >= 42:
            raise RuntimeError("evaluation horizon exceeded")
        collect(pool, lanes, actor, catalog, version, folder, 4*generation+1, 4, deadline,
                lambda **s: status(run, "evaluation", **s))
        generation += 1
        write_checkpoint(folder, generation, lanes)
    rows = [lane.final for lane in lanes]
    atomic(folder/"frozen.json", dict(results=rows, history=[lane.history for lane in lanes]))


def assess(evals):
    def delay(rows):
        return 1000*sum(r["report"]["delay"] for r in rows)/sum(r["report"]["arrived"] for r in rows)
    def complete(rows):
        return all(r["report"]["done"] for r in rows)
    report = {}
    for v, record in evals.items():
        rows = record["results"]
        failures = sum(r["failed"] for r in rows)
        ms = [delay([r]) if r["report"]["done"] else None for r in rows]
        mean = delay(rows) if complete(rows) else None
        report[str(v)] = dict(failures=failures, complete=sum(r["report"]["done"] for r in rows),
                              pooled_ms=mean, delays_ms=ms, below_1s=sum(m is not None and m<1000 for m in ms),
                              passed_1s=not failures and mean is not None and mean < 1000)
    for v in (0, 84):
        first, final = evals[v], evals[168]
        if [r["seed"] for r in first["results"]] != [r["seed"] for r in final["results"]]:
            raise RuntimeError("mismatched evaluation seeds")
        for a, b in zip(first["history"], final["history"], strict=True):
            for left, right in zip(a, b):
                # A stopped partial period cannot be compared to a complete one.
                if left[3] != right[3] or (left[0] == right[0] and left[1:3] != right[1:3]):
                    raise RuntimeError("evaluation exogenous mismatch")
            if len(a) == len(b) == 168 and a[-1][0] >= 168*7200 and b[-1][0] >= 168*7200:
                if a[-1][1:3] != b[-1][1:3]:
                    raise RuntimeError("final demand mismatch")
        x, y = report[str(v)], report["168"]
        gains = [1-b/a if a and b is not None else None
                 for a, b in zip(x["delays_ms"], y["delays_ms"])]
        usable = x["complete"] == y["complete"] == 8 and (v == 0 or not (x["failures"]+y["failures"]))
        result = dict(pair_gains=gains, valid=usable, passed=None)
        if usable:
            gain = 1-y["pooled_ms"]/x["pooled_ms"]
            wins = sum(g > 0 for g in gains)
            losses = sum(g < -.10 for g in gains)
            result.update(gain=gain, wins=wins, losses_over_10pct=losses,
                          passed=gain >= .05 and wins >= 6 and losses <= 1)
        report[f"{v}-168"] = result
    return report


def execute(info, trial):
    cfg = info["config"]
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(cfg["model_seed"])
    run = trial.run
    dll, catalog, routes = trial.load()
    actor, critic = GlobalActor(catalog, routes), PrefixCost(catalog, routes)
    ctx = cfg, catalog, info["deadline"]
    for version in [None, *cfg["versions"]]:
        with ExitStack() as stack:
            lanes = [Lane(i, dll, cfg, version is not None) for i in range(8)]
            for lane in lanes:
                stack.callback(lane.close)
            pool = stack.enter_context(ThreadPoolExecutor(max_workers=8))
            if version is None:
                train(ctx, lanes, actor, critic, pool, run)
            else:
                evaluate(ctx, lanes, actor, pool, version, run)
    report = assess({v: read(run/f"eval-{v}"/"frozen.json") for v in cfg["versions"]})
    atomic(run/"assessment.json", report)
    status(run, "complete", elapsed=time()-info["start"], report=report)


def main(argv, round_name="rebuild58"):
    trial = TRIALS[round_name]
    run = trial.run
    parser = argparse.ArgumentParser()
    remote = round_name == "rebuild62"
    modes = ["start", "resume", "status"]
    if remote:
        from .rebuild62_report import bundle, progress
        modes.extend(["check", "export"])
    parser.add_argument("mode", choices=modes)
    mode = parser.parse_args(argv).mode
    if mode == "check":
        preflight(trial)
        return
    if mode == "status":
        if remote:
            print(json.dumps(progress(run, is_active(run/"run.lock")), indent=2))
            return
        data = read(run/"status.json") if (run/"status.json").exists() else {}
        data["active"] = is_active(run/"run.lock")
        print(json.dumps(data, indent=2))
        return
    run.mkdir(parents=True, exist_ok=True)
    with exclusive(run/"run.lock"):
        if mode == "export":
            print(bundle(run))
            return
        info = plan(mode == "resume", trial)
        if (run/"assessment.json").exists() or time() >= info["deadline"]:
            raise RuntimeError("complete or expired")
        try:
            execute(info, trial)
        except TimeoutError as exc:
            status(run, "incomplete", reason=str(exc), elapsed=time()-info["start"])
        except BaseException as exc:
            status(run, "error", reason=repr(exc))
            raise
        if remote:
            print(bundle(run))
