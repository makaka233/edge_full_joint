"""Windows controller for independent Agent-D training processes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import partial
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import traceback

import numpy as np
import torch

from .environment import load_library, read_catalog, read_routes
from .paired import read, require
from .prefix_run import validate_seeds
from .remote_line import now, record, run_line
from .remote_report import bundle
from .rollout import atomic, digest

ROOT = Path("runs/results/REBUILD41")
CONFIG = Path("configs/rebuild41.json")
FIXTURES = Path("tests/fixtures/rebuild41")
DLL_SHA = "5fa2ab1a040dea584fa0d4fd62f720f70aadc5bab8925ce842242aec8503898b"
R0_SHA = "7747a80889a48c5441e53e7cc7627d03139b015ba0dec7d4fa4d53d4bcb96bae"
MATCH_ROOT = Path("runs/results/REBUILD49")
MATCH_CONFIG = Path("configs/rebuild49.json")
MATCH_FIXTURES = Path("tests/fixtures/rebuild49")
MATCH_SHA = "8440ed94b512232f7d07cec16b61420d69bc917cd3a14bf9cbf15ac768bf20b1"


def protocol(matching=False):
    spec = read(MATCH_CONFIG if matching else CONFIG)
    if matching:
        original = read(Path("configs/rebuild48.json"))
        original.update(model_seed=490000, train_groups=24, train_demand_start=49000000,
                        train_policy_start=49100000, eval_demand_start=49200000,
                        eval_policy_start=49300000)
        require(spec["training"] == original and spec["stream_offset"] == 10000,
                "REBUILD49 must use the approved REBUILD48 algorithm and fresh streams")
    versions = spec["versions"]
    require(versions == list(range(0, 1009, 168)) and spec["repetitions"] == 3
            and spec["training"]["train_groups"] == 24 and spec["training"]["eval_groups"] == 1,
            "unexpected experiment size")
    lines, used = {}, set()
    for i in range(spec["repetitions"]):
        cfg = spec["training"].copy()
        cfg["model_seed"] += i
        for key in ("train_demand_start", "train_policy_start", "eval_demand_start", "eval_policy_start"):
            cfg[key] += i*spec["stream_offset"]
        require(cfg["model_seed"] not in used, "duplicate initialization")
        used.add(cfg["model_seed"])
        validate_seeds(cfg, cfg["train_groups"], used=used)
        lines[f"seed-{cfg['model_seed']}"] = cfg
    require(len(used) == 106803, "unexpected random stream count")
    tails = (spec["training"]["train_groups"] + len(versions) + int(not matching))*8
    return dict(lines=lines, versions=versions, streams=len(used),
                engine_sha256=MATCH_SHA if matching else DLL_SHA,
                **(dict(experiment="REBUILD49") if matching else dict(r0_sha256=R0_SHA)),
                periods_per_line=tails*168, tails_per_line=tails,
                parts=["wireless", "first_wired", "interstage_wired", "cpu"])


def identity(matching=False):
    require(sys.platform == "win32" and platform.machine().lower() in ("amd64", "x86_64")
            and sys.maxsize > 2**32, "requires 64-bit Python on Windows x64")
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    fixtures = MATCH_FIXTURES if matching else FIXTURES
    subprocess.run(["git", "diff", "--quiet", sha, "--", "training", "agents/deployment",
                    "simulation/native", "configs", str(fixtures)], check=True)
    plan = protocol(matching)
    require(digest(fixtures/"engine.dll") == plan["engine_sha256"], "engine hash mismatch")
    if not matching:
        require(digest(fixtures/"R0.bin") == R0_SHA, "R0 hash mismatch")
    return dict(source_commit=sha, config_sha256=digest(MATCH_CONFIG if matching else CONFIG),
                python=platform.python_version(), torch=str(torch.__version__),
                numpy=np.__version__, **plan)


@contextmanager
def exclusive(path):
    """Byte range locks are released by Windows even on process termination."""
    import msvcrt
    with path.open("a+b") as handle:
        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise RuntimeError(f"already active or locked: {path}") from exc
        try:
            yield
        finally:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


def is_active(path):
    if not path.exists():
        return False
    try:
        with exclusive(path):
            return False
    except RuntimeError:
        return True


def states(root, plan):
    states_by_seed = {}
    for name in plan["lines"]:
        folder = root/name
        path = folder/"status.json"
        s = read(path) if path.exists() else dict(stage="pending")
        s["active"] = is_active(folder/"worker.lock")
        for key, phase in (("training", "train"), ("current", s["stage"])):
            progress = folder/f"progress-{phase}.json"
            if progress.exists():
                s[key] = read(progress)
        train = s.get("training", {})
        if train.get("updates"):
            last = read(folder/"train"/f"update-{train['updates']:03}.json")
            s["last_reward"] = last["mean_reward"]
            if plan.get("experiment") == "REBUILD49":
                s["last_update"] = {k: last[k] for k in
                                    ("actor_grad", "critic_rmse", "replicas", "conditional_tv")}
        if train.get("group"):
            s["last_settled_group_ms"] = read(folder/f"train-{train['group']:03}.json")["mean_ms"]
            if plan.get("experiment") == "REBUILD49":
                s["performance_reward_s"] = -s["last_settled_group_ms"]/1000
        s["evaluations"] = len(list(folder.glob("frozen-*.json")))
        states_by_seed[name] = s
    return states_by_seed


def load_inputs(engine, matching=False):
    require(digest(engine) == (MATCH_SHA if matching else DLL_SHA), "input checksum mismatch")
    dll = load_library(engine)
    cat = read_catalog(dll)
    routes = read_routes(dll)
    if matching:
        from agents.deployment.matching import MatchingActor, StateCritic
        require(dll.rebuild47_capacity_version() == 47, "wrong capacity version")
        actor, critic = MatchingActor(cat, routes), StateCritic(cat, routes)
        require(set(actor.parameters()).isdisjoint(critic.parameters()), "shared critic weights")
        return dll, cat, None
    require(digest(FIXTURES/"R0.bin") == R0_SHA, "R0 hash mismatch")
    base = np.fromfile(FIXTURES/"R0.bin", np.uint8).reshape(22, 32)
    require(base.sum() == 72 and base.any(1).all(), "bad R0 fixture")
    return dll, cat, base


def check_plan(plan, matching=False):
    for key, value in identity(matching).items():
        require(plan[key] == value, f"run mismatch: {key}")


def worker(name, probe, matching=False):
    root, fixtures = (MATCH_ROOT, MATCH_FIXTURES) if matching else (ROOT, FIXTURES)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if probe:
        require(name in identity(matching)["lines"], "unknown seed")
        load_inputs(fixtures/"engine.dll", matching)
        detail = "matching Actor and Critic" if matching else "R0"
        print(f"{name} PID={os.getpid()} engine, routes and {detail} verified", flush=True)
        return
    plan = read(root/"run.json")
    require(name in plan["lines"], "unknown seed")
    folder = root/name
    folder.mkdir(exist_ok=True)
    with exclusive(folder/"worker.lock"):
        check_plan(plan, matching)
        if (folder/"status.json").exists() and read(folder/"status.json")["stage"] == "complete":
            return
        try:
            engine = folder/"engine.dll"
            if not engine.exists():
                tmp = engine.with_suffix(".tmp")
                shutil.copyfile(fixtures/"engine.dll", tmp)
                tmp.replace(engine)
            dll, cat, base = load_inputs(engine, matching)
            run_line(folder, plan["lines"][name], plan["versions"], dll, cat, base)
        except Exception as error:
            failure = dict(stage="failed", reason=str(error), utc=now(), pid=os.getpid(),
                           traceback=traceback.format_exc()[-8000:])
            atomic(folder/f"failure-{len(list(folder.glob('failure-*.json'))):03}.json", failure)
            record(folder, "status.json", failure)
            raise


def spawn(name, probe, matching=False):
    command = [sys.executable, "-B", "-u", "-m", "training.remote", name,
               "REBUILD49" if matching else "REBUILD41"]
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               PYTHONUTF8="1")
    if probe:
        return subprocess.run(command+["probe"], env=env).returncode
    folder = (MATCH_ROOT if matching else ROOT)/name
    folder.mkdir(exist_ok=True)
    with (folder/"worker.log").open("ab") as log:
        print(now(), name, "launch", flush=True)
        proc = subprocess.run(command+["run"], env=env, stdout=log, stderr=subprocess.STDOUT)
    print(now(), name, "exit", proc.returncode, flush=True)
    if proc.returncode and not is_active(folder/"worker.lock"):
        path = folder/"status.json"
        last = read(path) if path.exists() else {}
        if last.get("stage") not in ("complete", "failed"):
            with (folder/"worker.log").open("rb") as f:
                f.seek(max(0, f.seek(0, 2)-4096))
                tail = f.read().decode("utf-8", errors="replace")
            failure = dict(stage="failed", utc=now(), exit_code=proc.returncode,
                           previous=last.get("stage"), log_tail=tail)
            atomic(folder/f"failure-{len(list(folder.glob('failure-*.json'))):03}.json", failure)
            record(folder, "status.json", failure)
    return proc.returncode


def parallel(names, jobs, probe, matching=False):
    # Threads only wait for the independent Python subprocesses.
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(spawn, name, probe, matching) for name in names]
        codes = [f.result() for f in futures]
    return any(codes)


def export(plan):
    root = MATCH_ROOT if plan.get("experiment") == "REBUILD49" else ROOT
    with exclusive(root/"pack.lock"):
        return bundle(root, plan, states(root, plan))


def main(argv, *, matching=False):
    root = MATCH_ROOT if matching else ROOT
    launch = partial(parallel, matching=True) if matching else parallel
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("check", "start", "resume", "status", "pack"))
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3), default=3,
                        help="simultaneous seed processes, each with 8 environment lanes")
    args = parser.parse_args(argv)
    if args.phase in ("pack", "status"):
        plan = read(root/"run.json")
        require((plan.get("experiment") == "REBUILD49") == matching, "wrong experiment")
        if args.phase == "pack":
            export(plan)
        else:
            print(json.dumps(states(root, plan), indent=2))
        return 0
    spec = identity(matching)
    hardware = dict(system=platform.platform(), logical_cpus=os.cpu_count(),
                    free_gib=round(shutil.disk_usage(".").free/2**30, 2))
    print(spec["source_commit"], spec["python"], spec["torch"], spec["numpy"], hardware,
          f'{args.jobs} processes x 8 lanes, {spec["streams"]} streams', flush=True)
    if (os.cpu_count() or 0) < args.jobs*8 or hardware["free_gib"] < 40:
        print("Capacity warning: check CPU load and disk space before proceeding.", flush=True)
    if args.phase == "check":
        failed = launch(spec["lines"], args.jobs, True)
        print("Preflight FAILED" if failed else "Preflight OK. No training started.")
        return int(failed)
    root.mkdir(parents=True, exist_ok=True)
    with exclusive(root/"controller.lock"):
        path = root/"run.json"
        if args.phase == "start":
            require(not path.exists() and not any(root.glob("seed-*")), "already started, use resume")
            plan = dict(**spec, hardware=hardware, started_utc=now(), initial_jobs=args.jobs)
            atomic(path, plan)
        else:
            plan = read(path)
            check_plan(plan, matching)
        current = states(root, plan)
        require(not any(s["active"] for s in current.values()), "a seed is still running")
        todo = [n for n, s in current.items() if s["stage"] != "complete"]
        failed = launch(todo, args.jobs, False)
        result = export(plan)
        print("Complete" if result["finished"] else "Incomplete, inspect status and logs.")
        return int(failed or not result["finished"])


if __name__ == "__main__":
    # Internal child invocation. Only the deployment entry registers the run.
    line, experiment, mode = sys.argv[1:]
    require(experiment in ("REBUILD41", "REBUILD49"), "unknown experiment")
    require(mode in ("probe", "run"), "unknown worker mode")
    worker(line, mode == "probe", matching=experiment == "REBUILD49")
