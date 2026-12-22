"""Agent-D training and evaluation. No subcommand retains REBUILD04 acceptance."""
import argparse
import ctypes as ct
import hashlib
import json
import platform
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from agents.deployment.feasibility import Feasibility
from agents.deployment.model import AgentD
from agents.deployment.inference import sample
from training.a2c import update
from training.environment import Environment, load_library, read_catalog

ROOT = Path("runs/results/REBUILD04")
DLL = ROOT / "engine.dll"
CONFIG = Path("configs/deployment.json")


def peak_memory_mib():
    if sys.platform == "win32":
        class Counters(ct.Structure):
            _fields_ = [("size", ct.c_uint32), ("faults", ct.c_uint32),
                        ("peak", ct.c_size_t), ("other", ct.c_size_t * 7)]
        info = Counters()
        if not ct.windll.psapi.GetProcessMemoryInfo(ct.c_void_p(-1), ct.byref(info), ct.sizeof(info)):
            raise ct.WinError()
        return info.peak / 2**20
    import resource
    unit = 2**20 if sys.platform == "darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / unit


def save_checkpoint(folder, epoch, model, optimizer, rngs, envs, records, manifest, metrics=None):
    """Commit metadata last. An interrupted write leaves the earlier boundary intact."""
    paths = []
    for seed, env in zip(manifest["config"]["demand_seeds"], envs):
        path = folder / f"seed{seed}-step{epoch:02}.state"
        if metrics is None:
            env.save(path)
        paths.append(path.name)
    checkpoint = dict(manifest=manifest, model=model.state_dict(), optimizer=optimizer.state_dict(),
                      rngs=[rng.bit_generator.state for rng in rngs], torch_rng=torch.get_rng_state(),
                      steps=records, paths=paths, boundary=[env.observe() for env in envs],
                      reports=[asdict(env.report()) for env in envs], update=metrics)
    tmp = folder / "pending.pt"
    torch.save(checkpoint, tmp)
    tmp.replace(folder / "checkpoint.pt")


def restore(folder, model, optimizer, rngs, envs, manifest):
    # Only local checkpoints produced by this run (contain NumPy observations).
    saved = torch.load(folder / "checkpoint.pt", map_location="cpu", weights_only=False)
    if manifest != saved["manifest"]:
        raise ValueError("mismatched config, source, software versions or DLL")
    model.load_state_dict(saved["model"])
    optimizer.load_state_dict(saved["optimizer"])
    torch.set_rng_state(saved["torch_rng"])
    for i, (rng, env) in enumerate(zip(rngs, envs)):
        rng.bit_generator.state = saved["rngs"][i]
        env.restore(folder / saved["paths"][i])
        raw, valid = env.observe()
        old, n = saved["boundary"][i]
        np.testing.assert_allclose(raw, old, rtol=1e-10, atol=1e-10, equal_nan=True)
        if n != valid or asdict(env.report()) != saved["reports"][i]:
            raise RuntimeError("boundary restoration mismatch")
    return saved


def choose(env, model, rng, check):
    return sample(env.observe(), model, rng, check)


def advance(env, record, scale):
    prev = env.report()
    start = perf_counter()
    done = env.step(record["decision"]["layout"])
    seconds = perf_counter() - start
    now = env.report()
    if done or now.done or now.time != prev.time + 7200:
        raise RuntimeError("expected a live boundary during first batch")
    if now.arrived != now.pending + now.completed or now.area < prev.area:
        raise RuntimeError("cohort accounting failure")
    old = env.observe()[0][6144:6848].reshape(22, 32)
    np.testing.assert_array_equal(old, record["decision"]["layout"])
    record.update(simulation_s=seconds, cost=(now.area - prev.area) / scale, report=asdict(now))


def verify_area(steps, report, scale):
    np.testing.assert_allclose(sum(s["cost"] for s in steps) * scale,
                               report.area, rtol=1e-12)


def summarize(record):
    return {k: v for k, v in record.items() if k not in ("decision", "observation")} | {
        "valid_bins": record["observation"][1],
        "replicas": int(record["decision"]["layout"].sum()),
        "free": int(record["decision"]["free"].sum())}


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run(folder, resume=False, verify=False):
    start = perf_counter()
    torch.set_num_threads(1)
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    seeds = cfg["demand_seeds"]
    if (len(set(seeds)) != 2 or len(seeds) != 2 or len(cfg["policy_seeds"]) != 2
            or cfg["steps_per_env"] != 12 or cfg["window_periods"] != 84):
        raise ValueError("REBUILD04 is limited to two distinct seeds and one 12-step segment")
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    manifest = dict(source_commit=sha, config=cfg, torch=str(torch.__version__),
                    numpy=np.__version__, python=platform.python_version(),
                    dll_sha256=hashlib.sha256(DLL.read_bytes()).hexdigest())
    if not (resume or verify):
        folder.mkdir(parents=True, exist_ok=False)
        write_json(folder / "manifest.json", manifest)
    else:
        # Documentation-only commits may follow the source commit.
        original = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        subprocess.run(["git", "diff", "--exit-code", "--quiet", original["source_commit"],
                        "--", "training", "agents/deployment", "configs", "simulation/native"], check=True)
        manifest["source_commit"] = original["source_commit"]

    dll = load_library(DLL)
    catalog = read_catalog(dll)
    torch.manual_seed(cfg["model_seed"])
    model = AgentD(catalog)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    rngs = [np.random.default_rng(seed) for seed in cfg["policy_seeds"]]
    check = Feasibility(catalog.nodes[:, 1:], catalog.stages[:, 6:])
    with ExitStack() as stack:
        envs = [stack.enter_context(Environment(dll, seed, cfg["window_periods"])) for seed in seeds]
        if resume or verify:
            saved = restore(folder, model, optimizer, rngs, envs, manifest)
            records = saved["steps"]
            print("Restored", len(records[0]), "periods per environment. Updated:", saved["update"] is not None)
            if verify or saved["update"] is not None:
                return
        else:
            records = [[], []]
            torch.save(model.state_dict(), folder / "initial.pt")
            save_checkpoint(folder, 0, model, optimizer, rngs, envs, records, manifest)
        with ThreadPoolExecutor(max_workers=2) as pool:
            for index in range(len(records[0]), cfg["steps_per_env"]):
                batch = [choose(env, model, rng, check) for env, rng in zip(envs, rngs)]
                print(f"Period {index+1}: replicas", [int(r["decision"]["layout"].sum()) for r in batch], flush=True)
                futures = [pool.submit(advance, env, step, cfg["cost_scale"])
                           for env, step in zip(envs, batch)]
                for i, future in enumerate(futures):
                    future.result()
                    records[i].append(batch[i])
                    print(seeds[i], summarize(batch[i]), flush=True)
                save_checkpoint(folder, index+1, model, optimizer, rngs, envs, records, manifest)

        for env, steps in zip(envs, records):
            verify_area(steps, env.report(), cfg["cost_scale"])
        segments = [(steps, env.observe()) for env, steps in zip(envs, records)]
        update_start = perf_counter()
        metrics = update(model, optimizer, segments, cfg)
        metrics["update_s"] = perf_counter() - update_start
        metrics["peak_working_set_mib"] = peak_memory_mib()
        metrics["invocation_s"] = perf_counter() - start
        summary = dict(manifest=manifest, update=metrics, mean_delay_ms=None,
                       trajectories={str(seed): list(map(summarize, steps))
                                     for seed, steps in zip(seeds, records)})
        write_json(folder / "results.json", summary)
        save_checkpoint(folder, cfg["steps_per_env"], model, optimizer, rngs, envs,
                        records, manifest, metrics)
        print("Stopped after one update", metrics, flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["rebuild146"]:
        from training.integrated_run import main
        sys.exit(main(sys.argv[2:]))
    if sys.argv[1:2] == ["rebuild145"]:
        from training.placement_headroom import main
        main(sys.argv[2:])
        sys.exit(0)
    if sys.argv[1:2] == ["rebuild144"]:
        from training.placement_direct import main
        main(sys.argv[2:])
        sys.exit(0)
    if sys.argv[1:2] == ["rebuild143"]:
        from training.placement_acceptance import main
        main(sys.argv[2:])
        sys.exit(0)
    if sys.argv[1:2] == ["rebuild142"]:
        from training.placement_proposal import main
        main(sys.argv[2:])
        sys.exit(0)
    if sys.argv[1:2] == ["rebuild141"]:
        from training.placement_quantity import main
        main(sys.argv[2:])
        sys.exit(0)
    if sys.argv[1:2] == ["rebuild140"]:
        from training.placement_joint import main
        main(sys.argv[2:])
        sys.exit(0)
    if sys.argv[1:2] == ["rebuild139"]:
        from training.placement_flow import main
        main(sys.argv[2:])
        sys.exit(0)
    if sys.argv[1:2] == ["rebuild138"]:
        from training.placement_visibility import main
        main(sys.argv[2:])
        sys.exit(0)
    if sys.argv[1:] in (["rebuild137"],["rebuild137","fit-measured"]):
        from training.placement_terminal import main
        main(resume=len(sys.argv)==3)
        sys.exit(0)
    if sys.argv[1:] == ["rebuild136"]:
        from training.placement_credit import main
        main()
        sys.exit(0)
    if sys.argv[1:] == ["rebuild135"]:
        from training.placement_pairs import main
        main()
        sys.exit(0)
    if sys.argv[1:] == ["rebuild134"]:
        from training.placement_location import main
        main()
        sys.exit(0)
    if sys.argv[1:] == ["rebuild133"]:
        from training.placement_dimension import main
        main()
        sys.exit(0)
    if sys.argv[1:] == ["rebuild132","finish"]:
        from training.placement_convergence import finish
        finish()
        sys.exit(0)
    if sys.argv[1:] == ["rebuild132"]:
        from training.placement_convergence import main
        main()
        sys.exit(0)
    if sys.argv[1:] == ["rebuild131"]:
        from training.placement_reliability import main
        main()
        sys.exit(0)
    if sys.argv[1:] in (["rebuild130","diagnose"],["rebuild130","resume"]):
        from training.capacity_recovery import main
        main(sys.argv[2])
        sys.exit(0)
    if sys.argv[1:] == ["rebuild130"]:
        from training.capacity_study import main
        main()
        sys.exit(0)
    if sys.argv[1:] == ["rebuild129"]:
        from training.load_study import main
        main()
        sys.exit(0)
    if sys.argv[1:2] == ["agent-d128"]:
        from training.placement_cli import main
        main(sys.argv[2:])
        sys.exit(0)
    if sys.argv[1:] == ["rebuild128"]:
        from training.placement_study import main
        main()
        sys.exit(0)
    if sys.argv[1:] == ["rebuild127"]:
        from training.state_contrast import main
        main()
        sys.exit(0)
    if sys.argv[1:] == ["rebuild126"]:
        from training.learning_audit import main
        main()
        sys.exit(0)
    if sys.argv[1:] == ["rebuild125-audit"]:
        from runpy import run_path
        run_path("tests/audit_rebuild125.py", run_name="__main__")
        sys.exit(0)
    if sys.argv[1:] == ["rebuild125"]:
        from runpy import run_path
        run_path("tests/verify_rebuild125.py", run_name="__main__")
        sys.exit(0)
    if sys.argv[1:2] == ["agent-d125"]:
        from training.adaptive_cli import main
        main(sys.argv[2:])
        sys.exit(0)
    if sys.argv[1:2] == ["agent-d"]:
        from training.agent_d_cli import main
        main(sys.argv[2:])
        sys.exit(0)
    if sys.argv[1:] == ["rebuild124"]:
        from runpy import run_path
        run_path("tests/verify_rebuild124.py", run_name="__main__")
        sys.exit(0)
    if sys.argv[1:2] == ["rebuild123"]:
        from runpy import run_path
        run_path("tests/verify_rebuild123.py", run_name="__main__")
        sys.exit(0)
    if sys.argv[1:2] == ["rebuild122"]:
        from runpy import run_path
        if sys.argv[2:] == ["report"] and __debug__:
            run_path("tests/joint_rebuild122.py", run_name="__main__")
            run_path("tests/report_rebuild122.py", run_name="__main__")
            sys.exit(0)
        run_path("tests/verify_rebuild122.py", run_name="__main__")
        sys.exit(0)
    if sys.argv[1:2] == ["rebuild121"]:
        from runpy import run_path
        run_path("tests/verify_rebuild121.py", run_name="__main__")
        sys.exit(0)
    if sys.argv[1:2] == ["rebuild120"]:
        from runpy import run_path
        run_path("tests/verify_rebuild120.py", run_name="__main__")
        sys.exit(0)
    if sys.argv[1:2] == ["rebuild119"]:
        from runpy import run_path
        run_path("tests/verify_rebuild119.py", run_name="__main__")
        sys.exit(0)
    if sys.argv[1:2] == ["rebuild118"]:
        from runpy import run_path
        run_path("tests/verify_rebuild118.py", run_name="__main__")
        sys.exit(0)
    if sys.argv[1:2] == ["rebuild117"]:
        from runpy import run_path
        run_path("tests/verify_rebuild117.py", run_name="__main__")
        sys.exit(0)
    if sys.argv[1:2] == ["rebuild116"]:
        from runpy import run_path
        run_path("tests/verify_rebuild116.py", run_name="__main__")
        sys.exit(0)
    if sys.argv[1:2] == ["rebuild115"]:
        from runpy import run_path
        run_path("tests/verify_rebuild115.py", run_name="__main__")
        sys.exit(0)
    if sys.argv[1:2] == ["rebuild113"]:
        from runpy import run_path
        run_path("tests/verify_rebuild113.py", run_name="__main__")
        sys.exit(0)
    if sys.argv[1:2] == ["rebuild111"]:
        from runpy import run_path
        run_path("tests/verify_rebuild111.py", run_name="__main__")
        sys.exit(0)
    if sys.argv[1:2] == ["rebuild110"]:
        from runpy import run_path
        run_path("tests/verify_rebuild110.py", run_name="__main__")
        sys.exit(0)
    if sys.argv[1:2] == ["rebuild103"]:
        from runpy import run_path
        run_path("tests/verify_rebuild103.py", run_name="__main__")
        sys.exit(0)
    if sys.argv[1:2] == ["rebuild97"]:
        from runpy import run_path
        run_path("tests/verify_rebuild97.py", run_name="__main__")
        sys.exit(0)
    if sys.argv[1:2] == ["rebuild96"]:
        from runpy import run_path
        run_path("tests/verify_rebuild96.py", run_name="__main__")
        sys.exit(0)
    if sys.argv[1:2] == ["rebuild95"]:
        from runpy import run_path
        run_path("tests/verify_rebuild95.py", run_name="__main__")
        sys.exit(0)
    if sys.argv[1:2] == ["rebuild94"]:
        from runpy import run_path
        run_path("tests/verify_rebuild94.py", run_name="__main__")
        sys.exit(0)
    if sys.argv[1:2] == ["rebuild93"]:
        from runpy import run_path
        run_path("tests/verify_rebuild93.py", run_name="__main__")
        sys.exit(0)
    if sys.argv[1:2] == ["rebuild90"]:
        from runpy import run_path
        run_path("tests/verify_rebuild90.py", run_name="__main__")
        sys.exit(0)
    if sys.argv[1:2] in (["rebuild58"], ["rebuild62"], ["rebuild68"]):
        from training.rebuild58 import main
        sys.exit(main(sys.argv[2:], round_name=sys.argv[1]))
    if sys.argv[1:2] == ["rebuild48"]:
        from training.rebuild48 import main
        sys.exit(main(sys.argv[2:]))
    if sys.argv[1:2] == ["rebuild47"]:
        from training.rebuild47 import main
        sys.exit(main(sys.argv[2:]))
    if sys.argv[1:2] in (["remote"], ["remote49"]):
        from training.remote import main
        sys.exit(main(sys.argv[2:], matching=sys.argv[1] == "remote49"))
    if len(sys.argv) > 1 and sys.argv[1] in ("train", "evaluate", "deploy", "-h", "--help"):
        from training.rollout import main
        main()
        sys.exit(0)
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true", help="finish interrupted first batch only")
    mode.add_argument("--verify", action="store_true", help="restore and check without advancing")
    options = parser.parse_args()
    run(ROOT / "seed41-42-r1", options.resume, options.verify)
