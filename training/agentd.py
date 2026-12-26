"""REBUILD173 fresh training or continuation at a settled task boundary."""
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch

from agents.deployment.learner import Learner, Period, Settings
from agents.deployment.legality import Legality
from agents.deployment.physics import R
from agents.deployment.policy import AgentD
from simulation.agentd_env import AgentDEnv, build_engine


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "runs" / "results" / "REBUILD173"


def revision():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def fingerprint():
    paths = sorted([*ROOT.glob("agents/deployment/*.py"), *ROOT.glob("simulation/native/*.*pp"),
                    ROOT / "simulation/agentd_env.py", ROOT / "training/deployment.py",
                    ROOT / "training/agentd.py", ROOT / "training/agentd_resume.py",
                    ROOT / "training/environment.py"])
    return {p.relative_to(ROOT).as_posix(): sha256(p.read_bytes()).hexdigest() for p in paths}


def save(path, data):
    part = path.with_suffix(".part")
    torch.save(data, part)
    part.replace(path)


def validate_transition(obs, action, result):
    f = result["feedback"]
    if f.shape != (R,) or not np.isfinite(f).all() or f.min() < -1.e-6:
        raise ValueError("invalid physical feedback")
    if np.any(f[:704].reshape(22, 32)[action.layout == 0] != 0):
        raise ValueError("new dispatch to an uninstalled stage")
    if (result["arrived"] - result["completed"] != result["pending"]
            or result["pending"] < 0 or result["cost"] < 0
            or not math.isfinite(result["cost"])):
        raise ValueError("request or cost conservation failed")
    if obs["t"] == 0 and (obs["previous"].any() or obs["valid"].any()):
        raise ValueError("expected an empty, unseeded task")


def rollout(model, dll, seed, periods, run, task, report):
    seq = np.random.SeedSequence([seed, 173])
    physical, action, supervision = seq.spawn(3)
    physical_seed = int(physical.generate_state(1)[0])
    rng = np.random.default_rng(action)
    report("task_start", task=task, task_seed=seed, physical_seed=physical_seed)
    rows = []
    last, prior = None, np.zeros(R)
    with AgentDEnv(dll, physical_seed, periods=periods) as env:
        for t in range(periods):
            start = time.perf_counter()
            obs = env.observe()
            obs["prior_feedback"] = prior
            if obs["t"] != t or (last is not None and not np.array_equal(obs["previous"], last)):
                raise RuntimeError("previous matrix or physical decision time mismatch")
            if t == 0:
                needs, caps = obs["stages"][:, -2:], obs["nodes"][:, 1:]
                legal = Legality(needs, caps)
                routes = obs["routes"]
                np.save(run / f"task{task:03d}_routes.npy", routes)
            else:
                if (not np.array_equal(routes, obs["routes"])
                        or not np.array_equal(needs, obs["stages"][:, -2:])
                        or not np.array_equal(caps, obs["nodes"][:, 1:])):
                    raise RuntimeError("unexpected mid-task change to fixed physical catalog")
                obs["routes"] = routes
            act = model.sample(obs, legal, rng)
            sampled = time.perf_counter()
            # The simulator sees exactly these bits. No projection or re-sampling.
            out = env.step(act.layout)
            validate_transition(obs, act, out)
            last, prior = act.layout, out["feedback"].copy()
            rows.append(Period(obs, act, prior, float(out["cost"])))
            path = run / f"task{task:03d}_period{t+1:03d}.npz"
            np.savez_compressed(path, **{k: v for k, v in obs.items() if k != "routes"},
                                **vars(act), feedback=prior, cost=out["cost"])
            _, bits, ids = act.unpack()
            logits = torch.from_numpy(act.logits)[ids]
            p = logits.sigmoid()
            logp = (bits[ids]*logits-torch.nn.functional.softplus(logits)).sum()
            entropy = (torch.nn.functional.softplus(logits)-p*logits).sum()
            report("period", task=task, period=t+1, free=len(ids), logp=float(logp),
                   conditional_entropy=float(entropy), copies=last.sum(1).tolist(),
                   action_sha256=sha256(last.tobytes()).hexdigest(),
                   policy_s=sampled-start, sim_s=time.perf_counter()-sampled,
                   **{key: out[key] for key in ("arrived", "completed", "pending", "boundary_pending", "cost",
                                                "delay", "age", "done", "time", "tail")})
    total = math.fsum(r.cost for r in rows)
    if (not out["done"] or out["pending"] or not out["arrived"] or
            not math.isclose(total, out["delay"], rel_tol=1e-8, abs_tol=1e-5)):
        raise RuntimeError("unsettled or inconsistent task: no update")
    report("settled", task=task, physical_seed=physical_seed, area=total,
           arrivals=out["arrived"], mean_delay_s=total/out["arrived"], tail=out["tail"])
    return rows, np.random.default_rng(supervision)


def run_training(args):
    if Path.cwd().resolve() != ROOT:
        raise ValueError("start from the project root")
    if not args.run.isascii() or not args.run.replace("-", "").replace("_", "").isalnum():
        raise ValueError("invalid run ID")
    smoke = args.command == "check"
    periods = 2 if smoke else 168
    seed, tasks = (17391, 1) if smoke else (args.seed, args.tasks)
    if seed < 0 or tasks < 1 or args.threads < 1:
        raise ValueError("invalid run settings")
    run = RESULTS / f"{args.command}_{args.run}_seed{seed}"
    after = getattr(args, "resume_after", None)
    verify = getattr(args, "verify_only", False)
    if after is None:
        if verify:
            raise ValueError("--verify-only requires --resume-after")
        run.mkdir(parents=True, exist_ok=False)
    elif not run.is_dir():
        raise ValueError("training run missing")
    log = run / "events.jsonl"
    started = time.perf_counter()
    offset = 0.
    writing = after is None

    def report(event, **fields):
        record = dict(event=event, utc=datetime.now(timezone.utc).isoformat(),
                      elapsed_s=round(offset+time.perf_counter()-started, 3), **fields)
        line = json.dumps(record, ensure_ascii=False, allow_nan=False,
                          default=lambda v: v.item(), separators=(",", ":"))
        with log.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")
        print(line, flush=True)

    try:
        torch.set_num_threads(args.threads)
        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True)
        cfg = Settings(periods=periods)
        model = AgentD()
        learner = Learner(model, cfg)
        meta = dict(revision=revision(), sources=fingerprint(), settings=asdict(cfg),
                    mode=args.command, run=args.run, seed=seed, tasks=tasks,
                    initialization="random", pid=os.getpid(), threads=args.threads,
                    torch=torch.__version__, numpy=np.__version__,
                    parameters=sum(p.numel() for p in model.parameters()))
        if after is None:
            report("initializing", **{k: v for k, v in meta.items() if k != "sources"})
        dll = build_engine(RESULTS)
        meta.update(dll=Path(dll).name, dll_sha256=sha256(Path(dll).read_bytes()).hexdigest())
        if after is None:
            (run / "manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            save(run / "init.pt", dict(meta=meta, task=0, **learner.state()))
        else:
            from training.agentd_resume import resume, verify_replay
            events = resume(run, after, learner, meta)
            if verify:
                result = verify_replay(run, after, learner, meta, events)
                print(json.dumps(result), flush=True)
                return result
            offset = events[-1]["elapsed_s"]
            with (run / f"resume_after{after:03d}.json").open("x", encoding="utf-8") as f:
                json.dump(meta, f, indent=2)
            writing = True
            report("resumed", **{k: v for k, v in meta.items() if k != "sources"})
        for task in range((after or 0)+1, tasks+1):
            rows, rng = rollout(model, dll, seed+task-1, periods, run, task, report)
            report("update_start", task=task)
            accepted = learner.update(rows, rng, report)
            save(run / f"task{task:03d}.pt", dict(meta=meta, task=task, **learner.state()))
            report("updated", task=task, accepted=accepted)
            del rows
        report("finished", tasks=tasks, mode=args.command)
    except BaseException as exc:
        if writing:
            report("aborted", error=repr(exc))
        raise
