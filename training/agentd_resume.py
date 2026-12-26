"""REBUILD173 task-boundary restore and deterministic replay of the last update."""
from hashlib import sha256
import json
import math

import numpy as np
import torch

from agents.deployment.learner import Learner, Period
from agents.deployment.legality import Legality
from agents.deployment.policy import Action, AgentD


def require(ok, message):
    if not ok:
        raise ValueError(message)


def equal_state(a, b, name="state"):
    """Compare tensor bytes, including optimizer moments and step counters."""
    if torch.is_tensor(a):
        require(torch.is_tensor(b) and a.dtype == b.dtype and a.shape == b.shape
                and torch.isfinite(a).all() and a.numpy().tobytes() == b.numpy().tobytes(),
                f"tensor mismatch {name}")
    elif isinstance(a, (dict, list, tuple)):
        keys = a.keys() if isinstance(a, dict) else range(len(a))
        require(isinstance(b, type(a)) and len(a) == len(b), f"structure mismatch {name}")
        for k in keys:
            equal_state(a[k], b[k], f"{name}.{k}")
    else:
        require(a == b, f"mismatch {name}")


def restore(path, learner, task, meta):
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        obj = torch.load(path, weights_only=True, map_location="cpu")
    require(obj["task"] == task, "checkpoint number mismatch")
    old = obj["meta"]
    for key in ("mode", "run", "settings", "seed", "threads", "parameters",
                "torch", "numpy", "dll", "dll_sha256"):
        require(old[key] == meta[key], f"incompatible {key}")
    def core(src):
        return {k: v for k, v in src.items() if k not in
                ("training/deployment.py", "training/agentd.py", "training/agentd_resume.py")}
    require(core(old["sources"]) == core(meta["sources"]), "changed algorithm or simulator")
    learner.model.load_state_dict(obj["model"], strict=True)
    for name in ("actor_opt", "physics_opt", "value_opt"):
        getattr(learner, name).load_state_dict(obj[name])
    for name, state in learner.state().items():
        equal_state(state, obj[name], name)
    return old


def boundary(run, task, target):
    require(1 <= task < target, "expected 1 <= resume-after < cumulative tasks")
    events = [json.loads(line) for line in (run/"events.jsonl").read_text("utf8").splitlines()]
    require(events[-1]["event"] == "finished" and events[-1]["tasks"] == task
            and events[-1]["mode"] == "train", "not at a finished training boundary")
    require([e["task"] for e in events if e["event"] == "updated"] == list(range(1, task+1)),
            "non-contiguous updates")
    require(not any(int(p.name[4:7]) > task for p in run.glob("task[0-9][0-9][0-9]*")),
            "later task artifacts already exist")
    return events


def resume(run, task, learner, meta):
    events = boundary(run, task, meta["tasks"])
    path = run / f"task{task:03d}.pt"
    digest = sha256(path.read_bytes()).hexdigest()
    backup = run / f"pause_task{task:03d}"
    if backup.exists():
        require(digest == json.loads((backup/"pause_review.json").read_text("utf8"))["sha256"][path.name]
                == sha256((backup/path.name).read_bytes()).hexdigest(), "pause hash mismatch")
    old = restore(path, learner, task, meta)
    meta.update(initialization="resume", resume_after=task, parent_sha256=digest,
                parent_revision=old["revision"])
    return events


def verify_replay(run, task, learner, meta, events):
    """Separate learner. No simulator calls, no writes to the trajectory or checkpoints."""
    other = Learner(AgentD(), learner.cfg)
    before = run / (f"task{task-1:03d}.pt" if task > 1 else "init.pt")
    restore(before, other, task-1, meta)
    seed = meta["seed"] + task - 1
    physical, action, supervision = np.random.SeedSequence([seed, 173]).spawn(3)
    start = next(r for r in events if r.get("task") == task and r["event"] == "task_start")
    require(seed == start["task_seed"] and physical.generate_state(1)[0] == start["physical_seed"],
            "wrong random stream")
    rng = np.random.default_rng(action)
    records = [r for r in events if r.get("task") == task and r["event"] == "period"]
    require(len(records) == learner.cfg.periods and records[-1]["done"]
            and records[-1]["pending"] == 0, "unsettled task")
    routes = np.load(run/f"task{task:03d}_routes.npy")
    rows = []
    for i, record in enumerate(records, 1):
        with np.load(run/f"task{task:03d}_period{i:03d}.npz") as data:
            obs = dict(data)
        saved = Action(**{k: obs.pop(k) for k in ("layout", "order", "masks", "logits")})
        feedback, cost = obs.pop("feedback"), float(obs.pop("cost"))
        require(record["period"] == i and obs["t"] == i-1 and cost == record["cost"],
                f"period mismatch {i}")
        obs.update(routes=routes, t=i-1)
        if i == 1:
            legal = Legality(obs["stages"][:, -2:], obs["nodes"][:, 1:])
        fresh = other.model.sample(obs, legal, rng)
        for k, v in vars(fresh).items():
            require(np.array_equal(v, getattr(saved, k)), f"sample mismatch {k} at {i}")
        require(sha256(fresh.layout.tobytes()).hexdigest() == record["action_sha256"],
                f"execution mismatch {i}")
        rows.append(Period(obs, fresh, feedback, cost))
    require(math.isclose(math.fsum(r.cost for r in rows), records[-1]["delay"], rel_tol=1e-8),
            "cost mismatch")
    ok = other.update(rows, np.random.default_rng(supervision), lambda *a, **kw: None)
    require(ok == events[-2]["accepted"], "update acceptance mismatch")
    equal_state(other.state(), learner.state())
    return dict(task=task, task_seed=seed, periods=len(rows), free=sum(r["free"] for r in records),
                exact_sampling=True, accepted=ok, exact_states=list(learner.state()),
                parent_sha256=meta["parent_sha256"], revision=meta["revision"],
                next_task_seed=seed+1, dll_sha256=meta["dll_sha256"])
