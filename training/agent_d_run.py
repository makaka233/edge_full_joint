"""Deployment rollout, paired acceptance and batch-boundary checkpointing."""
import json
import math
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from agents.deployment.agent_d import AgentD
from training.deployment_feedback import outcome, PERIODS
from training.environment import Environment, load_library, read_catalog, read_routes

ROOT = Path("runs/results/REBUILD124")
ENGINE = ROOT.parent/"REBUILD121/exact.dll"
ENGINE_SHA = "21a3d0924df34234f5c147efacd2aed5795c61ac2ffa0a792c8b1e977591af2f"
CONFIG = Path("configs/agent_d.json")


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def version():
    git = shutil.which("git") or r"C:\tool\Git\Git\cmd\git.exe"
    return subprocess.check_output([git, "rev-parse", "HEAD"], text=True).strip()


def save_json(path, obj):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def validate(cfg):
    if (set(cfg) != set(json.loads(CONFIG.read_text())) or
            any(type(x) is not int or x < 1 for k, x in cfg.items()
                if k not in ("step_length", "value_lr")) or cfg["horizon"] > PERIODS
            or cfg["batch"] < 2 or not 0 < cfg["step_length"] < 1
            or not 0 < cfg["value_lr"] < 1):
        raise ValueError("invalid Agent-D configuration")


def setup(engine=ENGINE):
    if not __debug__:
        raise RuntimeError("run without Python optimization flags")
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    torch.use_deterministic_algorithms(True)
    if sha(engine) != ENGINE_SHA:
        raise ValueError("expected the verified REBUILD121 exact library")
    return load_library(engine)


def layout_digest(net):
    h = sha256()
    for name, a in net.state_dict().items():
        h.update(name.encode())
        h.update(a.detach().numpy().tobytes())
    return h.hexdigest()


def advance(env, act, period, previous):
    if period < PERIODS:
        env.validate_layout(act.action)
    done = env.step(act.action)
    u, f, a = env.report(), env.risk(), env.audit()
    if (done != u.done or a["marks"] != sum(a["counts"]) or a["marks"] != u.arrived
            or not math.isclose(sum(a["delay"]), u.delay, rel_tol=1e-8, abs_tol=1e-5)):
        raise ArithmeticError("request conservation failure")
    if f["reason"] & 1:
        np.testing.assert_allclose(f["area"], 4436208000, rtol=1e-8)
    if f["reason"] & 2:
        np.testing.assert_allclose(f["high"], 3600, atol=1e-5)
    s = dict(report=asdict(u), risk=f, fingerprint=a["fingerprint"])
    if period < PERIODS:
        s.update(packed=np.packbits(act.action).tobytes().hex(), lp=act.logp)
        if not done and not f["reason"]:
            obs, valid = env.observe()
            assert valid == min(24, (period+1)*8)
            np.testing.assert_array_equal(obs[6144:6848].reshape(22, 32), act.action)
            assert round(900*sum(obs[:2048])) == u.arrived-previous[0]
            np.testing.assert_allclose(900*sum(obs[7016:9064]), f["area"]-previous[1],
                                       rtol=1e-7, atol=.001)
    return s


class Simulation:
    def __init__(self, dll, limit=None):
        self.dll = dll
        self.calls = 0
        self.limit = limit

    def draw(self, agent, seeds, actor=None, stream=124):
        """Independent environments. Preserve every active prefix until its own stop."""
        cfg, horizon = agent.cfg, agent.cfg["horizon"]
        if not seeds or len(set(seeds)) != len(seeds):
            raise ValueError("need distinct scenario seeds")
        rows, paths, results = [], [], []
        for start in range(0, len(seeds), cfg["workers"]):
            group = seeds[start:start+cfg["workers"]]
            with ExitStack() as stack:
                envs = {k: stack.enter_context(Environment(self.dll, k, PERIODS, occupancy=True))
                        for k in group}
                pool = stack.enter_context(ThreadPoolExecutor(max_workers=len(group)))
                logs, traces = ({k: [] for k in group} for _ in range(2))
                active = list(group)
                while active:
                    jobs = {}
                    for seed in active:
                        env, steps = envs[seed], logs[seed]
                        j = len(steps)
                        if j < PERIODS:
                            rng = np.random.default_rng([stream, cfg["seed"], seed, j])
                            state = (*env.observe(), env.resources())
                            act = agent.act(*state, j, rng, actor)
                            traces[seed].append(act)
                            stamp = sha256(state[2].tobytes()+state[0][:state[1]*256].tobytes()).hexdigest()
                        else:
                            act = traces[seed][-1]
                            stamp = "tail"
                        last = ((steps[-1]["report"]["arrived"], steps[-1]["risk"]["area"])
                                if steps else (0, 0.))
                        if self.limit is not None and self.calls >= self.limit:
                            raise RuntimeError("rollout limit")
                        self.calls += 1
                        jobs[seed] = pool.submit(advance, env, act, j, last), stamp
                    active = []
                    for seed, (job, stamp) in jobs.items():
                        item = job.result()
                        logs[seed].append(dict(item, exogenous=stamp))
                        if not (item["report"]["done"] or item["risk"]["reason"]
                                or len(logs[seed]) == horizon < PERIODS):
                            active.append(seed)
                for seed in group:
                    z = outcome(logs[seed], horizon)
                    if z.failure is None:
                        raise RuntimeError("episode interrupted")
                    results.append(z)
                    rows.append(dict(seed=seed, steps=logs[seed], status=z.status, f=z.failure,
                                     pending=z.pending, n=z.arrivals, area=z.area, delay=z.delay))
                    paths.append(traces[seed])
        return rows, paths, results


def compare(ref, test):
    if not ref or [x["seed"] for x in ref] != [y["seed"] for y in test]:
        raise ValueError("unpaired observations")
    for x, y in zip(ref, test):
        for a, b in zip(x["steps"], y["steps"]):
            if a["exogenous"] != b["exogenous"]:
                raise ArithmeticError("exogenous history mismatch")
            if a["report"]["time"] == b["report"]["time"] and (
                    a["fingerprint"] != b["fingerprint"] or
                    a["report"]["arrived"] != b["report"]["arrived"]):
                raise ArithmeticError("request mismatch")
    def high(rows):
        return sum(not r["f"] and r["pending"] >= 73350 for r in rows)
    new = [y["seed"] for x, y in zip(ref, test) if not x["f"] and y["f"]]
    fixed = [y["seed"] for x, y in zip(ref, test) if x["f"] and not y["f"]]
    same = [(x, y) for x, y in zip(ref, test) if not x["f"] and not y["f"]]
    old = current = None
    improved = 0
    if same:
        def pooled(rows):
            total = sum(r["n"] for r in rows)
            return sum(r["area"] for r in rows)/total if total else None
        old, current = map(pooled, zip(*same))
        improved = sum(y["area"] < x["area"] for x, y in same)
    reason = ("new_failure" if new else "more_pending" if high(test) > high(ref) else
              "risk_reduced" if fixed else "faster" if old is not None and current < old
              else "no_improvement")
    return dict(accept=reason in ("risk_reduced", "faster"), reason=reason, new=new, fixed=fixed,
                risk=[sum(x["f"] for x in rows) for rows in (ref, test)],
                high=[high(ref), high(test)], same=len(same), improved=improved, time=[old, current],
                under_one=[sum(not x["f"] and x["area"] < x["n"] for x in rows)
                           for rows in (ref, test)])


def identity():
    files = ["agents/deployment/agent_d.py", "agents/deployment/hierarchy.py",
             "training/agent_d_run.py", "training/graph_attention.py", "training/environment.py",
             "training/deployment_feedback.py"]
    return dict(sources={k: sha(Path(k)) for k in files}, torch=str(torch.__version__),
                numpy=np.__version__, engine=ENGINE_SHA)


class Trainer:
    def __init__(self, sim, folder, cfg):
        validate(cfg)
        self.sim, self.folder, self.cfg = sim, folder, cfg
        self.agent = AgentD(read_catalog(sim.dll), read_routes(sim.dll), cfg)
        self.number = 0
        self.dev = list(range(cfg["dev_first"], cfg["dev_first"]+cfg["dev_size"]))
        self.origin = version()

    def checkpoint(self):
        return dict(config=self.cfg, identity=identity(), source=self.origin, number=self.number,
                    reference=json.dumps(self.reference, allow_nan=False),
                    model=self.agent.save(), fingerprint=layout_digest(self.agent.actor))

    def save(self):
        path = self.folder/f"batch-{self.number:05d}.pt"
        tmp = path.with_suffix(".tmp")
        torch.save(self.checkpoint(), tmp)
        tmp.replace(path)
        save_json(self.folder/"latest.json", dict(file=path.name, digest=sha(path)))
        return path

    @classmethod
    def load(cls, sim, path):
        obj = torch.load(path, map_location="cpu", weights_only=True)
        if obj["identity"] != identity():
            raise ValueError("source, library or software mismatch")
        trainer = cls(sim, path.parent, obj["config"])
        trainer.agent.restore(obj["model"])
        trainer.number = obj["number"]
        trainer.origin = obj["source"]
        trainer.reference = json.loads(obj["reference"])
        if layout_digest(trainer.agent.actor) != obj["fingerprint"]:
            raise ValueError("actor restoration failure")
        return trainer

    def begin(self):
        self.folder.mkdir(parents=True, exist_ok=False)
        save_json(self.folder/"run.json", dict(source=self.origin, identity=identity(), config=self.cfg))
        self.reference = self.sim.draw(self.agent, self.dev)[0]
        save_json(self.folder/"development.json", self.reference)
        return self.save()

    def step(self):
        n = self.cfg["batch"]
        start = self.cfg["train_first"]+self.number*n
        seeds = list(range(start, start+n))
        if set(seeds).intersection(self.dev):
            raise ValueError("training overlaps development")
        rows, paths, results = self.sim.draw(self.agent, seeds)
        candidate, stats = self.agent.propose(paths, results)
        trial, verdict = [], dict(accept=False, reason="no_direction")
        if candidate is not None:
            trial = self.sim.draw(self.agent, self.dev, actor=candidate)[0]
            verdict = compare(self.reference, trial)
            if verdict["accept"]:
                self.agent.actor.load_state_dict(candidate.state_dict())
                self.reference = trial
        self.number += 1
        record = dict(batch=self.number, train=rows, stats=stats, candidate=trial, verdict=verdict,
                      selected=layout_digest(self.agent.actor))
        save_json(self.folder/f"batch-{self.number:05d}.json", record)
        self.save()
        print(self.cfg["seed"], self.number, verdict["reason"], "calls", self.sim.calls, flush=True)
        return record
