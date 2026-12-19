"""Independent lane lifetimes; a slot always contains one real placement."""
from dataclasses import asdict
from concurrent.futures import as_completed
from time import perf_counter, time
import hashlib

import numpy as np
import torch

from agents.deployment.global_graph import draw
from .environment import Environment
from .global_update import SCALE
from .rollout import atomic


def fingerprint(frame):
    return hashlib.sha256(frame.tobytes()).hexdigest()


def run_slot(env, layout, deadline):
    start = perf_counter()
    old = env.report()
    calls = 0
    while True:
        env.step(layout)
        calls += 1
        risk = env.risk()
        now = env.report()
        if (risk["pending"] != now.pending or risk["time"] != now.time or
                now.pending != now.arrived-now.completed or now.time <= old.time or
                not np.isclose(risk["area"], now.area, rtol=1e-7, atol=1e-6)):
            raise RuntimeError("request/time/area conservation failure")
        if risk["reason"] or now.done or now.time < env.periods*7200:
            break
        if time() >= deadline:
            raise TimeoutError("unsettled tail at administrative deadline")
    if not risk["reason"] and not now.done and now.time != old.time + 7200:
        raise RuntimeError("short ordinary period")
    if now.done and (now.pending or now.age):
        raise RuntimeError("incomplete settlement")
    audit = env.audit()
    if now.arrived != audit["marks"] or now.arrived != sum(audit["counts"]):
        raise RuntimeError("lost arrivals")
    if not risk["reason"] and now.time <= env.periods*7200:
        if not now.done:
            raw, _ = env.observe()
            np.testing.assert_allclose(raw[7016:7016+2048].sum()*900, now.area-old.area,
                                       rtol=1e-8, atol=1e-6)
    return dict(cost=(now.area-old.area)/SCALE, report=asdict(now), risk=risk,
                failed=bool(risk["reason"]), missing=bool(risk["reason"] and not now.done),
                fingerprint=audit["fingerprint"], counts=audit["counts"],
                breakdown=env.breakdown(), tail_calls=calls-1, simulation_s=perf_counter()-start)


class Lane:
    def __init__(self, index, dll, cfg, evaluation):
        self.index, self.dll, self.cfg, self.evaluation = index, dll, cfg, evaluation
        self.episode = self.period = 0
        self.env = None
        self.final = None
        self.history = []
        self.previous_estimate = None

    @property
    def seed(self):
        index = self.index + self.episode*self.cfg["lanes"]
        return self.cfg["eval_seed" if self.evaluation else "train_seed"] + index*self.cfg["stream_stride"]

    def open(self):
        self.env = Environment(self.dll, self.seed, self.cfg["window"], occupancy=True)

    def close(self):
        if self.env is not None:
            self.env.__exit__()
            self.env = None

    def begin(self, actor, catalog, version):
        if self.env is None:
            self.open()
        obs, frame = self.env.observe(), self.env.resources()
        # Keyed by physical period, not by how many internal actions were drawn.
        key = [self.cfg["model_seed"], self.seed, self.period+1, 58]
        path = draw(actor, catalog, obs, frame, np.random.default_rng(key))
        return dict(observation=obs, frame=frame, path=path, seed=self.seed,
                    version=version, period=self.period+1, lane=self.index)

    def finish(self, step, result):
        step.update(result)
        self.period += 1
        r = result["report"]
        if self.previous_estimate is not None:
            step["prior_prediction"] = self.previous_estimate
            self.previous_estimate = None
        if self.evaluation:
            self.history.append([r["time"], r["arrived"], step["fingerprint"],
                                 fingerprint(step["frame"])])
        if step["failed"] or r["done"]:
            if self.evaluation:
                self.final = dict(seed=self.seed, **result)
            self.close()
            self.episode += 1
            self.period = 0

    def snapshot(self, folder, generation):
        info = dict(episode=self.episode, period=self.period, final=self.final,
                    history=self.history, previous_estimate=self.previous_estimate)
        if self.env is not None:
            name = f"env-{self.index}-{generation%2}.state"
            self.env.save(folder/name)
            info.update(state=name, signature=self.signature())
        return info

    def signature(self):
        obs, valid = self.env.observe()
        return (self.env.report(), self.env.risk(), self.env.audit(), valid,
                fingerprint(obs), fingerprint(self.env.resources()))

    def restore(self, folder, info):
        self.close()
        self.episode, self.period = info["episode"], info["period"]
        self.final, self.history = info["final"], info["history"]
        self.previous_estimate = info["previous_estimate"]
        if "state" in info:
            self.open()
            self.env.restore(folder/info["state"])
            if self.signature() != info["signature"]:
                raise RuntimeError("lane restore mismatch")


def evidence(step):
    path = step["path"]
    return dict(**{k: v for k, v in step.items()
                   if k not in ("frame", "path", "observation", "successor")},
                frame_sha=fingerprint(step["frame"]), actions=path["actions"],
                logp=path["logs"].tolist(), **path["stats"])


def collect(pool, lanes, actor, catalog, version, folder, first, count, deadline, status):
    blocks = [[] for _ in lanes]
    for j in range(count):
        active = [lane for lane in lanes if lane.final is None]
        if not active:
            break
        status(version=version, slot=first+j, active=len(active))
        work = {}
        for lane in active:
            if time() >= deadline:
                raise TimeoutError("deadline before placement")
            step = lane.begin(actor, catalog, version)
            future = pool.submit(run_slot, lane.env, step["path"]["layout"], deadline)
            work[future] = lane, step
        for future in as_completed(work):
            lane, step = work[future]
            lane.finish(step, future.result())
            blocks[lane.index].append(step)
            atomic(folder/f"slot-{first+j:04d}-{lane.index}.json", evidence(step))
            print(f"v={version} slot={first+j} lane={lane.index} seed={step['seed']} "
                  f"period={step['period']} replicas={step['path']['stats']['replicas']} "
                  f"reward={-step['cost']:.5g} pending={step['report']['pending']} "
                  f"risk={step['risk']['reason']} engine={step['simulation_s']:.2f}s", flush=True)
        if time() >= deadline:
            raise TimeoutError("deadline at physical boundary")
    if not lanes[0].evaluation and lanes[0].cfg.get("horizon", 2) == 2:
        for lane, block in zip(lanes, blocks):
            if lane.env is not None:
                block[-1]["successor"] = (lane.env.observe(), lane.env.resources())
    return blocks


def write_checkpoint(folder, generation, lanes, **payload):
    # Alternating banks protect the last committed unit during a crash.
    saved = [lane.snapshot(folder, generation) for lane in lanes]
    atomic(folder/"latest.pt", dict(generation=generation, lanes=saved,
                                    torch_rng=torch.get_rng_state(), **payload))


def restore_checkpoint(folder, lanes):
    state = torch.load(folder/"latest.pt", map_location="cpu", weights_only=False)
    for lane, info in zip(lanes, state["lanes"], strict=True):
        lane.restore(folder, info)
    torch.set_rng_state(state["torch_rng"])
    return state
