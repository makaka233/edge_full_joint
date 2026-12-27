"""Four live independent streams. Siblings fork before the physical event frontier."""
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np
import torch

from agents.actor174 import batch, sample, replay
from agents.physics174 import pack
from simulation.agentd174_env import AgentDEnv
from training.learn174 import Transition, UNITS, GROUPS


def fresh_seed(key, stream, epoch):
    return int(np.random.SeedSequence([key, stream, epoch, 174]).generate_state(1)[0])


class Streams:
    def __init__(self, dll, seed):
        self.dll, self.seed = dll, seed
        self.pool = ThreadPoolExecutor(max_workers=5)
        self.epoch = [0]*4
        self.env = [AgentDEnv(dll, fresh_seed(seed, i, 0)) for i in range(4)]
        self.prev = np.zeros((4, 3296))
        self.count = np.zeros(4, np.int64)

    def save(self, directory):
        for i, e in enumerate(self.env):
            if e.t:
                e.save(directory / f"stream{i}.bin")
        return dict(epoch=self.epoch, prev=self.prev, count=self.count,
                    ticks=[e.t for e in self.env], hashes=[e.fingerprint() for e in self.env])

    def restore(self, directory, saved):
        self.prev, self.count = saved["prev"], saved["count"]
        self.epoch = saved["epoch"]
        for i, t in enumerate(saved["ticks"]):
            e = self.reset(i)
            if t:
                e.restore(directory / f"stream{i}.bin")
            if e.t != t or e.fingerprint() != saved["hashes"][i]:
                raise AssertionError("native restart mismatch")

    def reset(self, i):
        self.env[i].close()
        self.env[i] = AgentDEnv(self.dll, fresh_seed(self.seed, i, self.epoch[i]))
        return self.env[i]

    def close(self):
        self.pool.shutdown(wait=True)
        for env in self.env:
            env.close()

    def collect(self, learner, rng, verify=False):
        # Draw the lane, cut, and independent continuation randomness before action sampling.
        pair, split = int(rng.integers(4)), int(rng.integers(32))
        keys = rng.integers(0, 2**62, (5, 2))
        shadow = self.env[pair].fork()
        env = self.env + [shadow]
        schedule = [pair, 4] + [i for i in range(4) if i != pair]
        lanes = [[] for _ in range(5)]
        jobs = {}
        draws = {}
        actor_seconds = 0.
        err = 0.
        arrived = 0
        seeds = [e.seed for e in env]
        ticks = [e.t for e in env]
        start = perf_counter()
        try:
            for period in range(2):
                for i in schedule:
                    if period == 1:
                        jobs[i].result()
                    ob = env[i].observe()
                    prev = self.prev[pair if i == 4 else i] if not period else lanes[i][0].out["feedback"]
                    state = pack(ob, prev, learner.variant)
                    tm = perf_counter()
                    twin = i == 4 and period == 0
                    p = sample(learner.behavior, learner.actor, state, ob,
                               np.random.default_rng(keys[i, period]),
                               draws[pair] if twin else None, split if twin else 0)
                    draws[i] = p
                    if verify:
                        err = max(err, replay(learner.behavior, learner.actor, p, ob))
                    actor_seconds += perf_counter()-tm
                    jobs[i] = self.pool.submit(env[i].step, p.x)
                for i in schedule:
                    result = jobs[i].result()
                    if period == 0 and result["done"]:
                        raise RuntimeError("a two-period window crossed a stream boundary")
                    # Never pass a future observation back into its generating action.
                    after = (draws[i].state if result["done"] else
                             pack(env[i].observe(), result["feedback"], learner.variant))
                    lanes[i].append(Transition(draws[i], result, after))
                if lanes[4][-1].out["arrived"] != lanes[pair][-1].out["arrived"]:
                    raise AssertionError("exogenous arrivals differ")
            for i in range(4):
                out = lanes[i][-1].out
                arrived += int(out["arrived"])-int(self.count[i])
                self.count[i] = out["arrived"]
                self.prev[i] = out["feedback"]
                if out["done"]:
                    self.epoch[i] += 1
                    self.reset(i)
                    self.prev[i].fill(0.)
                    self.count[i] = 0
            if not np.array_equal(lanes[4][0].path.order, lanes[pair][0].path.order):
                raise AssertionError("common order")
            if lanes[4][0].path.ids[:split] != lanes[pair][0].path.ids[:split]:
                raise AssertionError("common prefix")
        finally:
            if 4 in jobs:
                jobs[4].result()
            shadow.close()
        return lanes, pair, split, dict(collect_s=perf_counter()-start, draw_s=actor_seconds,
                       replay_error=err if verify else None, pair=pair, split=split,
                       arrivals=arrived, seeds=seeds, starts=ticks, draw_seeds=keys.tolist())


@torch.no_grad()
def measure(learner, lanes, pair):
    """Prequential predictions: obtained before any optimizer sees this transition."""
    all_t = [t for traj in lanes for t in traj]
    paths = [t.path for t in all_t]
    ys = np.stack([np.concatenate((t.out["feedback"], t.out["dwell"])) for t in all_t])
    inputs = batch([p.state for p in paths])
    x = np.stack([p.x for p in paths])
    predicted, _ = learner.behavior.decode(
        learner.behavior.encode(inputs), torch.from_numpy(x).float(), torch.ones(10, 32),
        torch.zeros(10, dtype=torch.long))
    yhat = predicted.numpy()
    c = np.array([t.out["cost"] for t in all_t])
    pair_difference = (ys[2*pair:2*pair+2]-ys[8:])
    pd = yhat[2*pair:2*pair+2]-yhat[8:]
    # The first sibling period shares the physical starting state. The next does not.
    scale = UNITS.numpy()
    def groups(z):
        return [float(np.square(g).mean()) for g in np.split(z, np.cumsum(GROUPS)[:-1])]
    info = dict(cost=float(c[:8].sum()), tail=sum(t.out["tail"] for t in all_t[:8]),
                pending=[t.out["boundary_pending"] for t in all_t[:8]],
                replicas=float(x[:8].sum((1, 2)).mean()), logp=float(np.mean([p.logp for p in paths[:8]])),
                swap_bits=int(np.count_nonzero(x[2*pair] != x[8])),
                pair_delta=float(c[2*pair:2*pair+2].sum()-c[8:].sum()),
                phys_diff_mse=groups((pd[0]-pair_difference[0])/scale),
                zero_diff_mse=groups(pair_difference[0]/scale),
                max_area_gap=float(np.abs(ys[:, 3296:].sum(1)-c).max()))
    archive = dict(x=x, order=np.stack([p.order for p in paths]), actual=ys, prediction=yhat,
                   indices=np.array([p.ids for p in paths]), cost=c,
                   logp=np.array([[float(a.lp[a.index]) for a in p.steps] for p in paths]),
                   controls=np.array([list(p.controls.items()) for p in paths]),
                   **{k: v.numpy() for k, v in inputs.items() if k != "routes"})
    return info, archive
