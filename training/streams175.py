"""Four live independent streams. Siblings fork before the physical event frontier."""
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np
import torch

from agents.actor175 import sample, replay
from training.learn175 import pack, batch, Transition, GROUPS
from simulation.agentd175_env import AgentDEnv


def fresh_seed(key, stream, epoch):
    return int(np.random.SeedSequence([key, stream, epoch, 175]).generate_state(1)[0])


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
        draws, full = {}, {}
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
                    full[i] = state if learner.variant == "F" else pack(ob, prev, "F")
                    tm = perf_counter()
                    twin = i == 4 and period == 0
                    p = sample(learner.policy, state, ob,
                               np.random.default_rng(keys[i, period]),
                               draws[pair] if twin else None, split if twin else 0)
                    draws[i] = p
                    if not hasattr(p, "state"):
                        raise AssertionError("policy must retain its input")
                    if verify:
                        err = max(err, replay(learner.policy, p, ob))
                    actor_seconds += perf_counter()-tm
                    jobs[i] = self.pool.submit(env[i].step, p.x)
                for i in schedule:
                    result = jobs[i].result()
                    if period == 0 and result["done"]:
                        raise RuntimeError("a two-period window crossed a stream boundary")
                    # Never pass a future observation back into its generating action.
                    after = (draws[i].state if result["done"] else
                             pack(env[i].observe(), result["feedback"], learner.variant))
                    lanes[i].append(Transition(draws[i], result, after, full[i]))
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
            if not np.array_equal(lanes[4][0].path.ids[:split], lanes[pair][0].path.ids[:split]):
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
    """Only siblings with identical states supply paired calibration evidence."""
    from agents.physics175 import label
    from training.learn175 import GROUP_INDEX
    start = perf_counter()
    ts = [t for lane in lanes for t in lane]
    paths = [t.path for t in ts]
    for t in ts:
        t.labels = label(t.out)
    ys = np.stack([np.concatenate([t.out["feedback"], t.out["dwell"]]) for t in ts])
    boundary = np.stack([t.out["boundary_dwell"] for t in ts])
    truth = torch.from_numpy(np.concatenate([ys[:, :3296], boundary], 1)).float()
    x = np.stack([p.x for p in paths])
    states = batch([t.full for t in ts])
    def predict(arr):
        return learner.physics(states, torch.tensor(arr, dtype=torch.float32))["y"]
    pred = predict(x)
    beta = learner.beta()
    coeff = beta[GROUP_INDEX]
    controls = np.asarray([sorted(p.controls) for p in paths], dtype=np.int64)
    alt = torch.stack([predict(np.stack([p.controls[cuts[k]] for p, cuts in zip(paths, controls)]))
                       for k in range(controls.shape[1])], 1) if controls.size else pred[:,None,:0]
    for i,t in enumerate(ts):
        t.phys_y = truth[i].expand(32,-1).clone()
        # Given the first c draws, both completions have the same law. A
        # correction at c is also centered at every earlier revealed prefix.
        left = 0
        for k,c in enumerate(controls[i]):
            t.phys_y[left:c] += coeff*(alt[i,k]-pred[i])
            left = c
    dy = (truth[2*pair]-truth[8]).double()
    dm = (pred[2*pair]-pred[8]).double()
    def grouped(v):
        return torch.stack([v[GROUP_INDEX==g].sum() for g in range(len(GROUPS))])
    learner.moments.append(torch.stack([grouped(dy*dm), grouped(dm.square())]))
    cost = np.array([t.out["cost"] for t in ts])
    def mse(v):
        return (grouped(v.square())/torch.tensor(GROUPS)).tolist()
    info = dict(cost=float(cost[:8].sum()), tail=float(sum(t.out["tail"] for t in ts[:8])),
                pending=[int(t.out["boundary_pending"]) for t in ts[:8]],
                replicas=float(x[:8].sum((1, 2)).mean()), logp=float(np.mean([p.logp for p in paths[:8]])),
                swap_bits=int(np.count_nonzero(x[2*pair] != x[8])),
                pair_delta=float(cost[2*pair:2*pair+2].sum()-cost[8:].sum()),
                phys_diff_mse=mse(dm-dy), zero_diff_mse=mse(dy), beta=beta.tolist(),
                delta_pred=float(dm[3296:].sum()), delta_actual=float(dy[3296:].sum()),
                max_area_gap=float(np.abs(ys[:,3296:].sum(1)-cost).max()),
                measure_s=perf_counter()-start)
    raw = dict(x=x, order=np.stack([p.order for p in paths]), actual=ys, prediction=pred.numpy(),
               indices=np.array([p.ids for p in paths]), cost=cost, cuts=controls,
               control_predictions=alt.numpy(), logp=np.array([[float(c.lp[c.index]) for c in p.steps] for p in paths]),
               **{k:v.numpy() for k,v in states.items() if k not in {"routes","beta"}})
    raw["demand_beta"] = states["beta"].numpy()
    for key in ts[0].labels:
        if key != "y":
            raw[key] = np.stack([t.labels[key].numpy() for t in ts])
    return info, raw
