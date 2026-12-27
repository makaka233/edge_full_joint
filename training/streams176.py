"""Independent internal legal draws and complete physical event feedback."""
from time import perf_counter
import numpy as np
import torch

from agents.rank176 import sample,replay
from agents.physics175 import label
from training.learn175 import Transition,pack,batch,GROUPS
from training.streams175 import Streams as PhysicalStreams


class Streams(PhysicalStreams):
    def collect(self, learner, rng, verify=False):
        # Paired environments share exogenous randomness but no latent actions.
        pair, split = int(rng.integers(4)), 0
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
                    state = pack(ob, prev, "F")
                    full[i] = state
                    tm = perf_counter()
                    p = sample(learner.policy, state, ob, np.random.default_rng(keys[i, period]))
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
                             pack(env[i].observe(), result["feedback"], "F"))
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
        finally:
            if 4 in jobs:
                jobs[4].result()
            shadow.close()
        return lanes, pair, split, dict(collect_s=perf_counter()-start, draw_s=actor_seconds,
                       replay_error=err if verify else None, pair=pair, split=split,
                       arrivals=arrived, seeds=seeds, starts=ticks, draw_seeds=keys.tolist())


@torch.no_grad()
def measure(learner, lanes, pair):
    ts = [t for lane in lanes for t in lane]
    for t in ts:
        t.labels = label(t.out)
    paths = [t.path for t in ts]
    ys = np.stack([np.concatenate([t.out["feedback"],t.out["dwell"]]) for t in ts])
    yhat = np.stack([p.prediction[p.index].numpy() for p in paths])
    chosen = np.stack([p.parts[p.index].numpy() for p in paths])
    predicted = np.array([float(p.estimates[p.index]) for p in paths])
    truth = np.stack([t.out["boundary_dwell"] for t in ts])
    x = np.stack([p.x for p in paths])
    cost = np.array([t.out["cost"] for t in ts])
    prob = np.stack([p.logits.double().softmax(0).numpy() for p in paths])
    y = np.concatenate((ys[:,:3296],truth),1)
    dy = y[2*pair]-y[8]
    dm = yhat[2*pair].astype(float)-yhat[8]
    def mse(v):
        return [float(np.mean(g*g)) for g in np.split(v,np.cumsum(GROUPS)[:-1])]
    info = dict(cost=float(cost[:8].sum()),tail=float(sum(t.out["tail"] for t in ts[:8])),
                pending=[int(t.out["boundary_pending"]) for t in ts[:8]],
                replicas=float(x[:8].sum((1,2)).mean()), logp=float(np.mean([p.logp for p in paths[:8]])),
                swap_bits=int(np.count_nonzero(x[2*pair]!=x[8])),
                pair_delta=float(cost[2*pair:2*pair+2].sum()-cost[8:].sum()),
                phys_diff_mse=mse(dm-dy),zero_diff_mse=mse(dy),
                readout_delta=float(predicted[2*pair]-predicted[8])*1.e6,
                delta_pred=float(dm[3296:].sum()),delta_actual=float(dy[3296:].sum()),
                max_area_gap=float(np.abs(ys[:,3296:].sum(1)-cost).max()),
                peak_choice=float(prob.max(1).mean()),select_entropy=float(-(prob*np.log(prob)).sum()/len(paths)))
    raw = dict(x=x,order=np.stack([p.order for p in paths]),actual=ys,prediction=yhat,
               indices=np.array([p.ids for p in paths]),cost=cost,
               logp=np.array([p.logp for p in paths]),selected=np.array([p.index for p in paths]),
               latent_ids=np.stack([p.bundle.ids for p in paths]),prob=prob,
               latent_x=np.stack([p.bundle.x for p in paths]),readout=chosen,
               latent_lp=np.stack([p.bundle.logp.numpy() for p in paths]),
               estimates=np.stack([p.estimates.numpy() for p in paths]),
               **{k:v.numpy() for k,v in batch([t.full for t in ts]).items() if k not in {"routes","beta"}})
    raw["demand_beta"] = np.stack([t.full["beta"].numpy() for t in ts])
    for key in ts[0].labels:
        if key!="y":
            raw[key]=np.stack([t.labels[key].numpy() for t in ts])
    return info, raw
