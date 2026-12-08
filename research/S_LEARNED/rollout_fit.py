"""Fit a linear dispatch policy from scratch using end-to-end delays from full physical windows."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from functools import lru_cache
import json
from pathlib import Path
import os

import numpy as np
import torch

from edge_joint import matched_service as native
from edge_joint.adaptive_training import request_metrics
from research.DST_ARCHITECTURE_AUDIT.score_projection import unpack_matrix
from research.S_LATENCY.experiment import TRAIN_LAYOUTS
from scripts import exp088_run as physics, exp115_parallel
from scripts.exp115_train import make_case
from scripts.prepare_joint_inputs import prepare
from .ranker import candidate_features, FEATURE_NAMES, LearnedRanker

# Numerical features that differ between candidate nodes. None receives a fixed sign, weight or default.
ACTION_COLUMNS = tuple(range(12))
FIT_POPULATION = 20270802
VALIDATION_POPULATION = 20270807
N_GENERATIONS, N_SAMPLES, N_ELITE = 16, 20, 5


@lru_cache(maxsize=10)
def trace(population, index):
    case = make_case(population, 'DS', index, h=8)
    env = native.world(case, native.read('runs/results/EXP112/protocol.json')['candidate'])
    env.w.t = 0.
    arrivals = env.w.arrivals(0., 24., np.random.default_rng(case['traffic']))
    layout = unpack_matrix(TRAIN_LAYOUTS[index % len(TRAIN_LAYOUTS)], (28,32))
    return env, arrivals, layout


class Window(physics.ForkableMeasuredSimulator):
    def __init__(self, env, layout, theta):
        self.theta = theta
        self.request = None
        super().__init__(env, layout, self.select, 1, 0, False)

    def ready(self, request, previous=None):
        self.request = request
        return super().ready(request, previous)

    def select(self, obs, mask):
        x = candidate_features(self, self.request, obs, mask)
        costs = x[:, :len(ACTION_COLUMNS)] @ self.theta
        return int(np.argmin(np.where(mask, costs, np.inf)))


def score(task):
    theta, population, indices = task
    records = []
    for index in indices:
        env, arrivals, layout = trace(population, index)
        sim = Window(env, layout, theta)
        sim.add_arrivals(arrivals)
        sim.run_until(32.)
        sim.verify()
        m = request_metrics(sim.requests, 32., env.failure_penalty)
        if m['requests'] != len(arrivals):
            raise ValueError("Lost a training request")
        records.append((m['requests'], m['e2e_penalized'], m['censored']))
    mean_ms = 1000 * sum(n * d for n, d, _ in records) / sum(n for n, _, _ in records)
    return mean_ms, records


def initialize(root):
    torch.set_num_threads(1)
    native.ROOT = Path(root) / 'private' / str(os.getpid())
    native.install('multi')
    exp115_parallel.plan_guard = lambda _: nullcontext()


def fit(args):
    prepare()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(args.seed)
    size = len(ACTION_COLUMNS)
    mean = rng.normal(0, .1, size)
    spread = np.ones(size)
    centers = [mean.copy()]
    reg = dict(seed=args.seed, columns=FEATURE_NAMES[:size], init=mean.tolist(), population=FIT_POPULATION,
               validation_population=VALIDATION_POPULATION, validation_indices=[90,91,92,93],
               generations=N_GENERATIONS, policies_per_generation=N_SAMPLES, elite=N_ELITE,
               objective="request-weighted penalized E2E, 24 s traffic plus 8 s tail",
               output_model="lowest validation E2E among generation means")
    (root/'registration.json').write_text(json.dumps(reg,indent=2))
    with ProcessPoolExecutor(max_workers=args.jobs,initializer=initialize,initargs=(root,)) as pool:
        with (root/'iterations.jsonl').open('x') as out:
            for gen in range(N_GENERATIONS):
                # Common random numbers within each generation. Each stream uses a fresh lifecycle and demand.
                indices = [2*gen, 2*gen+1]
                if gen:
                    samples = rng.normal(mean, spread, (N_SAMPLES, size))
                else:
                    samples = rng.normal(0, 1, (N_SAMPLES, size))
                samples[0] = mean
                outcomes = list(pool.map(score, [(w, FIT_POPULATION, indices) for w in samples]))
                elite = samples[np.argsort([m for m, _ in outcomes])[:N_ELITE]]
                mean = .25*mean + .75*elite.mean(axis=0)
                spread = np.maximum(.10, .45*spread + .55*elite.std(axis=0))
                centers.append(mean.copy())
                data = dict(generation=gen, indices=indices, candidates=samples.tolist(),
                            scores=outcomes, mean=mean.tolist(), spread=spread.tolist())
                out.write(json.dumps(data)+'\n')
                out.flush()
                print(gen, 'mean E2E before update (ms)', round(outcomes[0][0],2),flush=True)
        validation = list(pool.map(score, [(w,VALIDATION_POPULATION,[90,91,92,93]) for w in centers]))
    best = int(np.argmin([m for m,_ in validation]))
    record = dict(validation=validation, selected_generation=best, selected=centers[best].tolist())
    (root/'validation.json').write_text(json.dumps(record,indent=2))
    model = LearnedRanker(args.seed)
    with torch.no_grad():
        model.output.weight.zero_()
        model.linear.weight.zero_()
        model.linear.weight[0, :size].copy_(torch.tensor(centers[best]))
    torch.save(dict(kind='learned_dispatch_v1',features=FEATURE_NAMES,seed=args.seed,
                    state_dict=model.state_dict()),root/'policy.pt')
    print('selected', best, 'validation mean ms', validation[best][0], flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,default=20261113)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--jobs',type=int,default=3)
    fit(p.parse_args())
