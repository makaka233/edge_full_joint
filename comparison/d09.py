"""D09. Historical DirectMatrix block training with fixed physical scheduling."""
from hashlib import sha256
import json
import subprocess
import time

import numpy as np
import torch

from agents.deployment.policy import decode_scores_original
from comparison.d06_physical import State, connect
from comparison.env_acceptance import arrivals, write
from comparison.legacy_dst import (ARCHIVE, BLOCK, SEED, SOURCE, Learners, key,
                                   macro_input, weights)
from comparison.physical import H, PROJECT, build
from simulation.demand_mix import MixDemand
from simulation.reward import holding_cost, switch_cost, system_reward
from simulation.topology import placement_features


SEEDS = range(SEED, SEED+5)
EVAL = range(126901, 126905)
BLOCKS = 4


class Physical(State):
    """Expose the two read-only Runner observations used by the old baseline."""
    def active(self):
        return int(self.stat()[0][1])

    def physical_snapshot(self):
        cpu, flight, links = np.empty((28,32)), np.empty((28,32)), np.empty(104)
        if self.lib.fast_snapshot_state(self.engine, cpu.ctypes.data, flight.ctypes.data,
                                        links.ctypes.data):
            raise ArithmeticError('snapshot')
        return cpu, flight, links


def episode(lib, out, learner, traffic, block=None):
    train = block is not None
    horizon = BLOCK if train else 4
    seed = learner.seed
    epoch = learner.counts['D']
    tag = f'{seed}-' + (f'train-{block}' if train else f'eval-{epoch}-{traffic}')
    source = MixDemand(traffic)
    sim = Physical(lib, lib.review_create(0, horizon))
    layouts, credits, steps = [], [], []
    previous = None
    old = np.zeros((28,32), dtype=bool)
    offset = 0
    # learn_block uses last completion ONLY through last > i*H. First boundary
    # with zero pending produces exactly this mask, including delayed cohorts.
    settled_by = np.full(horizon, (horizon+1)*H)
    try:
        for p in range(horizon):
            start = p*H
            if sim.now != start or len(source.history) != p:
                raise ArithmeticError('history/clock')
            features = placement_features(old, source)
            if train:
                node = source.node_demand(start, start+H)
                value = learner.baseline(macro_input(sim, old, node, previous, p))
                previous = node
                x, logp, draw, mean = learner.proposal(
                    features, p, key(seed,'DS',block,'population'), key(seed,'DS',block,'scene'))
                credits.append((logp,value))
            else:
                with torch.no_grad():
                    mean = learner.d(features).numpy()
                draw = mean
                x = decode_scores_original(mean)
            np.savez_compressed(out/f'{tag}-{p}.npz', layout=x, mean=mean, draw=draw,
                                features=features.numpy())
            layouts.append(x)
            sim.deploy(x.astype(np.uint8))
            raw = source.read(start, start+H)
            sim.step(arrivals(raw,offset), start+H)
            offset += len(raw)
            age = sim.ages(p+1)
            steps.append(dict(period=p+1, copies=int(x.sum()), by_stage=x.sum(1).tolist(),
                              matrix=sha256(x.tobytes()).hexdigest(), time_s=sim.now,
                              source_full_period_sha=sha256(raw.tobytes()).hexdigest(),
                              admitted=int(age[:,0].sum()), pending=int(age[:,1].sum())))
            if sim.stopped:
                break
            if age[:,0].sum()!=offset:
                raise ArithmeticError('arrival ledger')
            done = np.flatnonzero(age[:,1]==0)
            settled_by[done] = np.minimum(settled_by[done], start+H)
            old = x
            source.advance()

        while not sim.stopped and sim.ages(horizon)[:,1].any():
            end = source.clock+1
            raw = source.read(source.clock,end)
            sim.step(arrivals(raw,offset),end)
            offset += len(raw)
            if end == source.period*H:
                source.advance()

        stats = sim.stat()[0]
        age = sim.ages(len(steps))
        result = dict(tag=tag, seed=seed, training=train, traffic=traffic,
                      before=epoch, steps=steps, severe=sim.stopped, seconds=sim.now,
                      admitted=int(age[:,0].sum()), pending=int(age[:,1].sum()),
                      live=int(stats[1]), peak=int(stats[2]), sustained_s=float(stats[3]),
                      original_return=None, mean_ms=None, before_hash=weights(learner.d))
        if sim.stopped:
            if stats[1]<=2500 or abs(stats[3]-30)>1e-6:
                raise ArithmeticError('severe guard')
            result['snapshot_sha'] = sim.save(out/f'{tag}.chk')
        else:
            if age[:,1].any() or (age[:,0]<=0).any() or len(steps)!=horizon:
                raise ArithmeticError('unsettled')
            rewards = []
            for p, x in enumerate(layouts):
                n, done, delay = sim.cohort(p)
                if n!=done or n!=age[p,0] or not np.isclose(delay,age[p,2]):
                    raise ArithmeticError('cohort accounting')
                fee = switch_cost(layouts[p-1],x) if p else 0.
                rewards.append(float(system_reward(delay/n, holding_cost(x), fee)))
            result.update(original_return=sum(rewards), rewards=rewards,
                          mean_ms=float(1000*age[:,2].sum()/age[:,0].sum()))
            if train:
                learner.learn_block(credits,rewards,settled_by)
                torch.save(dict(d=learner.d.state_dict(), baseline=learner.baseline.state_dict(),
                                dopt=learner.dopt.state_dict(), gopt=learner.gopt.state_dict(),
                                offset=learner.offset), out/f'{tag}.pt')
            else:
                check = sim.overall(layouts)
                if not (np.isclose(check['original_return'],sum(rewards))
                        and np.isclose(check['mean_ms'],result['mean_ms'])):
                    raise ArithmeticError('evaluation mismatch')
        result.update(after=learner.counts['D'], after_hash=weights(learner.d))
        changed = train and not sim.stopped
        if result['after']!=epoch+int(changed) or (result['before_hash']!=result['after_hash'])!=changed:
            raise ArithmeticError('update mismatch')
        print(tag, len(steps), round(sim.now,2), result['pending'], result['after'],
              result['original_return'], result['mean_ms'], flush=True)
        return result
    finally:
        sim.close()



def run(out):
    start = time.perf_counter()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    sha = subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    expected = json.loads((PROJECT/'research/D09/initial.json').read_bytes())
    models = {s:Learners(s) for s in SEEDS}
    for s, learner in models.items():
        if {k:learner.hashes()[k] for k in ('D','baseline')} != expected[str(s)]:
            raise RuntimeError('historical initialization')
    lib, meta = build(out,acceptance=True)
    connect(lib)
    files = ['comparison/d09.py','comparison/legacy_dst.py','comparison/physical.py',
             'comparison/d06_physical.py','comparison/env_acceptance.py',
             'comparison/env_acceptance.cpp','comparison/physical.cpp','agents/deployment/policy.py',
             'simulation/demand_mix.py','simulation/reward.py','simulation/topology.py',
             'configs/environment.yaml','configs/services.yaml','configs/training.yaml']
    write(out/'manifest.json',dict(sha=sha, historical=SOURCE, archive=ARCHIVE, initial=expected,
          train={s:[key(s,'DS',b,'traffic') for b in range(BLOCKS)] for s in SEEDS},
          evaluation=list(EVAL), block=BLOCK, blocks=BLOCKS, gs_seconds=H,
          scheduler='review_create(0)', torch=str(torch.__version__), numpy=np.__version__,
          code={p:sha256((PROJECT/p).read_bytes()).hexdigest() for p in files}, **meta))
    rows = []
    def record(result):
        rows.append(result)
        write(out/'summary.json',dict(sha=sha,complete=False,results=rows))

    for seed, model in models.items():
        for b in range(BLOCKS):
            result = episode(lib,out,model,key(seed,'DS',b,'traffic'),b)
            record(result)
            if result['severe']:
                break
    for seed, final in models.items():
        versions = [Learners(seed),final] if final.counts['D'] else [final]
        for item in versions:
            for traffic in EVAL:
                record(episode(lib,out,item,traffic))
        if final.counts['S'] or final.counts['T'] or final.counts['D']!=final.counts['baseline']:
            raise ArithmeticError('unexpected updates')
    write(out/'summary.json',dict(sha=sha,complete=True,results=rows,
          updates={s:m.counts for s,m in models.items()},wall_seconds=time.perf_counter()-start))
