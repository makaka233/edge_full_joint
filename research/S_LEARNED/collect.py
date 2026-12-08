"""Measure one-dispatch system costs on fresh, paired, finite training cohorts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from copy import copy
from dataclasses import replace
from itertools import groupby
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from comparison.monolithic_service.environment import MeasuredMultistageSimulator
from edge_joint import matched_service as native
from research.DST_ARCHITECTURE_AUDIT.mectf import CurrentWork, estimates
from research.DST_ARCHITECTURE_AUDIT.score_projection import unpack_matrix
from research.S_LATENCY.experiment import TRAIN_LAYOUTS
from .ranker import build_policy, candidate_features, FEATURE_NAMES
from scripts import exp115_parallel, exp115_train
from scripts.prepare_joint_inputs import prepare


SECONDS_PER_SEGMENT = 2.
WARM_SECONDS = .55
FOCAL_END = 1.30


class Trial(MeasuredMultistageSimulator):
    """Replay the same cohort with one optional intervention under a frozen continuation."""
    def __init__(self, env, matrix, arrivals, sample_times, action=None, *, model=None):
        self.continuation_model = model
        self.current = None
        self.sample_times = list(sample_times)
        self.focal_action = action
        self.fired = False
        self.openings = []
        super().__init__(env, matrix, self.choose, 1, 0, False)
        self.cpu_caps = tuple(r.capacity for r in self.cpu)
        self.link_caps = tuple(r.capacity for r in self.wired)
        self.add_arrivals(arrivals)

    def observation(self, request):
        self.current = request
        # Uncollected continuations choose P3 from the native queue state directly.
        # The actual focal state always uses the simulator's unmodified 24 features.
        due = bool(self.sample_times and self.now >= self.sample_times[0] and self.now <= FOCAL_END)
        focal = self.focal_action is not None and (request.id,request.index) == self.focal_action[:2]
        if self.continuation_model is not None or due or focal:
            return super().observation(request)
        stage = self.c.services[request.arrival.service][request.index]
        return np.empty(0, np.float32), self.deployment[stage]

    def choose(self, obs, mask):
        r = self.current
        features = None
        if self.continuation_model is None:
            stage = self.c.services[r.arrival.service][r.index]
            work, size = self.w.stages[stage, :2]
            state = CurrentWork(self.cpu_caps, tuple(v.outstanding() for v in self.cpu),
                                tuple(self.inflight_cpu), self.link_caps,
                                tuple(v.outstanding() for v in self.wired), self.w.routes[r.source], work, size)
            choices = [v[0] for v in sorted(estimates(state, mask), key=lambda row: (row[-1],row[0]))]
        else:
            legal = np.flatnonzero(mask)
            features = candidate_features(self, r, obs, mask)
            if hasattr(self.continuation_model, "dispatch_costs"):
                costs = self.continuation_model.dispatch_costs(self, r, mask, legal, features)
            else:
                costs = self.continuation_model.costs(features[legal])
            choices = legal[np.argsort(costs, kind="stable")].tolist()
        action = choices[0]
        if self.focal_action is not None and (r.id, r.index) == self.focal_action[:2]:
            _, _, alt, expected, old, when = self.focal_action
            if (self.fired or action != old or self.now != when or
                    hashlib.sha256(obs.tobytes()).hexdigest() != expected):
                raise AssertionError('State or behavior before the intervention changed')
            self.fired = True
            return alt
        if (len(choices) > 1 and self.sample_times and
                self.sample_times[0] <= self.now <= FOCAL_END):
            self.sample_times.pop(0)
            if features is None:
                features = candidate_features(self, r, obs, mask)
            self.openings.append(dict(features=features, id=r.id, stage=r.index,
                service=r.arrival.service, moment=self.now, choices=choices,
                active=self.active_requests, signature=hashlib.sha256(obs.tobytes()).hexdigest()))
        return action

    def outcomes(self):
        deadline = SECONDS_PER_SEGMENT + self.env.tail
        self.run_until(deadline)
        if self.continuation_model is None and (self.active_requests or any(r.finish is None for r in self.requests)):
            raise ValueError('Cohort did not drain by the common deadline')
        if self.focal_action is not None and not self.fired:
            raise ValueError('Requested intervention did not occur')
        return np.array([(r.finish if r.finish is not None else deadline + self.env.failure_penalty)
                         - r.arrival.time for r in self.requests])


def measure(env, matrix, arrivals, rng, samples, alternatives, *, model=None):
    times = [WARM_SECONDS + (k + rng.random()) * (FOCAL_END-WARM_SECONDS) / samples for k in range(samples)]
    base = Trial(env, matrix, arrivals, times, model=model)
    factual = base.outcomes()
    records = []
    for row in base.openings:
        ordered = row['choices']
        # Always cover nearby competitors and sample from the entire legal tail.
        nearby = 3 if model is None else max(1, min(2, alternatives - 1))
        keep = min(nearby, alternatives, len(ordered))
        take = min(alternatives, len(ordered)) - keep
        actions = ordered[:keep] + sorted(rng.choice(ordered[keep:], size=take, replace=False).tolist())
        for node in actions:
            if node == ordered[0]:
                delays = factual
            else:
                intervention = (row['id'], row['stage'], node, row['signature'], ordered[0], row['moment'])
                arm = Trial(env, matrix, arrivals, (), intervention, model=model)
                delays = arm.outcomes()
            if delays.shape != factual.shape:
                raise ValueError('Arrival cohort changed under intervention')
            delta = delays - factual
            records.append((row, node, delta.sum(), delta[row['id']], factual.sum(), len(factual)))
    return records


def measure_policy_cohort(env, matrix, arrivals, rng, model, samples=2, alternatives=5):
    """Return measured (candidate features, system-delay differences in seconds) per decision.

    All dispatches up to and following the single intervention use the provided frozen
    network. Alternative hosts include uniform draws from the remaining legal choices.
    The caller supplies a revealed training cohort with arrival times in [0, 2).
    """
    if model is None or samples < 1 or alternatives < 2:
        raise ValueError("A learned continuation, positive sample count and multiple legal probes are required")
    arrivals = tuple(arrivals)
    if any(not 0 <= a.time < SECONDS_PER_SEGMENT for a in arrivals):
        raise ValueError("Use a training cohort with local times in [0, 2) seconds")
    # Resource and request queues are newly allocated. Keep the original world's
    # current demand, layout and clock intact while replaying this short cohort.
    local = copy(env)
    local.w = copy(env.w)
    local.w.t = 0.
    records = measure(local, matrix, arrivals, rng, samples, alternatives, model=model)
    groups = []
    for _, entries in groupby(records, key=lambda r: (r[0]['id'], r[0]['stage'])):
        rows = list(entries)
        groups.append((np.stack([r[0]['features'][r[1]] for r in rows]), np.array([r[2] for r in rows])))
    return groups


def shard(root, split, number, slots, samples, alternatives, model_path=None, model_seed=None):
    slotdir = root / f'{split}-{number:03d}'
    slotdir.mkdir(parents=True, exist_ok=False)
    native.ROOT = slotdir / 'private'
    native.install('multi')
    base_seed = 20270831 if split == 'train' else 20271123
    case = exp115_train.make_case(base_seed, 'DS', number, h=8)
    rng = np.random.default_rng(native.key(base_seed, number, 'scheduler_counterfactual'))
    candidate = native.read('runs/results/EXP112/protocol.json')['candidate']
    with patch.object(exp115_parallel,'plan_guard',lambda _: nullcontext()):
        env = native.world(case, candidate)
    model = build_policy(model_seed, model_path) if model_path is not None else None
    continuation = dict(mode="p3")
    reference_key = "p3_node"
    if model is not None:
        with model_path.open("rb") as weights:
            digest = hashlib.file_digest(weights, "sha256").hexdigest()
        continuation = dict(mode="learned", model_seed=model_seed, model_sha256=digest)
        reference_key = "reference_node"
    packed = TRAIN_LAYOUTS[number%len(TRAIN_LAYOUTS)]
    matrix = unpack_matrix(packed,(28,32))
    xs, ys, groups, nodes, privates, sums, counts, originals = [], [], [], [], [], [], [], []
    openings, unique_requests, segment_hashes = [], 0, []
    for slot in range(slots):
        # Generate a whole native window once and partition its actual request stream.
        arrivals = env.w.arrivals(0.,24.,rng)
        local = env
        if model is not None:
            local = copy(env)
            local.w = copy(env.w)
            local.w.t = 0.
        for segment in range(round(24/SECONDS_PER_SEGMENT)):
            start = SECONDS_PER_SEGMENT*segment
            requests = [replace(a,time=a.time-start) for a in arrivals if start<=a.time<start+SECONDS_PER_SEGMENT]
            unique_requests += len(requests)
            segment_hashes.append(hashlib.sha256(repr([(a.time,a.user,a.service,a.access) for a in requests]).encode()).hexdigest())
            records = measure(local, matrix, requests, rng, samples, alternatives, model=model)
            prev = None
            for row, node, delta, own, factual, count in records:
                if row is not prev:
                    openings.append(dict(slot=slot,segment=segment,**{k:row[k] for k in (
                        'id','stage','service','moment','active','signature')}, legal=len(row['choices']),
                        **{reference_key: row['choices'][0]}))
                    prev = row
                xs.append(row['features'][node])
                groups.append(len(openings)-1)
                nodes.append(node)
                ys.append(delta)
                privates.append(own)
                sums.append(factual)
                counts.append(count)
                originals.append(row['choices'][0])
        env.w.advance()
    output = slotdir/'labels.npz'
    np.savez_compressed(output, x=xs,y=ys, group=groups,node=nodes,own_delta=privates,
                        reference_sum=sums,request_count=counts,**{reference_key:originals})
    receipt = dict(split=split,shard=number,case=case,slots=slots,layout=packed,samples_per_segment=samples,
        nodes_per_state=alternatives,groups=len(openings),labels=len(ys),unique_requests=unique_requests,
        segment_arrival_sha256=segment_hashes, openings=openings,feature_names=list(FEATURE_NAMES),
        continuation=continuation)
    (slotdir/'receipt.json').write_text(json.dumps(receipt,indent=2),encoding='utf8')
    print(split,number,len(openings),len(ys),flush=True)
    return output


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output',type=Path,required=True)
    cli.add_argument('--split',choices=('train','validation'),required=True)
    cli.add_argument('--start',type=int,default=0)
    cli.add_argument('--shards',type=int,default=8)
    cli.add_argument('--slots',type=int,default=2)
    cli.add_argument('--states-per-segment',type=int,default=6)
    cli.add_argument('--alternatives',type=int,default=7)
    cli.add_argument('--workers',type=int,default=4)
    cli.add_argument('--continuation', type=Path, help="Frozen network for every dispatch, including the factual one")
    cli.add_argument('--model-seed', type=int, help="Initialization seed of the frozen continuation network")
    a=cli.parse_args()
    if (a.continuation is None) != (a.model_seed is None):
        cli.error('Supply both --continuation and --model-seed for network-only collection')
    if a.continuation is not None:
        a.continuation = a.continuation.resolve(strict=True)
    if min(a.shards,a.workers,a.slots,a.states_per_segment) < 1 or a.slots > 8 or a.alternatives < 2 or a.start < 0:
        cli.error('Need positive settings, 1..8 slots and at least two alternative nodes')
    prepare()
    root=a.output.resolve()
    root.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=min(a.workers,a.shards)) as pool:
        futures=[pool.submit(shard, root, a.split, i, a.slots, a.states_per_segment, a.alternatives,
                             a.continuation, a.model_seed)
                 for i in range(a.start,a.start+a.shards)]
        for f in futures:
            f.result()


if __name__=='__main__':
    main()
