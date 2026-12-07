"""Construct and physically run legal placements under a full-episode monetary cap."""
import argparse
from contextlib import ExitStack, nullcontext
import gzip
import hashlib
import json
import struct
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from edge_joint import matched_service as native
from edge_joint.adaptive_physics import capacity_ok, footprint, switch_cost
from edge_joint.adaptive_training import matrix_hex
from research.DST_ARCHITECTURE_AUDIT.physical_floor import decode_matrix
from research.DST_ARCHITECTURE_AUDIT.scheduler_control import AUDIT_CASES, run_episode, scheduler_override
from .dispatch_forecast import forecast_scheduler
from scripts import exp088_run as physics, exp115_parallel, exp115_train
from scripts.joint_compare_frozen import save
from scripts.prepare_joint_inputs import prepare


def delay_scenarios(world, scenarios):
    """Current topology and independently generated background load, with one unloaded scenario."""
    rng = np.random.default_rng(619231)
    compute = world.stages[:, 0, None] / world.nodes[None, :, 0]
    transfer = world.stages[:, 1, None, None] * world.path_seconds_per_mbit[None]
    factors = 1 + rng.binomial(1, .31, (scenarios, world.c.n)) * rng.uniform(.25, 1.75, (scenarios, world.c.n))
    factors[0] = 1.
    return compute[:, None, None, :] * factors[None, :, None, :] + transfer[:, None]


def deletion_losses(chain, matrix, steps, weights):
    """Exact scenario-averaged chain delay increase for every individual host removal."""
    count = steps.shape[1]
    nodes = matrix.shape[1]
    suffix = np.zeros((count, nodes))
    tails = {}
    for stage in reversed(chain):
        tails[stage] = suffix
        cost = steps[stage] + suffix[:, None, :]
        suffix = np.min(np.where(matrix[stage][None, None, :], cost, np.inf), axis=2)
    target = float(np.mean(suffix @ weights))
    losses = np.full((len(chain), nodes), np.inf)
    prefix = steps[chain[0]]
    for j, stage in enumerate(chain):
        if j:
            allowed = matrix[chain[j - 1]]
            prefix = np.min(prefix[:, :, allowed, None] + steps[stage][:, None, allowed, :], axis=2)
        if matrix[stage].sum() < 2:
            continue
        through = np.where(matrix[stage][None, None, :], prefix + tails[stage][:, None, :], np.inf)
        order = through.argmin(axis=2)
        first_two = np.partition(through, 1, axis=2)[:, :, :2]
        diff = (first_two[:, :, 1] - first_two[:, :, 0]) * weights[None, :] / count
        losses[j, matrix[stage]] = np.bincount(order.ravel(), weights=diff.ravel(), minlength=nodes)[matrix[stage]]
    return losses, target


def soft_deletion_losses(chain, matrix, kernels, weights, temperature):
    """Removal losses under a soft minimum over all feasible complete service routes.

    kernels[k, s, i, j] equals exp(-step_latency/temperature). Removing one placement
    removes precisely those paths through that node at that stage. Forward/backward
    products evaluate the total weights of both removed and surviving paths.
    """
    suffixes = {}
    suffix = np.ones((kernels.shape[1], matrix.shape[1]))
    for stage in reversed(chain):
        suffixes[stage] = suffix
        suffix = (kernels[stage] * (suffix * matrix[stage])[:, None, :]).sum(axis=2)
    if not (suffix > 0).all():
        raise ArithmeticError("Temperature underflow, or no complete service path")
    score = float(np.mean((-temperature*np.log(suffix)) @ weights))
    losses = np.full((len(chain), matrix.shape[1]), np.inf)
    prefix = kernels[chain[0]]
    for j, stage in enumerate(chain):
        if j:
            prefix = (prefix * matrix[chain[j-1]]) @ kernels[stage]
        if matrix[stage].sum() <= 1:
            continue
        mass = prefix * suffixes[stage][:, None, :] * matrix[stage]
        others = np.zeros_like(mass)
        others[:, :, 1:] += np.cumsum(mass[:, :, :-1], axis=2)
        others[:, :, :-1] += np.cumsum(mass[:, :, :0:-1], axis=2)[:, :, ::-1]
        if not (others > 0).all():
            raise ArithmeticError("At least one host removal leaves zero numeric route mass")
        regret = temperature * np.log1p(mass / others)
        losses[j, matrix[stage]] = (regret*weights[None,:,None]).sum(axis=1).mean(axis=0)[matrix[stage]]
    return losses, score


def make_layouts(env, caps=(6., 10.5, 13.5), scenarios=12, temperature=0.):
    """Greedy chain-sensitive removals, followed by real resource and price checks."""
    caps = sorted(set(caps), reverse=True)
    if scenarios < 1 or any(not np.isfinite(c) or c <= 0 for c in caps):
        raise ValueError("Require positive capacity and price limits")
    steps = delay_scenarios(env.w, scenarios)
    kernels = np.exp(-steps/temperature) if temperature > 0 else None
    demand = env.w.node_demand()
    # Mix current relative demand with uniform support to serve quieter regions and services later.
    weights = np.full(demand.shape, 1. / demand.size)
    if demand.sum() > 0:
        weights = .65 * demand / demand.sum() + .35 / demand.size
    stages, nodes = env.K, env.N
    mat = np.ones((stages, nodes), dtype=bool)
    size = env.spec
    available = env.capacity
    norm = env.cost['resource_normalizer'] / nodes
    episode_rate = 168 * env.cost['holding_weight'] + env.cost['switch_weight']
    item_fee = (size[:, None, :] / available[None, :, :]).sum(axis=2) * norm * episode_rate
    losses = np.ones((stages, nodes))
    scores = {}
    chains = env.c.services
    service_of = {stage: service for service, chain in enumerate(chains) for stage in chain}
    if sorted(service_of) != list(range(stages)) or sum(map(len, chains)) != stages:
        raise ValueError("Expected 28 distinct, covered chain stages")
    def update(service):
        chain = chains[service]
        if kernels is None:
            lv, scores[service] = deletion_losses(chain, mat, steps, weights[:, service])
        else:
            lv, scores[service] = soft_deletion_losses(chain, mat, kernels, weights[:, service], temperature)
        losses[chain] = lv
    for s in range(len(chains)):
        update(s)
    found = {}
    while len(found) < len(caps) + 1:
        usage = mat.T @ size
        excess = np.maximum(usage - available, 0.)
        if excess.max() < 1e-8:
            actual_fee = (mat * item_fee).sum()
            for name, limit in [('capacity', np.inf), *[(f'cap{c:g}', c) for c in caps]]:
                if actual_fee <= limit + 1e-10 and name not in found:
                    found[name] = (mat.copy(), dict(replicas=int(mat.sum()), fee=float(actual_fee),
                        ram_max=float((usage/available)[:, 0].max()), ssd_max=float((usage/available)[:, 1].max()),
                        proxy_ms=1000*sum(scores.values())))
            if len(found) == len(caps) + 1:
                break
            relief = item_fee
        else:
            relief = (np.minimum(size[:, None, :], excess[None]) / available[None]).sum(axis=2)
        eligible = mat & (relief > 1e-12) & np.isfinite(losses)
        if not eligible.any():
            raise ValueError("Greedy deletion found no feasible covered layout within the requested cap")
        # Remove the least contributed latency per unit of freed price or constrained resource.
        priority = np.full_like(losses, np.inf)
        np.divide(losses + 1e-15, relief, where=eligible, out=priority)
        k, n = np.unravel_index(np.argmin(priority), mat.shape)
        mat[k, n] = False
        update(service_of[k])
    for matrix, record in found.values():
        fee = 168 * env.cost['holding_weight'] * footprint(env, matrix) + switch_cost(env, np.zeros_like(matrix), matrix)
        if not (matrix.any(1).all() and capacity_ok(matrix, size, available) and abs(record['fee'] - fee) < 1e-8):
            raise AssertionError("Final placement fails native resource or monetary accounting")
    return found


def case_spec(label):
    return exp115_train.make_case(AUDIT_CASES[label][0], 'test', AUDIT_CASES[label][1], h=168)


def run(args):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    prepare()
    dest = args.output.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    native.ROOT = dest / 'private'
    native.install('multi')
    exp115_parallel.plan_guard = lambda _: nullcontext()
    case = case_spec(args.case)
    candidate = native.read('runs/results/EXP112/protocol.json')['candidate']
    env = native.world(case, candidate)
    env.w.t = 0
    if not 1 <= args.periods <= 168:
        raise ValueError('Expected an evaluation horizon from 1 to 168')
    catalog = native.read('runs/results/EXP114/resource_tables.json')
    np.testing.assert_allclose(env.w.nodes[:, 0], [node['original_cpu'] for node in catalog['nodes']], rtol=0, atol=1e-12)
    np.testing.assert_allclose(env.w.stages[:, 0], [stage['original_cpu'] for stage in catalog['stages']], rtol=0, atol=1e-12)
    if args.softness_ms < 0:
        raise ValueError("Expected nonnegative soft-minimum temperature")
    if args.ideal_layout:
        external = json.loads(args.ideal_layout.read_bytes())
        layout = decode_matrix(external['matrix'], (env.K,env.N))
        fee = 168 * env.cost['holding_weight'] * footprint(env, layout) + switch_cost(env, np.zeros_like(layout), layout)
        if (external['case'] != case or not layout.any(1).all() or not capacity_ok(layout,env.spec,env.capacity)
                or int(layout.sum()) != external['replicas'] or abs(fee-external['price']) > 1e-7):
            raise ValueError('The supplied layout, case, or monetary accounting does not match its certificate')
        designs = {'ideal': (layout, dict(replicas=int(layout.sum()),fee=fee))}
    else:
        designs = make_layouts(env, scenarios=args.scenarios, temperature=args.softness_ms/1000.)
    save(dest/'designs.json', dict(case=case, scenarios=args.scenarios, softness_ms=args.softness_ms, matrices={label: dict(**r, hex=matrix_hex(m)) for label,(m,r) in designs.items()}))
    ref = json.loads((args.reference/'flows.json').read_bytes()) if args.reference else None
    if ref and args.periods < 168:
        digest = hashlib.sha256()
        pack = struct.Struct('<QQIIdI').pack
        with gzip.open(args.reference/'requests.jsonl.gz', 'rt') as stream:
            for line in stream:
                row = json.loads(line)
                if row['period'] <= args.periods:
                    digest.update(pack(row['id'], row['user'], row['access'], row['service'], row['arrival'], row['period']))
        ref = dict(external_step_hashes=ref['external_step_hashes'][:args.periods], request_identity_sha256=digest.hexdigest())
    learner = native.Learners(20261113)
    for name in args.arms:
        design, scheduler = name.split('_')
        layout = designs[design][0]
        with ExitStack() as patches:
            patches.enter_context(patch.object(physics, 'decode_placement', lambda *_: SimpleNamespace(matrix=layout)))
            patches.enter_context(patch.object(learner.d, 'forward', lambda e: torch.zeros(8 + 3*e.K)))
            patches.enter_context(patch.object(learner.t, 'act', lambda *_: (0,)))
            if scheduler in ('self','social','priced','priced2'):
                strength = {'priced': 1., 'priced2': 2.}.get(scheduler, 0.)
                patches.enter_context(forecast_scheduler(learner, scheduler != 'self', strength))
            else:
                patches.enter_context(scheduler_override(learner, scheduler))
            run_episode(dest/name, learner, case, candidate, args.periods)
        actual = json.loads((dest/name/'metrics.json').read_bytes())
        flows = json.loads((dest/name/'flows.json').read_bytes())
        if ref is None:
            ref = flows
        if flows != ref or len(flows['external_step_hashes']) != args.periods:
            raise AssertionError("External per-period hashes or request identities differ")
        initial_fee = switch_cost(env, np.zeros_like(layout), layout)
        realized_fee = initial_fee + args.periods*env.cost['holding_weight']*footprint(env, layout)
        if abs(actual['total'] - realized_fee) > 1e-7 or actual['changes'] or actual['keep'] != args.periods - 1:
            raise AssertionError("Installed-layout fees or timing differ from design")
        print(name, actual['requests'], actual['task_penalized']*1000, actual['p99']*1000, actual['total'], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case', choices=tuple(AUDIT_CASES), required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--reference', type=Path, help='Native 168-window demand evaluation with flows.json')
    p.add_argument('--ideal-layout', type=Path, help='Replay a layout with a certified full-episode monetary price')
    p.add_argument('--softness-ms', type=float, default=0., help='Include alternative routes with a soft-minimum temperature in ms')
    p.add_argument('--periods', type=int, default=168, help='A short diagnostic retains the true 8 s settlement tail')
    p.add_argument('--scenarios', type=int, default=12)
    p.add_argument('--arms', nargs='+', default=['cap13.5_mectf', 'cap10.5_mectf', 'capacity_mectf', 'cap13.5_chain'])
    run(p.parse_args())
