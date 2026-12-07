"""Paired initial placement test with identical per-stage replica counts and costs.

Run as a module from the project root, once per checkpoint and demand case.
Both physical arms bootstrap the chosen layout and hold it for the full horizon.
"""
import argparse
from contextlib import nullcontext
from dataclasses import replace
import gc
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from edge_joint import matched_service as native
from edge_joint.adaptive_training import matrix_hex
from edge_joint.joint_report import physical_evaluation
from research.DST_5040.evaluate_policy_ablation import CASES
from scripts import exp088_run as physics, exp115_parallel, exp115_train
from scripts.joint_compare_frozen import file_hash, load_policy, save
from scripts.prepare_joint_inputs import prepare


def optimistic_chain_time(layout, chain, steps):
    # Dynamic programming over physical host choices for a single request. Each
    # starting access node is evaluated separately. No competing requests/queues.
    suffix = np.zeros(layout.shape[1])
    for stage in reversed(chain):
        hosts = np.flatnonzero(layout[stage])
        suffix = (steps[stage][:, hosts] + suffix[hosts]).min(axis=1)
    return suffix


def relocate(env, original, move_limit):
    layout = original.copy()
    world = env.w
    resources, capacity = env.spec, env.capacity
    equal_capacity = np.all(capacity[:, None, :] == capacity[None, :, :], axis=-1)
    demand = world.node_demand()
    weights = demand / demand.sum()
    # Last-stage completion is the system endpoint. The one-time wireless
    # ingress time is placement-independent and cancels from each pair.
    steps = (world.stages[:, 1, None, None] * world.path_seconds_per_mbit[None, :, :]
             + world.stages[:, 0, None, None] / world.nodes[None, None, :, 0])
    moves = []
    for _ in range(move_limit):
        available = capacity - layout.T @ resources
        best_gain = 1e-12
        chosen = None
        for service, chain in enumerate(env.c.services):
            before = optimistic_chain_time(layout, chain, steps)
            for stage in chain:
                room = (available >= resources[stage] - 1e-10).all(axis=1)
                targets = ~layout[stage] & room
                for source in np.flatnonzero(layout[stage]):
                    for dest in np.flatnonzero(equal_capacity[source] & targets):
                        layout[stage, [source, dest]] = (False, True)
                        after = optimistic_chain_time(layout, chain, steps)
                        layout[stage, [source, dest]] = (True, False)
                        gain = (before - after) @ weights[:, service]
                        if gain > best_gain:
                            best_gain = gain
                            chosen = (stage, int(source), int(dest))
        if chosen is None:
            break
        stage, source, dest = chosen
        layout[stage, [source, dest]] = (False, True)
        moves.append(dict(stage=stage, source=source, dest=dest, proxy_gain_seconds=best_gain))
    if not np.array_equal(original.sum(1), layout.sum(1)) or np.any(layout.T @ resources > capacity + 1e-8):
        raise AssertionError('Stage counts or node resource constraints changed')
    return layout, moves


def release_training_replay(learner, identity):
    # Frozen dispatch never samples training replay. Preserve and verify all
    # decision networks while avoiding copies of 25,000 training transitions.
    learner.sreplay.data.clear()
    learner.sreplay.position = 0
    learner.sreplay.rebuild_successors()
    if learner.hashes() != identity['hashes']:
        raise ValueError('Releasing training replay changed a policy network')
    gc.collect()


def run(args):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    prepare()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=args.resume)
    native.ROOT = root / 'private'
    native.install('multi')
    exp115_parallel.plan_guard = lambda seed: nullcontext()
    checkpoint = args.checkpoint.resolve(strict=True)
    learner, identity = load_policy(dict(kind='checkpoint', path=str(checkpoint), sha256=file_hash(checkpoint)))
    release_training_replay(learner, identity)
    if (identity['seed'], identity['training_gs']) != (args.expected_seed, args.expected_gs):
        raise ValueError('Unexpected model identity or training budget')
    seed, index = CASES[args.case]
    case = exp115_train.make_case(seed, 'test', index, h=168)
    candidate = native.read('runs/results/EXP112/protocol.json')['candidate']
    env = native.world(case, candidate)
    model = (replace(learner.cfg, freeze_ds=True), learner.d, learner.s, learner.gate)
    original = physics.observation(env, None, physics.context(), 1, case, model)['candidate'].copy()
    moved, moves = relocate(env, original, args.moves)
    reference = json.loads(args.flow_reference.read_bytes())['external_step_hashes'] if args.flow_reference else None
    registration = dict(model=identity, checkpoint_sha256=file_hash(checkpoint),
         case=case, move_limit=args.moves, stage_counts=original.sum(1).tolist(),
         original=matrix_hex(original), relocated=matrix_hex(moved), moves=moves, periods=args.periods)
    reg_file = root / 'registration.json'
    if args.resume and reg_file.exists():
        if json.loads(reg_file.read_bytes()) != registration:
            raise ValueError('Cannot resume a different placement experiment')
    else:
        save(reg_file, registration)
    metrics, flows = {}, {}
    for name, matrix in [('original', original), ('relocated', moved)]:
        arm_path = root / f'{name}.json'
        if args.resume and arm_path.exists():
            saved = json.loads(arm_path.read_bytes())
            if len(saved['periods']) != args.periods or (reference is not None and
                    saved['external_step_hashes'] != reference[:args.periods]):
                raise ValueError('Incomplete saved arm or different arrivals')
            metrics[name], flows[name] = saved['metrics'], saved['external_step_hashes']
            continue
        with patch.object(physics, 'decode_placement', return_value=SimpleNamespace(matrix=matrix)):
            def report(period):
                if period % 42 == 0:
                    print(f'{name} completed {period}/{args.periods} periods', flush=True)

            result = physical_evaluation(learner, case, candidate, periods=args.periods, policy='keep', on_period=report)
        rows = result['rows']
        if not result['complete_episode'] or len(rows) != args.periods:
            raise AssertionError('Incomplete evaluation')
        for index, row in enumerate(rows):
            if row['active_matrix'] != matrix_hex(matrix) or row['action'] != ('KEEP' if index else 'BOOTSTRAP'):
                raise AssertionError('Incorrect physical layout or timing')
        flows[name] = result['external_step_hashes']
        if reference is not None and flows[name] != reference[:args.periods]:
            raise AssertionError('Traffic differs from the independently archived arrivals')
        metrics[name] = result['metrics']
        save(root / f'{name}.json', dict(metrics=metrics[name], external_step_hashes=flows[name],
             periods=[{k: row[k] for k in ('period', 'requests', 'censored', 'drops', 'backlog_out',
                      'reward_raw', 'holding_cost', 'switch_cost', 'e2e_penalized')} for row in rows]))
        print(name, round(1000*metrics[name]['task_penalized'], 3), flush=True)
        del result, rows
    if flows['original'] != flows['relocated']:
        raise AssertionError('Unmatched physical arrivals')
    for key in ('requests', 'holding', 'initial', 'switch', 'total'):
        if not np.isclose(metrics['original'][key], metrics['relocated'][key], rtol=0, atol=1e-9):
            raise AssertionError(f'Unequal paired {key}')
    receipt = dict(matched_periods=args.periods, external_reference=reference is not None,
                   requests=metrics['original']['requests'], physically_checked_cost=metrics['original']['total'])
    complete_path = root / 'complete.json'
    if args.resume and complete_path.exists():
        if json.loads(complete_path.read_bytes()) != receipt:
            raise ValueError('Existing completion receipt differs from the verified arms')
    else:
        save(complete_path, receipt)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--expected-seed', type=int, required=True)
    parser.add_argument('--expected-gs', type=int, required=True)
    parser.add_argument('--case', choices=CASES, required=True)
    parser.add_argument('--moves', type=int, default=8)
    parser.add_argument('--periods', type=int, choices=range(1,169), default=168)
    parser.add_argument('--resume', action='store_true', help='Continue an incomplete matched run after checking registration')
    parser.add_argument('--flow-reference', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args())
