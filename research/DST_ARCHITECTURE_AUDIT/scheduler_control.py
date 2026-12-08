"""Replay a joint policy's decisions for D and T and intervene only on dispatch."""
import argparse
from contextlib import contextmanager, nullcontext
import gc
import gzip
import hashlib
import json
from pathlib import Path
import struct
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from edge_joint import matched_service as native
from edge_joint.joint_report import physical_evaluation
from edge_s.agent import resource_advantage
from edge_d._engine.edge_rl.agents import SchedulingAgent as OriginalS
from research.DST_5040.evaluate_policy_ablation import CASES, PERIOD_FIELDS
from research.DST_ARCHITECTURE_AUDIT.chain_dispatch import ChainContinuation
from research.DST_ARCHITECTURE_AUDIT.placement_control import release_training_replay
from research.DST_ARCHITECTURE_AUDIT.mectf import CurrentWork, choose_node
from scripts import exp088_run as physics, exp115_parallel, exp115_train
from scripts.joint_compare_frozen import dumps, file_hash, load_policy, request_records, save
from scripts.prepare_joint_inputs import prepare

AUDIT_CASES = {**CASES, "new12": (20270123, 12), "new13": (20270125, 13)}


def read(path):
    return json.loads(path.read_bytes())


@contextmanager
def fixed_decisions(rows, learner):
    """Replay original candidate and command sequence. Physical queues remain live."""
    matrices = [np.unpackbits(np.frombuffer(bytes.fromhex(row['candidate_matrix']), dtype=np.uint8))
                .reshape(28, 32).astype(bool) for row in rows]
    commands = [row['action'] for row in rows]
    if commands[0] != 'BOOTSTRAP' or not set(commands[1:]) <= {'KEEP', 'REDEPLOY'}:
        raise ValueError('Invalid command sequence')
    candidates = iter(matrices)
    subsequent = iter(commands[1:])
    with patch.object(physics, 'decode_placement',
                      side_effect=lambda *_: SimpleNamespace(matrix=next(candidates))), \
         patch.object(learner.t, 'act', side_effect=lambda *_: (int(next(subsequent) == 'REDEPLOY'),)):
        yield
    if any(next(stream, None) is not None for stream in (candidates, subsequent)):
        raise ValueError('Incomplete command replay')


@contextmanager
def scheduler_override(learner, arm):
    if arm == 'learned':
        yield
        return
    if arm in ('prior', 'quarter'):
        if not learner.s.resource_q_prior or learner.s.features != 24:
            raise ValueError('Expected native 24-feature resource-Q scheduler')
        def score(x, target=False):
            prior = resource_advantage(x, learner.s.config.latency_ref_seconds)
            if arm == 'prior':
                return prior
            return prior + .25 * OriginalS.team_q(learner.s, x, target)
        with patch.object(learner.s, 'team_q', score):
            yield
        return

    # Identical pure selector to the historical deterministic benchmark (f6ff0bd4).
    # The simulator supplies only resource state available at the dispatch event.
    current = []
    continuation = ChainContinuation() if arm.startswith("chain") else None
    if arm == "chain_learned" and not learner.s.resource_q_prior:
        raise ValueError("The checkpoint must use the native additive resource prior")
    class ObservedSimulator(physics.ForkableMeasuredSimulator):
        def ready(self, request, previous=None):
            current.append((self, request))
            try:
                return super().ready(request, previous)
            finally:
                current.pop()

    def make_scheduler(rng, epsilon=0.):
        if epsilon != 0:
            raise ValueError('Frozen dispatch requires greedy evaluation')
        def select(obs, mask):
            sim, request = current[-1]
            stage = sim.c.services[request.arrival.service][request.index]
            if not np.array_equal(mask, sim.deployment[stage]):
                raise ValueError('Physical mask mismatch')
            state = CurrentWork(tuple(r.capacity for r in sim.cpu),
                                tuple(r.outstanding() for r in sim.cpu),
                                tuple(sim.inflight_cpu), tuple(r.capacity for r in sim.wired),
                                tuple(r.outstanding() for r in sim.wired),
                                sim.w.routes[request.source],
                                float(sim.w.stages[stage, 0]), float(sim.w.stages[stage, 1]))
            if continuation is None:
                node = choose_node(state, mask)
            else:
                scored = continuation.scores(state, mask, sim, request)
                if arm == "chain":
                    node = min(scored, key=lambda item: (item[1], item[0]))[0]
                else:
                    # Native learned Q, replacing only its fixed additive resource term.
                    # The legal-node centering constant cancels in greedy selection.
                    with torch.no_grad():
                        x = torch.as_tensor(obs[None], device=learner.s.device)
                        q = OriginalS.team_q(learner.s, x)[0].cpu().numpy()
                    ref = learner.s.config.latency_ref_seconds
                    node = max(scored, key=lambda item: (q[item[0]] - np.log1p(item[1] / ref), -item[0]))[0]
            learner.s.actions += 1
            return node
        return select
    with patch.object(physics, 'ForkableMeasuredSimulator', ObservedSimulator), \
         patch.object(learner.s, 'scheduler', make_scheduler):
        yield


def run_episode(folder, learner, case, candidate, periods, *, allow_training_demand=False):
    folder.mkdir(parents=True, exist_ok=False)
    with (folder / 'periods.jsonl').open('x', encoding='utf-8') as stream:
        def record(row):
            stream.write(dumps({key: row[key] for key in PERIOD_FIELDS}) + '\n')
        result = physical_evaluation(learner, case, candidate, periods=periods, on_settled=record,
                                     include_ledger=True, allow_training_demand=allow_training_demand)
    digest = hashlib.sha256()
    payload = struct.Struct('<QQIIdI')
    delays = []
    with gzip.open(folder / 'requests.jsonl.gz', 'xt', encoding='utf-8', compresslevel=2) as stream:
        for row in request_records(result):
            digest.update(payload.pack(row['id'], row['user'], row['access'], row['service'],
                                       row['arrival'], row['period']))
            delays.append(row['penalized_e2e_seconds'])
            stream.write(dumps(row) + '\n')
    values = result['metrics']
    if len(delays) != values['requests'] or not np.allclose(
            [np.mean(delays), np.quantile(delays, .99)], [values['task_penalized'], values['p99']],
            atol=1e-12, rtol=0):
        raise ValueError('Request statistics did not reconcile')
    save(folder / 'flows.json', dict(request_identity_sha256=digest.hexdigest(),
                                      external_step_hashes=result['external_step_hashes']))
    save(folder / 'metrics.json', values)


def period_rows(folder):
    return [json.loads(line) for line in (folder / 'periods.jsonl').read_bytes().splitlines()]


def run(args):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    prepare()
    args.output.mkdir(parents=True, exist_ok=False)
    native.ROOT = args.output / 'private'
    native.install('multi')
    exp115_parallel.plan_guard = lambda seed: nullcontext()
    checkpoint = dict(kind='checkpoint', path=str(args.checkpoint.resolve(strict=True)),
                      sha256=file_hash(args.checkpoint))
    learner, identity = load_policy(checkpoint)
    release_training_replay(learner, identity)
    case = exp115_train.make_case(AUDIT_CASES[args.case][0], 'test', AUDIT_CASES[args.case][1], h=168)
    candidate = native.read('runs/results/EXP112/protocol.json')['candidate']
    baseline = args.reference or (args.output / 'joint')
    if args.reference:
        if (baseline / 'registration.json').is_file():
            old = read(baseline / 'registration.json')
            same_policy = old['active_hashes'] == identity['hashes'] and old['policy'] == 'joint'
        else:
            old = read(baseline.parent / 'registration.json')
            same_policy = (baseline.name == 'joint' and
                           old['identity']['hashes'] == identity['hashes'])
        if not same_policy or old['case'] != case or old['checkpoint']['sha256'] != checkpoint['sha256']:
            raise ValueError('Reference belongs to another case, checkpoint or policy')
    else:
        run_episode(baseline, learner, case, candidate, args.periods)
        save(baseline / 'registration.json', dict(seed=identity['seed'], case_name=args.case, case=case,
             checkpoint=checkpoint, training_gs=identity['training_gs'], original_hashes=identity['hashes'],
             active_hashes=identity['hashes'], training=False, policy='joint', arm='baseline',
             periods=args.periods))
    rows = period_rows(baseline)
    if len(rows) != args.periods:
        raise ValueError('Reference horizon differs from requested horizon')
    baseline_metrics = read(baseline / 'metrics.json')
    baseline_flows = read(baseline / 'flows.json')
    save(args.output / 'registration.json', dict(checkpoint=checkpoint, identity=identity,
         case=case, case_name=args.case, periods=args.periods, arms=args.arms,
         reference=str(baseline.resolve()), closed_loop=args.closed_loop, baseline=baseline_metrics))
    for arm in args.arms:
        gc.collect()
        folder = args.output / arm
        decisions = nullcontext() if args.closed_loop else fixed_decisions(rows, learner)
        with decisions, scheduler_override(learner, arm):
            run_episode(folder, learner, case, candidate, args.periods)
        replay = period_rows(folder)
        if read(folder / 'flows.json') != baseline_flows or len(replay) != len(rows):
            raise ValueError('Demand identities differ')
        for left, right in zip(rows, replay, strict=True):
            fields = ('period', 'requests') if args.closed_loop else (
                'period', 'action', 'requests', 'active_matrix', 'candidate_matrix', 'holding_cost', 'switch_cost')
            for key in fields:
                if left[key] != right[key]:
                    raise ValueError(f'Replay diverged at period {left["period"]} in {key}')
        metrics = read(folder / 'metrics.json')
        if arm == 'learned':
            for key in ('task_penalized','p99','reward','total','severe','censored','dropped','terminal'):
                if not np.isclose(metrics[key], baseline_metrics[key], atol=1e-10, rtol=0):
                    raise ValueError(f'Control did not replicate baseline field {key}')
        save(folder / 'checks.json', dict(matched_windows=len(rows), requests=metrics['requests'],
             request_sha256=baseline_flows['request_identity_sha256'], identical_deployment_required=not args.closed_loop, total_cost=metrics['total'],
             weights_frozen=True))
        print(learner.seed, args.case, arm, metrics['task_penalized']*1000, flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--checkpoint', type=Path, required=True)
    cli.add_argument('--case', choices=AUDIT_CASES, required=True)
    cli.add_argument('--output', required=True, type=Path)
    cli.add_argument('--reference', type=Path, help='Native evaluate_policy_ablation output for this exact policy and demand')
    cli.add_argument('--closed-loop', action='store_true', help='Let D and T respond to the modified scheduler')
    cli.add_argument('--periods', type=int, choices=range(1, 169), default=168, metavar='1..168')
    cli.add_argument('--arms', choices=['mectf', 'prior', 'learned', 'chain', 'chain_learned', 'quarter'], nargs='+', default=['mectf'])
    run(cli.parse_args())
