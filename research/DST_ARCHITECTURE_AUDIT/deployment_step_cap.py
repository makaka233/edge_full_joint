"""Compare two output limits on the very same physical-gradient Adam proposal."""
import argparse
from contextlib import nullcontext
from dataclasses import replace
import json
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import numpy as np
import torch

from edge_joint import matched_service as native
from edge_joint.joint_report import physical_evaluation
from edge_joint.paired_runner import DEMAND_SEED
from research.DST_5040 import deployment_improvement as improvement
from research.DST_5040.deployment_improvement import ONLINE_PERIODS, update_heads
from scripts import exp088_run as timing
from scripts.exp115_train import make_case
from scripts.joint_compare_frozen import file_hash, load_policy, request_records, save
from scripts.prepare_joint_inputs import prepare
from scripts.train_paired_joint import configure


SEEDS = (20261113, 20261114, 20261115)
CAPS = (0., .30, .60)
EVAL_SEED = 20270127
EVAL_INDEX = 14
PERIODS = 8


def evaluate(learner, case, candidate, output, periods):
    def progress(tick):
        if periods > PERIODS and (tick % 32 == 0 or tick == periods):
            print(learner.seed, output.name, tick, flush=True)
    result = physical_evaluation(learner, case, candidate, periods=periods, include_ledger=True,
                                 on_period=progress)
    records = list(request_records(result))
    identity = native.c.r.fp([[r['id'], r['user'], r['arrival'], r['service'], r['access']]
                              for r in records])
    metrics = result['metrics']
    delays = np.asarray([r['penalized_e2e_seconds'] for r in records])
    if delays.size != metrics['requests'] or not np.allclose(
            (delays.mean(), np.quantile(delays, .99)), (metrics['task_penalized'], metrics['p99']),
            atol=1e-12, rtol=0):
        raise ValueError('Holdout request accounting disagrees with physical metrics')
    fields = ('period', 'action', 'active_matrix', 'candidate_matrix', 'holding_cost',
              'switch_cost', 'reward_raw', 'requests', 'e2e_penalized', 'censored', 'drops')
    rows = [{k: row[k] for k in fields} for row in result['rows']]
    flows = {'periods':result['external_step_hashes'], 'requests':identity}
    save(output, dict(rows=rows, metrics=metrics, flow=flows))
    return flows, rows, metrics


def reuse_training_rows(folder):
    rows = [json.loads(line) for line in (folder / 'training_pairs.jsonl').read_bytes().splitlines()]
    @torch.no_grad()
    def collect(learner, case, spec, opening, iteration, sample, log):
        row = rows[sample]
        if (row['case'] != case or row['period'] != opening or row['update'] != iteration
                or row['sample'] != sample or row['policy'] != learner.hashes()['D']):
            raise ValueError('Screening pairs do not match this training opening')
        model = (replace(learner.cfg, freeze_ds=True), learner.d, learner.s, learner.gate)
        env = native._world(case, spec)
        sim, ctx = None, timing.context()
        for tick in range(1, opening):
            prepared = timing.observation(env, sim, ctx, tick, case, model)
            action = 1 if tick == 1 else learner.t.act([*prepared['x'], (169-tick)/167], 0.)[0]
            sim, observed, _ = timing.step(env, sim, ctx, tick, case, model, prepared, action)
            if any(observed[k] != row['factual_prefix'][tick - 1][k]
                   for k in ('active_matrix', 'action', 'trace_sha256')):
                raise ValueError('Replayed training prefix diverged')
        timing.observation(env, sim, ctx, opening, case, model)
        features = learner.d.features(env).detach().clone()
        latent = learner.d.mean_from_features(features)
        if latent.tolist() != row['mean']:
            raise ValueError('The pre-update latent does not exactly match screening')
        gradient = torch.zeros_like(latent)
        for pair in row['pairs'].values():
            derivative = (pair['plus']['reward'] - pair['minus']['reward']) / (2 * row['sigma'])
            if derivative != pair['directional_derivative']:
                raise ValueError('Saved training outcomes do not reproduce the derivative')
            gradient += derivative * torch.tensor(pair['direction'], dtype=latent.dtype)
        print(json.dumps({'sample':sample,'case':case['id'],'mean_reproduced':True,
                          'reused_training_pairs':str(folder / 'training_pairs.jsonl')}), file=log)
        return features, gradient
    return collect


def contexts_for(iteration):
    return [(j, make_case(DEMAND_SEED, 'DS', 20_000 + 2*iteration+j, 8), opening)
            for j, opening in enumerate((2,6))]


def one_update(checkpoint, folder, candidate, training, evaluation, iteration, seed, *,
               expected_gs=2048, caps=CAPS, periods=PERIODS, screen_folder=None, expected_sha=None):
    folder.mkdir()
    spec = dict(kind='checkpoint', path=str(checkpoint.resolve()), sha256=file_hash(checkpoint))
    if expected_sha is not None and spec['sha256'] != expected_sha:
        raise ValueError('Unexpected checkpoint checksum')
    learner, source = load_policy(spec)
    if (source['training_gs'], source['seed']) != (expected_gs, seed):
        raise ValueError('Unexpected starting policy')
    first_cycle = learner.paired_d_first_cycle
    calls = learner.paired_d_updates
    next_iteration = len(ONLINE_PERIODS) * first_cycle + calls
    cycle, slot = divmod(next_iteration, len(ONLINE_PERIODS))
    if slot or expected_gs - learner.steps != cycle * 168:
        raise ValueError('Expected an end-of-cycle snapshot with complete registered updates')
    if iteration is not None and iteration != next_iteration:
        raise ValueError('Unexpected production auxiliary update index')
    iteration = next_iteration
    training = contexts_for(iteration) if training is None else training
    reference = None
    if screen_folder is not None:
        reference = json.loads((screen_folder/'result.json').read_bytes())
        if reference['checkpoint_sha256'] != spec['sha256']:
            raise ValueError('Confirmation and screening checkpoints differ')
    optimizer = learner.paired_d_optimizer
    parameters = optimizer.param_groups[0]['params']
    initial_weights = [p.detach().clone() for p in parameters]
    proposal = []
    def capture(optim, args, kwargs):
        proposal.extend(p.detach().clone() for p in optim.param_groups[0]['params'])
    # The hook captures the proposal AFTER native gradient clipping/Adam, just
    # BEFORE native update_heads interpolates toward the original head tensors.
    with (folder / 'training_pairs.jsonl').open('x', encoding='utf-8') as trace:
        reuse = patch.object(improvement, 'collect', reuse_training_rows(screen_folder)) if screen_folder else nullcontext()
        with optimizer.register_step_post_hook(capture), reuse:
            update = update_heads(learner, candidate, training, iteration, trace, optimizer)
    if len(proposal) != len(parameters):
        raise RuntimeError('Expected one gradient proposal')
    learner.paired_d_updates = calls + 1
    if any(int(entry['step']) != learner.paired_d_updates for entry in optimizer.state.values()):
        raise RuntimeError('Diagnostic optimizer bookkeeping disagrees with Adam')
    raw_change = update['max_latent_change'] / update['step_fraction']
    native_d = learner.hashes()['D']
    base_hashes = source['hashes']
    prior_flow = None
    observations = {}
    for cap in caps:
        fraction = min(1., cap / max(raw_change, 1e-12))
        with torch.no_grad():
            for param, before, after in zip(parameters, initial_weights, proposal, strict=True):
                param.copy_(before + fraction * (after - before))
        actual = learner.hashes()
        if (any(actual[k] != base_hashes[k] for k in base_hashes if k != 'D')
                or cap == 0. and actual['D'] != base_hashes['D']
                or cap == .30 and actual['D'] != native_d):
            raise ValueError('Head interpolation diverged from the reference implementation')
        tag = f'{cap:.2f}'
        if reference is not None and reference['arms'][tag]['d_hash'] != actual['D']:
            raise ValueError('Confirmation uses different D weights than screening')
        flows, rows, metrics = evaluate(learner, evaluation, candidate, folder / f'holdout_{tag}.json', periods)
        if prior_flow is not None and prior_flow != flows:
            raise ValueError('Different exogenous arrivals')
        prior_flow = flows
        observations[tag] = dict(fraction=fraction, max_latent_change=raw_change*fraction,
            d_hash=actual['D'], reward=metrics['reward'], mean_ms=1000*metrics['task_penalized'],
            p99_ms=1000*metrics['p99'], total_cost=metrics['total'], censored=metrics['censored'],
            dropped=metrics['dropped'], severe=metrics['severe'], terminal=metrics['terminal'],
            requests=metrics['requests'], changes=metrics['changes'],
            active_matrices=[r['active_matrix'] for r in rows],
            candidate_matrices=[r['candidate_matrix'] for r in rows])
    ref, test = observations['0.30'], observations['0.60']
    delta = {k: test[k]-ref[k] for k in ('reward', 'mean_ms', 'p99_ms', 'total_cost')}
    delta['windows_with_different_layout'] = sum(a != b for a,b in zip(
        ref['active_matrices'], test['active_matrices'], strict=True))
    delta['windows_with_different_candidate'] = sum(a != b for a,b in zip(
        ref['candidate_matrices'], test['candidate_matrices'], strict=True))
    if source['counts'] != learner.counts() or file_hash(checkpoint) != spec['sha256']:
        raise RuntimeError('Factual counters or checkpoint changed')
    report = dict(seed=seed, starting_gs=expected_gs, cycle=cycle, next_production_period=ONLINE_PERIODS[slot],
                  iteration=iteration, previous_paired_updates=calls, first_paired_cycle=first_cycle,
                  context_ids=[c[1]['id'] for c in training], checkpoint_sha256=spec['sha256'],
                  initial_d=base_hashes['D'], native_step=update, unclipped_latent_change=raw_change,
                  flow=prior_flow, arms=observations, delta_060_minus_030=delta)
    save(folder/'result.json',report)
    print(seed, json.dumps(delta), flush=True)
    return report


def run(args):
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    prepare()
    configure(root)
    candidate = native.read('runs/results/EXP112/protocol.json')['candidate']
    iteration = 12
    training = contexts_for(iteration)
    evaluation = make_case(EVAL_SEED, 'test', EVAL_INDEX, h=168)
    save(root/'registration.json', dict(training_gs=2048, model_seeds=SEEDS, caps=CAPS,
        iteration=iteration, contexts=training, evaluation=evaluation, periods=PERIODS,
        final_tail_seconds=8, extra_native_updates=1, closed_loop=True))
    reports = []
    for seed in SEEDS:
        checkpoint = args.workers / str(seed) / 'last.pt'
        reports.append(one_update(checkpoint, root/str(seed), candidate, training, evaluation, iteration, seed))
    if any(r['flow'] != reports[0]['flow'] for r in reports):
        raise ValueError('Unequal holdout demand across seeds')
    keys = ('reward','mean_ms','p99_ms','total_cost')
    save(root/'summary.json',dict(seeds=SEEDS, evaluation=evaluation['id'], requests_per_seed=reports[0]['arms']['0.30']['requests'],
         means={f'{cap:.2f}':{k:mean(r['arms'][f'{cap:.2f}'][k] for r in reports) for k in keys} for cap in CAPS},
         paired_deltas={s['seed']:s['delta_060_minus_030'] for s in reports},
         mean_paired_delta={k:mean(r['delta_060_minus_030'][k] for r in reports) for k in keys}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=Path, required=True, help='resume-S learn/workers/paired directory')
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args())
