"""Learn timing's REDEPLOY-minus-KEEP gap from settled paired training rewards."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from edge_joint import matched_service as native
from edge_joint.adaptive_physics import footprint, switch_cost
from edge_joint.adaptive_storage import random_state, restore_random
from edge_joint.online_timing_calibration import HISTORY_SIZE
from edge_joint.paired_layout_timing import FEATURES, RIDGE, fit, install
from edge_joint.paired_runner import DEMAND_SEED
from scripts.exp115_train import make_case
from scripts.prepare_joint_inputs import prepare
from scripts.train_paired_joint import configure

TRAIN_CYCLES = (2, 3, 4)
HOLDOUT_CYCLE = 5


def apply(learner, path):
    """Install on this seed's online and target T, using normal optimizer-owned parameters."""
    spec = json.loads(Path(path).read_text())
    if spec['seed'] != learner.seed or spec['features'] != list(FEATURES):
        raise ValueError('Calibration seed or timing inputs differ')
    install(learner.t, spec['scales'], spec['coefficients'])


def matrix(packed):
    return np.unpackbits(np.frombuffer(bytes.fromhex(packed), np.uint8)).reshape(28, 32).astype(bool)


def geometry(env, demand, layout):
    cpu = env.w.nodes[:, 0]
    by_service = demand.sum(0)
    work = by_service[env.w.stage_service] * env.w.stages[:, 0]
    stage_load = work / (layout @ cpu)
    node_load = (work / layout.sum(1)) @ layout / cpu
    routes = env.w.path_seconds_per_mbit
    paths = [
        np.dot(demand[:, service], routes[:, layout[k]].min(1)) * env.w.stages[k, 1]
        / max(by_service[service], 1e-12)
        for k, service in enumerate(env.w.stage_service)
    ]
    stage = np.quantile(stage_load, [.5, .9, .99, 1.])
    node = [node_load.mean(), np.quantile(node_load, .9), node_load.max()]
    return np.log1p(np.r_[stage, node]), np.asarray(paths), np.log1p(layout.sum())


def example(env, demand, item, seed, cycle):
    old, proposed = matrix(item['old_matrix']), matrix(item['proposed_matrix'])
    arms = item['arms']
    for arm, name in zip(arms, ('old_matrix', 'proposed_matrix'), strict=True):
        if len(arm['rows']) != 2 or any(row['active_matrix'] != item[name] for row in arm['rows']):
            raise ValueError('Measured actions do not hold the intended layout for both windows')
    if [r['trace_sha256'] for r in arms[0]['rows']] != [r['trace_sha256'] for r in arms[1]['rows']]:
        raise ValueError('Paired training arms faced different requests')
    old_pressure, old_paths, old_count = geometry(env, demand, old)
    new_pressure, new_paths, new_count = geometry(env, demand, proposed)
    features = np.r_[old_pressure - new_pressure, np.mean(old_paths - new_paths), new_count - old_count]
    fees = env.cost['holding_weight'] * (footprint(env, old) - footprint(env, proposed))
    fees -= switch_cost(env, old, proposed) / 2
    measured_cost = [sum(r['holding_cost'] + r['switch_cost'] for r in arm['rows']) / 2 for arm in arms]
    if not np.isclose(fees, measured_cost[0] - measured_cost[1], rtol=1e-8, atol=1e-9):
        raise ValueError('Opening fees disagree with the training log')
    means = [np.mean([r['reward_raw'] for r in arm['rows']]) for arm in arms]
    return dict(seed=seed, cycle=cycle, period=item['period'], version=item['ds_version'],
                measured=means[1] - means[0], fee_gain=fees, features=features,
                collected_redeploy=item['probability'] > .5)


def source_rows(inputs, seeds, *, holdout=True):
    """Replay only exogenous training demand. No simulator-dispatch or test observations enter."""
    records = []
    identities = {seed: {} for seed in seeds}
    candidate = native.read('runs/results/EXP112/protocol.json')['candidate']
    cycles = (*TRAIN_CYCLES, HOLDOUT_CYCLE) if holdout else TRAIN_CYCLES
    for cycle in cycles:
        openings = {}
        for seed in seeds:
            path = inputs / str(seed) / f'pairs.{cycle}.jsonl'
            content = path.read_bytes()
            identities[seed][str(cycle)] = hashlib.sha256(content).hexdigest()
            items = [json.loads(line) for line in content.splitlines() if line.strip()]
            periods = [it['period'] for it in items]
            if len(set(periods)) != len(items) or not periods or min(periods) < 2:
                raise ValueError('Missing or duplicate same-period opening in training source')
            for item in items:
                openings.setdefault(item['period'], []).append((seed, item))
        env = native._world(make_case(DEMAND_SEED, 'T', cycle, 168), candidate)
        for period in range(1, max(openings) + 1):
            env.w.t = (period - 1) * 24
            if period in openings:
                demand = env.w.node_demand()
                records.extend(example(env, demand, item, seed, cycle) for seed, item in openings[period])
            if period < max(openings):
                env.w.advance()
    return records, identities


def initialize_history_for_continuation(agent, inputs, seed):
    """Recover the 63 physical rows underlying the already installed 1,712-GS timing fit."""
    rng = random_state()
    try:
        records, identities = source_rows(Path(inputs), [seed], holdout=False)
    finally:
        restore_random(rng)
    history = [dict(block=[r['cycle'], ((r['period'] - 1) // 8 + 1) * 8], period=r['period'],
                    features=r['features'].tolist(), measured=float(r['measured']), fee_gain=float(r['fee_gain']))
               for r in records]
    blocks = [(cycle, end) for cycle in TRAIN_CYCLES for end in range(8, 169, 8)]
    if len(history) != HISTORY_SIZE or [tuple(r['block']) for r in history] != blocks:
        raise ValueError('Starting T requires every registered paired block in cycles 2–4')
    scales, coefficients = fit(history)
    for net in (agent.online, agent.target):
        if not hasattr(net, 'paired_layout_scales'):
            raise ValueError('Install the measured timing calibration before restoring its fitting history')
        for tensor, values in ((net.paired_layout_scales, scales), (net.correction, coefficients)):
            current = tensor.detach().cpu().numpy()
            if not np.array_equal(current, values.astype(current.dtype)):
                raise ValueError('Installed T weights differ from the 63 historical original training pairs')
    recovered = dict(seen=len(history), rows=history)
    existing = getattr(agent, 'paired_fit_history', None)
    if existing is not None and existing != recovered:
        raise ValueError('Cannot replace an existing timing training history')
    agent.paired_fit_history = recovered
    return dict(seen=len(history), first_block=history[0]['block'], last_block=history[-1]['block'],
                training_pair_sha256=identities[seed])


def metrics(predictions):
    measured = np.asarray([r['measured'] for r in predictions])
    estimated = np.asarray([r['estimated'] for r in predictions])
    adopted = estimated > 0
    collected = np.asarray([r['collected_redeploy'] for r in predictions])
    return dict(n=len(predictions), mean_absolute_error=float(np.mean(np.abs(estimated - measured))),
                positive=int((measured > 0).sum()), accepts=int(adopted.sum()),
                true_positive=int((adopted & (measured > 0)).sum()),
                false_positive=int((adopted & (measured <= 0)).sum()),
                collected_accepts=int(collected.sum()), collected_true_positive=int((collected & (measured > 0)).sum()),
                collected_false_positive=int((collected & (measured <= 0)).sum()),
                raw_gain_above_keep=float(np.mean(adopted * measured)),
                collected_raw_gain_above_keep=float(np.mean(collected * measured)))


def main(args):
    prepare()
    args.output.mkdir(parents=True, exist_ok=True)
    configure(args.output)
    records, identities = source_rows(args.inputs, args.seeds, holdout=not args.skip_holdout)
    for seed in args.seeds:
        rows = [r for r in records if r['seed'] == seed]
        train = [r for r in rows if r['cycle'] in TRAIN_CYCLES]
        scales, coefficients = fit(train)
        predictions = []
        for row in rows:
            predicted = float((row['features'] / scales) @ coefficients + row['fee_gain'])
            predictions.append({k: v for k, v in row.items() if k != 'features'} |
                               dict(estimated=predicted, **dict(zip(FEATURES, row['features'], strict=True))))
        dest = args.output / str(seed)
        dest.mkdir()
        spec = dict(seed=seed, fit_cycles=TRAIN_CYCLES, raw_reward_windows=2,
                    features=FEATURES, scales=scales.tolist(), coefficients=coefficients.tolist(),
                    standardized_ridge=RIDGE, samples=len(train), training_pair_sha256={
                        str(k): identities[seed][str(k)] for k in TRAIN_CYCLES})
        (dest / 'calibration.json').write_text(json.dumps(spec, indent=2) + '\n')
        report = {'train': metrics([r for r in predictions if r['cycle'] in TRAIN_CYCLES])}
        if not args.skip_holdout:
            report['chronological_holdout'] = metrics([r for r in predictions if r['cycle'] == HOLDOUT_CYCLE])
            report['holdout_pair_sha256'] = identities[seed][str(HOLDOUT_CYCLE)]
        (dest / 'audit.json').write_text(json.dumps(report, indent=2) + '\n')
        with (dest / 'opening_predictions.csv').open('w', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=predictions[0])
            writer.writeheader()
            writer.writerows(predictions)
        print(seed, json.dumps(report), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--skip-holdout', action='store_true',
                        help='Fit the identical calibration using only completed training cycles 2–4')
    parser.add_argument('--seeds', type=int, nargs='+', default=list(range(20261113, 20261118)))
    main(parser.parse_args())
