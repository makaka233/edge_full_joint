"""Summarize physically matched placement controls by demand and training seed."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median

import numpy as np


SEEDS = tuple(range(20261113, 20261118))


def read(path):
    return json.loads(path.read_bytes())




def legal_moves(packed, catalog):
    capacities = np.array([[r['available_ram'], r['available_ssd']] for r in catalog['nodes']])
    sizes = np.array([[r['ram'], r['ssd']] for r in catalog['stages']])
    matrix = np.unpackbits(np.frombuffer(bytes.fromhex(packed), np.uint8)).reshape(len(sizes),len(capacities)).astype(bool)
    equal_price = (capacities[:,None] == capacities[None,:]).all(2)
    same_count_price = matrix[:,:,None] & (~matrix[:,None,:]) & equal_price[None]
    room = capacities - matrix.T @ sizes
    resource_ok = (room[None,:,:] + 1e-10 >= sizes[:,None,:]).all(2)
    return dict(same_price_moves=int(same_count_price.sum()),
                feasible_same_price_moves=int((same_count_price & resource_ok[:,None,:]).sum()))


def summarize(root, cases, seeds, workers=None, closed_loop=None):
    catalog = read(Path(__file__).resolve().parents[2] / "configs/frozen/EXP114/resource_tables.json")
    rows = []
    metrics = {'mean_ms': ('task_penalized', 1000), 'p99_ms': ('p99', 1000), 'reward': ('reward', 1),
               'cost': ('total', 1), 'redeploy': ('redeploy', 1), 'severe': ('severe', 1), 'censored': ('censored', 1),
               'dropped': ('dropped', 1), 'terminal': ('terminal', 1)}
    for case in cases:
        for seed in seeds:
            folder = root / f'{seed}_{case}'
            reg, check = read(folder / 'registration.json'), read(folder / 'complete.json')
            if reg['model']['seed'] != seed or check['matched_periods'] != 168:
                raise ValueError(f'Incomplete full-horizon pair: {folder}')
            row = dict(seed=seed, case=case, gs=reg['model']['training_gs'], requests=check['requests'],
                       replicas=sum(reg['stage_counts']), moves=len(reg['moves']),
                       proxy_gain_ms=1000*sum(m['proxy_gain_seconds'] for m in reg['moves']))
            row.update(legal_moves(reg['original'], catalog))
            arm_results = {name: read(folder / (name + '.json')) for name in ('original', 'relocated')}
            original, relocated = arm_results['original'], arm_results['relocated']
            if original['external_step_hashes'] != relocated['external_step_hashes']:
                raise ValueError(f'Paired external arrival hashes differ: {folder}')
            for a, b in zip(original['periods'], relocated['periods'], strict=True):
                if (a['period'], a['requests']) != (b['period'], b['requests']):
                    raise ValueError(f'Paired period requests differ: {folder}')
                if any(abs(a[k] - b[k]) > 1e-10 for k in ('holding_cost', 'switch_cost')):
                    raise ValueError(f'Paired period costs differ: {folder}')
            for name, result in arm_results.items():
                values = result['metrics']
                for key, (field, scale) in metrics.items():
                    row[f'{name}_{key}'] = values[field] * scale
            for key in metrics:
                row[f'delta_{key}'] = row[f'relocated_{key}'] - row[f'original_{key}']
            rows.append(row)
    with (root / 'matched_placement_pairs.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    out = {}
    for case in cases:
        selected = [row for row in rows if row['case'] == case]
        keys = [f'{arm}_{key}' for arm in ('original', 'relocated', 'delta') for key in metrics]
        out[case] = {k: mean(row[k] for row in selected) for k in keys}
        out[case].update(feasible_move_range=[min(r['feasible_same_price_moves'] for r in selected),
                                              max(r['feasible_same_price_moves'] for r in selected)],
                         median_feasible_same_price_moves=median(r['feasible_same_price_moves'] for r in selected),
                         median_delta_ms=median(r['delta_mean_ms'] for r in selected),
                         mean_improved=sum(r['delta_mean_ms'] < 0 for r in selected),
                         reward_improved=sum(r['delta_reward'] > 0 for r in selected),
                         p99_improved=sum(r['delta_p99_ms'] < 0 for r in selected), seeds=len(selected))
    if workers:
        steps, groups = [], {}
        for seed in seeds:
            worker = workers / str(seed)
            steps.extend(json.loads(line) for line in (worker / 'online_deployment.jsonl').open())
            for path in sorted((worker / 'deployment_pairs').glob('*.jsonl')):
                for line in path.open():
                    for name, pair in json.loads(line)['pairs'].items():
                        groups.setdefault(name, []).append(pair)
        out['archived_training_pairs'] = dict(
            output_head_updates=len(steps), updates_at_0_30=sum(abs(r['max_latent_change']-.30)<1e-8 for r in steps),
            min_step_fraction=min(r['step_fraction'] for r in steps), max_step_fraction=max(r['step_fraction'] for r in steps),
            groups={name: dict(n=len(pairs), equal_stage_counts=sum(not any(p['replica_difference_by_stage']) for p in pairs),
                         median_changed_stages=median(sum(v!=0 for v in p['replica_difference_by_stage']) for p in pairs),
                         median_absolute_stage_count_change=median(sum(abs(v) for v in p['replica_difference_by_stage']) for p in pairs),
                         median_replacements=median(p['replacements_within_stage'] for p in pairs))
                    for name, pairs in groups.items()})
    if closed_loop:
        closed_rows = []
        for match in rows:
            seed, case = match['seed'], match['case']
            folder = closed_loop / f'{seed}_{case}'
            dynamic = read(folder / 'complete.json')
            dyn_reg = read(folder / 'registration.json')
            static_reg = read(root / f'{seed}_{case}' / 'registration.json')
            if (dyn_reg['ident']['hashes'] != static_reg['model']['hashes'] or
                    dyn_reg['case'] != static_reg['case'] or dyn_reg['original'] != static_reg['original'] or
                    dyn_reg['relocated'] != static_reg['relocated'] or dynamic['checked_period_hashes'] != 168):
                raise ValueError(f'Different model, demand, or bootstrap between controls: {folder}')
            item = dict(seed=seed, case=case, requests=match['requests'],
                        **{key: dynamic[key] for key in ('different_layout_periods', 'first_equal_active_period',
                                'last_different_active_period', 'different_t_actions_after_bootstrap')})
            for key, (field, scale) in metrics.items():
                a = dynamic['baseline'][field]*scale
                b = dynamic['relocated'][field]*scale
                item.update({f'original_{key}':a, f'relocated_{key}':b, f'delta_{key}':b-a})
            closed_rows.append(item)
        with (closed_loop / 'matched_closed_loop_pairs.csv').open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=tuple(closed_rows[0]))
            writer.writeheader()
            writer.writerows(closed_rows)
        out['closed_loop'] = {}
        for case in cases:
            selected = [r for r in closed_rows if r['case']==case]
            keys = [f'{arm}_{k}' for arm in ('original','relocated','delta') for k in metrics]
            out['closed_loop'][case] = {k:mean(r[k] for r in selected) for k in keys}
            out['closed_loop'][case].update(seeds=len(selected), mean_improved=sum(r['delta_mean_ms']<0 for r in selected),
                reward_improved=sum(r['delta_reward']>0 for r in selected), p99_improved=sum(r['delta_p99_ms']<0 for r in selected),
                mean_different_layout_periods=mean(r['different_layout_periods'] for r in selected),
                mean_different_t_actions=mean(r['different_t_actions_after_bootstrap'] for r in selected))
    (root / 'summary.json').write_text(json.dumps(out, indent=2, allow_nan=False)+'\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--cases', nargs='+', default=('A', 'B'))
    parser.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    parser.add_argument('--workers', type=Path, help='Optional original training worker directories')
    parser.add_argument('--closed-loop', type=Path, help='Matching first-placement-only joint intervention outputs')
    args = parser.parse_args()
    summarize(args.root, args.cases, args.seeds, args.workers, args.closed_loop)
