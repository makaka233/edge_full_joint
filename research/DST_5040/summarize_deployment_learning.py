"""Summarize every measured raw reward and perturbation in the D-only updates."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(root, output):
    experiments = sorted(root.glob('*/complete.json'))
    if not experiments:
        raise ValueError('No completed deployment training runs')
    raw, pairs, updates = [], [], []
    for experiment in experiments:
        receipt = json.loads(experiment.read_bytes())
        seed = receipt['seed']
        records = [json.loads(line) for line in (experiment.parent/'raw_physical_pairs.jsonl').read_bytes().splitlines()]
        if len(records) != receipt['updates'] * receipt['contexts_per_update']:
            raise ValueError(f'Incomplete physical comparisons for seed {seed}')
        for x in records:
            common = {'seed': seed, 'update': x['update']+1, 'sample': x['sample'],
                      'case': x['case']['id'], 'opening_period': x['period']}
            arms = [('reference', 'keep', x['keep'])]
            for group, z in x['pairs'].items():
                arms.extend((group, side, z[side]) for side in ('plus', 'minus'))
                pairs.append({**common, 'group': group, 'replicas_plus': z['plus']['replicas'],
                              'replicas_minus': z['minus']['replicas'],
                              'within_stage_node_replacements': z['replacements_within_stage'],
                              'absolute_stage_count_changes': sum(abs(v) for v in z['replica_difference_by_stage']),
                              'plus_minus_keep_reward': z['plus_minus_keep'],
                              'minus_minus_keep_reward': z['minus_minus_keep'],
                              'directional_derivative': z['directional_derivative']})
            for group, side, arm in arms:
                for i, r in enumerate(arm['rows']):
                    raw.append({**common, 'group': group, 'side': side, 'window': r['period'],
                                'raw_reward': r['reward_raw'], 'requests': r['requests'],
                                'mean_penalized_e2e_ms': r['e2e_penalized']*1000,
                                'window_p99_ms': r['p99']*1000, 'holding': r['holding_cost'],
                                'switching': r['switch_cost'], 'replicas': arm['replicas'],
                                'censored': r['censored'], 'dropped': r['drops'],
                                'backlog_out': r['backlog_out'], 'trace_sha256': r['trace_sha256'],
                                'terminal_backlog_at_end_of_arm': (arm['terminal_backlog']
                                                                    if i == len(arm['rows'])-1 else '')})
        for u in receipt['gradients']:
            updates.append({'seed': seed, 'update': u['update']+1, 'head_gradient_norm': u['head_gradient_norm'],
                            'step_fraction': u['step_fraction'], 'max_latent_change': u['max_latent_change'],
                            'mean_global_redundancy_gradient': mean(u['global_redundancy_gradient']),
                            'D_sha256': u['policy']})
    summary = []
    for seed in sorted({x['seed'] for x in pairs}):
        for group in dict.fromkeys(x['group'] for x in pairs):
            rows = [x for x in pairs if x['seed'] == seed and x['group'] == group]
            delta = [x['directional_derivative'] for x in rows]
            summary.append({'seed': seed, 'group': group, 'contexts': len(rows),
                            'mean_directional_derivative': mean(delta),
                            'positive_directional_derivatives': sum(d > 0 for d in delta),
                            'median_absolute_stage_count_changes': median(x['absolute_stage_count_changes'] for x in rows),
                            'median_within_stage_node_replacements': median(x['within_stage_node_replacements'] for x in rows)})
    output.mkdir(parents=True, exist_ok=True)
    for name, items in [('raw_training_windows.csv', raw), ('physical_pairs.csv', pairs),
                        ('actor_updates.csv', updates), ('training_direction_summary.csv', summary)]:
        write_csv(output/name, items)
    return len(raw), len(pairs), len(updates)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(summarize(args.root, args.output))
