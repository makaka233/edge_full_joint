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


def summarize_initial_layouts(evaluations, output):
    """Compare the independently generated matrices before any state can diverge."""
    import numpy as np
    def initial(directory):
        with (directory/'periods.jsonl').open() as stream:
            row = json.loads(stream.readline())
        if row['period'] != 1 or row['action'] != 'BOOTSTRAP':
            raise ValueError(f'Expected autonomous initial installation in {directory}')
        matrix = np.unpackbits(np.frombuffer(bytes.fromhex(row['active_matrix']), dtype=np.uint8))
        matrix = matrix.reshape(28, 32).astype(bool)
        if matrix.sum(1).tolist() != row['active_replicas']:
            raise ValueError(f'Stage counts disagree with the active matrix in {directory}')
        return matrix
    results = []
    for evaluation in evaluations:
        for baseline in sorted(evaluation.glob('*/*/baseline/metrics.json')):
            case = baseline.parent.parent
            old = initial(baseline.parent)
            for arm in ('D', 'DT'):
                if not (case/arm/'metrics.json').is_file():
                    continue
                new = initial(case/arm)
                added, removed = (new & ~old).sum(1), (old & ~new).sum(1)
                results.append(dict(seed=int(case.parent.name), case=case.name, arm=arm,
                    old=int(old.sum()), new=int(new.sum()), adds=int(added.sum()),
                    removals=int(removed.sum()), within_stage_node_replacements=int(np.minimum(added,removed).sum()),
                    absolute_stage_count_delta=int(np.abs(added-removed).sum()),
                    growing_stages=int((added>removed).sum()), shrinking_stages=int((added<removed).sum())))
    if results:
        write_csv(output/'autonomous_first_layouts.csv', results)


def plot_raw_training(output, records):
    """Each drawn segment connects the two windows from one physical branch."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    seeds = sorted({r['seed'] for r in records})
    style = {'keep': '#282331', 'plus': '#077f78', 'minus': '#ba5529'}
    fig, axes = plt.subplots(len(seeds), 1, sharex=True, sharey=True, squeeze=False,
                             figsize=(13, 1.65*len(seeds)+1.15), layout='constrained')
    for seed, ax in zip(seeds, axes[:, 0], strict=True):
        contexts = [r for r in records if r['seed'] == seed]
        for index, context in enumerate(contexts, 1):
            arms = [('keep', context['keep'])]
            arms.extend((side, pair[side]) for pair in context['pairs'].values()
                        for side in ('plus', 'minus'))
            for slot, (side, arm) in enumerate(arms):
                x = index + .8*((slot+.5)/len(arms)-.5)
                ax.plot((x-.018, x+.018), [r['reward_raw'] for r in arm['rows']],
                        color=style[side], linewidth=.85, marker='.', markersize=3)
        ax.grid(axis='y', alpha=.18)
        ax.set_ylabel(f'{seed}\nRaw reward')
        ax.spines[['top', 'right']].set_visible(False)
    axes[-1, 0].set_xticks(range(1, len(contexts)+1))
    axes[-1, 0].set_xlabel('Independent training opening, in collection order')
    legend = [Line2D([], [], color=style[k], marker='.', linewidth=1,
                     label=label) for k, label in
              [('keep', 'KEEP'), ('plus', 'Positive perturbation'), ('minus', 'Negative perturbation')]]
    axes[0, 0].legend(handles=legend, loc='lower right', frameon=False, ncol=3, fontsize=8)
    fig.suptitle('Deployment training: original reward in each two-window physical branch')
    fig.savefig(output/'raw_deployment_training_reward.png', dpi=160)
    plt.close(fig)


def summarize(root, output):
    experiments = sorted(root.glob('*/complete.json'))
    if not experiments:
        raise ValueError('No completed deployment training runs')
    raw, prefixes, pairs, updates, plot_records = [], [], [], [], []
    case_arrivals = {}
    for experiment in experiments:
        receipt = json.loads(experiment.read_bytes())
        seed = receipt['seed']
        records = [json.loads(line) for line in (experiment.parent/'raw_physical_pairs.jsonl').read_bytes().splitlines()]
        if len(records) != receipt['updates'] * receipt['contexts_per_update']:
            raise ValueError(f'Incomplete physical comparisons for seed {seed}')
        for x in records:
            flow = [(r['period'], r['trace_sha256'], r['requests'])
                    for r in (*x['factual_prefix'], *x['keep']['rows'])]
            case_id = x['case']['id']
            if case_arrivals.setdefault(case_id, flow) != flow:
                raise ValueError(f'Training demand diverged between seeds in {case_id}')
            plot_records.append(dict(seed=seed, keep=x['keep'], pairs=x['pairs']))
            common = {'seed': seed, 'update': x['update']+1, 'sample': x['sample'],
                      'case': x['case']['id'], 'opening_period': x['period']}
            for j, r in enumerate(x['factual_prefix']):
                prefixes.append({**common, **r, 'settlement_continuation': (
                    x['prefix_last_cohort_settled_under'] if j == len(x['factual_prefix'])-1
                    else 'factual')})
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
                            'median_absolute_directional_derivative': median(abs(d) for d in delta),
                            'positive_directional_derivatives': sum(d > 0 for d in delta),
                            'median_absolute_stage_count_changes': median(x['absolute_stage_count_changes'] for x in rows),
                            'median_within_stage_node_replacements': median(x['within_stage_node_replacements'] for x in rows)})
    output.mkdir(parents=True, exist_ok=True)
    for name, items in [('raw_training_windows.csv', raw), ('factual_prefixes.csv', prefixes),
                        ('physical_pairs.csv', pairs),
                        ('actor_updates.csv', updates), ('training_direction_summary.csv', summary)]:
        write_csv(output/name, items)
    plot_raw_training(output, plot_records)
    return len(raw), len(pairs), len(updates)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--evaluation', type=Path, nargs='*', default=[],
                        help='Also compare initial baseline and learned D matrices under each autonomous evaluation root')
    args = parser.parse_args()
    print(summarize(args.root, args.output))
    summarize_initial_layouts(args.evaluation, args.output)
