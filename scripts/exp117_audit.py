"""Read-only diagnostics of the EXP115 and paired comparison evidence."""
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path('runs/results')
OUT = ROOT / 'EXP117'


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def summary(values):
    return dict(zip(('min', 'median', 'p90', 'max'), np.quantile(values, (0, .5, .9, 1)).tolist()))


def historical(seed):
    comparison = ROOT / 'comparison_evaluation'
    baseline = comparison / 'eight_scenarios/jobs'
    proposed = baseline / f'baseline.proposed.{seed}'
    deterministic = baseline / f'baseline.deterministic.{seed}'
    static = comparison / f'static_placement/jobs/seed{seed}'
    p, d, s = [read(x / 'summary.json') for x in (proposed, deterministic, static)]
    assert p['request_identity'] == d['request_identity'] == s['request_identity']
    job = ROOT / f'EXP115/multi/seed{seed}'
    with (proposed / 'prefix' / f'baseline.proposed.{seed}.jsonl').open(encoding='utf8') as stream:
        prefix = [json.loads(line) for line in stream]
    scales = read(job / 'sealed_scales.json')
    multipliers = [10 * scales['P0'] / (scales['C0'] * x['requests']) for x in p['rows']]
    gaps, proxy, by_stage, by_load = [], [], Counter(), Counter()
    demand_median = np.median([x['requests'] for x in p['rows']])
    with gzip.open(proposed / 'decisions.jsonl.gz', 'rt', encoding='utf8') as stream:
        for line in stream:
            x = json.loads(line)
            stage = x['stage']; window = min(int(x['time'] // 24), 167)
            pressure = 'high' if p['rows'][window]['requests'] > demand_median else 'low'
            by_stage[stage, 'all'] += 1; by_load[pressure, 'all'] += 1
            if x['node'] != x['estimated_best']:
                q = dict(x['legal_Q']); gaps.append(q[x['node']] - q[x['estimated_best']])
                proxy.append(x['chosen_estimate'] - x['minimum_estimate'])
                by_stage[stage, 'different'] += 1; by_load[pressure, 'different'] += 1
    ds = [read(x) for x in sorted((job / 'compact').glob('DS.*.json'))]
    assert len(ds) == 672
    d_rows = [r for z in ds for r in z['rows']]
    rows = p['rows']
    nodes = np.asarray(prefix[0]['previous_scored']['node_capacities'])
    def resources(z):
        replicas, used, cpu_coverage = [], [], []
        for row in z['rows']:
            matrix = np.unpackbits(np.frombuffer(bytes.fromhex(row['active_matrix']), dtype=np.uint8)).reshape(28, 32)
            replicas.append(matrix.sum())
            used.append(len(row['dispatch_stage_node']) / replicas[-1])
            cpu_coverage.append(np.min(matrix @ nodes))
        return dict(replicas_mean=float(np.mean(replicas)), selected_fraction_per_window=summary(used),
                    min_stage_cpu_coverage=summary(cpu_coverage),
                    ram_ssd_mean=np.asarray([r['ram_ssd_used'] for r in z['rows']]).mean(axis=0).tolist())
    # Valid as comparisons of realized step credit, not as alternate actions at the same state.
    realized_legacy = np.asarray([-(r['holding_cost'] + r['switch_cost']) / scales['C0'] - r['penalized_delay_sum'] / scales['P0'] for r in rows])
    realized_raw = np.asarray([r['reward_raw'] for r in rows])
    sign = np.sign(np.diff(realized_raw)) * np.sign(np.diff(realized_legacy))
    return dict(seed=seed, request_identity=p['request_identity'], model_sha256=p['source_sha256'],
                metrics={k: z['metrics'] for k, z in zip(('proposed', 'deterministic', 'static'), (p, d, s))},
                wall_seconds=p['seconds'], scheduler=dict(decisions=sum(by_stage[i, 'all'] for i in range(28)),
                    disagree=len(gaps), gap=summary(gaps), proxy_seconds=summary(proxy),
                    by_load={k: [by_load[k, 'different'], by_load[k, 'all']] for k in ('low', 'high')},
                    by_stage=[[i, by_stage[i, 'different'], by_stage[i, 'all']] for i in range(28)]),
                deployment=dict(proposed=resources(p), static=resources(s),
                    training_anchor_changed_bits=summary([x['changes']['d_anchor_changed_bits'] for x in ds]),
                    training_value_mae=summary([x['changes']['d_value_mae'] for x in ds]),
                    training_fallback=sum(x['coverage_fallback'] for x in d_rows)),
                timing=dict(scales={k: scales[k] for k in ('C0', 'P0', 'A0')}, requests=summary([r['requests'] for r in rows]),
                    relative_delay_vs_cost_multiplier=summary(multipliers),
                    realized_adjacent_credit_reversals=int((sign < 0).sum()), realized_adjacent_comparisons=len(sign),
                    q_redeploy_minus_keep=summary([r['q_centered'][1] - r['q_centered'][0] for r in rows[1:]])),
                training=dict(completion=read(job / 'completion.json')['counts'],
                    s_replay_size=summary([r['s_boundary']['replay_size'] for r in d_rows]),
                    s_target_change=summary([x['changes']['s_target_change'] for x in ds])))


if __name__ == '__main__':
    from edge_joint.runtime import write
    write(OUT / 'historical_diagnostics.json', [historical(seed) for seed in (20261113, 20261117)])
