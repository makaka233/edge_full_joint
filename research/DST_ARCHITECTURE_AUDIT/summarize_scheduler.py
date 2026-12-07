"""Summarize completed frozen scheduler interventions at the paired seed level."""
import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean


def read(path):
    return json.loads(path.read_bytes())


def write_csv(path, rows):
    if not rows:
        raise ValueError(f'No observations for {path.name}')
    with path.open('x', newline='', encoding='utf-8') as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def summarize(roots, output):
    pairs = []
    keys = set()
    for root in roots:
        for check in sorted(root.glob('*/*/checks.json')):
            folder = check.parent
            run = read(folder.parent / 'registration.json')
            arm, baseline = read(folder / 'metrics.json'), run['baseline']
            name = folder.name
            case = run['case_name']
            seed = run['identity']['seed']
            mode = 'closed' if run.get('closed_loop') else 'fixed'
            gs = run['identity']['training_gs']
            key = (gs, case, seed, mode, name)
            if key in keys:
                raise ValueError(f'Duplicate pair {key}')
            keys.add(key)
            chk = read(check)
            if chk['matched_windows'] != run['periods'] or arm['requests'] != baseline['requests']:
                raise ValueError('Incomplete trajectory')
            row = dict(gs=gs, case=case, seed=seed, control=mode, arm=name, windows=run['periods'],
                       requests=arm['requests'], request_sha256=chk['request_sha256'])
            for label, field, factor in [('mean_ms','task_penalized',1000.),('p99_ms','p99',1000.),
                                         ('reward','reward',1.),('cost','total',1.),('changes','changes',1.),
                                         ('period_mean_ms','period_mean_penalized',1000.)]:
                row['base_'+label] = baseline[field]*factor
                row[label] = arm[field]*factor
                row['delta_'+label] = row[label]-row['base_'+label]
            for label in ('severe','censored','dropped','terminal'):
                row['base_'+label] = baseline[label]
                row[label] = arm[label]
            pairs.append(row)
    groups = defaultdict(list)
    for row in pairs:
        groups[(row['gs'],row['case'],row['control'],row['arm'])].append(row)
    means = []
    for (gs,case,mode,arm), rows in sorted(groups.items()):
        aggregate = dict(gs=gs, case=case, control=mode, arm=arm, seeds=len(rows),
                         faster_seeds=sum(r['delta_mean_ms'] < -1e-8 for r in rows),
                         min_delta_ms=min(r['delta_mean_ms'] for r in rows),
                         max_delta_ms=max(r['delta_mean_ms'] for r in rows))
        for field in rows[0]:
            if field.startswith(('delta_', 'base_')) or field in ('mean_ms','p99_ms','cost','reward','changes','period_mean_ms'):
                aggregate[field] = mean(r[field] for r in rows)
        for field in ('severe','censored','dropped','terminal'):
            aggregate['sum_'+field] = sum(r[field] for r in rows)
        means.append(aggregate)
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output/'scheduler_paired.csv',pairs)
    write_csv(output/'scheduler_means.csv',means)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--roots', type=Path, nargs='+', required=True)
    cli.add_argument('--output', type=Path, required=True)
    options = cli.parse_args()
    summarize(options.roots,options.output)
