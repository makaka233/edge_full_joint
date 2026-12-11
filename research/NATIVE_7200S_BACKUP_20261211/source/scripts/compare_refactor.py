"""Read-only behavioral comparison for the checkpoint/accounting extraction.

Only inspect trusted local checkpoints. This tool does not restore a simulator,
change manifests, or authorize cross-version training. Actual resume continues
to require exact code identity in training_checkpoint.load_cp.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

from compare_resume import (
    StateComparison, checked_manifest, digest, optimizer_bindings, run,
)

SOURCE = Path(__file__).resolve().parents[1]
ADDED_SOURCES = {'training_checkpoint.py', 'training_records.py'}


def complete_run(folder, seed):
    summary = json.loads((folder / f'seed{seed}_summary.json').read_text())
    steps = summary['gs']
    if (summary['status'] != 'DONE' or summary['seed'] != seed
            or type(steps) is not int or steps < 1):
        raise AssertionError('Not a nonempty completed run of the expected seed')
    ledgers = {}
    for kind in ('raw', 'engineering'):
        with (folder / f'seed{seed}_{kind}.csv').open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        if [int(row['gs']) for row in rows] != list(range(steps)):
            raise AssertionError(f'{kind}: empty, missing, duplicate or unordered GS ledger')
        ledgers[kind] = rows
    raw = ledgers['raw']
    if any(row['reward_source'] != 'FULL_PHYSICAL_ARRIVAL_PERIOD'
           or int(row['arrived']) != int(row['completed']) + int(row['timed_out']) for row in raw):
        raise AssertionError('Unsettled or wrong-source reward ledger')
    if (sum(int(row['arrived']) for row in raw) != summary['requests']
            or sum(int(row['timed_out']) for row in raw) != summary['timeouts']
            or sum(int(row['arrivals']) for row in ledgers['engineering']) != summary['requests']
            or [float(row['reward_raw']) for row in raw] != summary['raw_rewards']
            or [float(row['e2e_penalized_ms']) for row in raw] != summary['e2e_ms']
            or summary['final_physical_seconds'] != steps * 7200 + 1.50001
            or summary['final_physics_verify']['code'] != 0):
        raise AssertionError('Summary disagrees with ledger or terminal physical clock')
    return summary


def check_identity_change(old, new):
    if set(new) - set(old) != ADDED_SOURCES or set(old) - set(new):
        raise AssertionError('Unexpected source identity additions/removals')
    changed = {name for name in old if old[name] != new[name]}
    if changed != {'run_formal.py'}:
        raise AssertionError(f'Unexpected existing source changes: {sorted(changed)}')
    # Check actual current source bytes, not merely the two saved manifests.
    for name, expected in new.items():
        if name.endswith(('.dll', '.so')):
            continue  # Binary identity is equal in both intact manifests.
        path = SOURCE / name if '/' in name or name == 'deployment_resources.py' or name == 'physical_inputs.json' else SOURCE / 'accelerated' / name
        if digest(path) != expected:
            raise AssertionError(f'Candidate source differs from its checkpoint: {name}')
    return dict(changed=sorted(changed), added=sorted(ADDED_SOURCES),
                all_other_saved_source_and_binary_hashes_equal=True)


def compare(baseline, candidate, seed=13):
    sys.path[:0] = [str(SOURCE / 'accelerated'), str(SOURCE)]
    import torch

    baseline, candidate = Path(baseline), Path(candidate)
    summaries = [complete_run(p, seed) for p in (baseline, candidate)]
    receipt = dict(csv=run(baseline, candidate, seed), checkpoints={})
    roots = [p / f'seed{seed}_checkpoints' for p in (baseline, candidate)]
    names = [sorted(p.name for p in root.glob('gs[0-9][0-9][0-9][0-9][0-9]')) for root in roots]
    if not names[0] or names[0] != names[1]:
        raise AssertionError('Checkpoint periods differ or are empty')
    if any(int(names[i][-1][2:]) != summaries[i]['gs'] for i in (0, 1)):
        raise AssertionError('Last checkpoint does not reach the completed horizon')
    for name in names[0]:
        left, right = [root / name for root in roots]
        old, new = checked_manifest(left), checked_manifest(right)
        period = int(name[2:])
        for manifest, summary in zip((old, new), summaries):
            if (manifest['next_period'] != period or manifest['seed'] != seed
                    or manifest['total_periods'] != summary['gs']
                    or manifest['physical_time'] != period * 7200):
                raise AssertionError('Checkpoint directory, manifest and physical clock disagree')
        changes = check_identity_change(old['code_sha256'], new['code_sha256'])
        a, b = json.loads(json.dumps(old)), json.loads(json.dumps(new))
        for item in (a, b):
            item.pop('code_sha256')
            item['files'].pop('learner.pt')
        if a != b or a['seed'] != seed or a['physical_verify']['code'] != 0:
            raise AssertionError('Physical state or non-source manifest metadata differs')
        states = [torch.load(p / 'learner.pt', map_location='cpu', weights_only=False)
                  for p in (left, right)]
        if any(state['next_period'] != period for state in states):
            raise AssertionError('Saved learner period differs from physical checkpoint')
        bindings = [optimizer_bindings(s) for s in states]
        cmp = StateComparison()
        cmp.equal(*states)
        if bindings[0] != bindings[1]:
            raise AssertionError('Optimizer bindings differ')
        receipt['checkpoints'][name] = dict(
            identity_changes=changes, physical_bin_exact=True,
            physical_sha256=a['files']['physical.bin'],
            restored_learning_values_exact=True, compared_nodes=dict(cmp.counts),
            optimizer_bindings=bindings[0], excluded_machine_fields=cmp.excluded,
        )
    exact_files = {}
    for suffix in ('initial_layout.npy', 'final_layout.npy', 'userplan.json'):
        filename = f'seed{seed}_{suffix}'
        hashes = [digest(p / filename) for p in (baseline, candidate)]
        if hashes[0] != hashes[1]:
            raise AssertionError(f'{filename} differs')
        exact_files[filename] = hashes[0]
    receipt['exact_files'] = exact_files
    excluded = ('runtime_s', 'peak_rss_kib')
    for summary in summaries:
        for key in excluded:
            summary.pop(key)
    StateComparison().equal(*summaries, path='summary')
    evaluations = [torch.load(p / f'seed{seed}_evaluation.pt', map_location='cpu', weights_only=False)
                   for p in (baseline, candidate)]
    StateComparison().equal(*evaluations, path='evaluation')
    receipt.update(status='PASS', summary_equal_except=list(excluded),
                   evaluation_weights_exact=True, physical_GS_executed=0,
                   scope='Read-only behavior comparison; not permission to resume old state with new code')
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('--seed', type=int, default=13)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        result = compare(args.baseline, args.candidate, args.seed)
    except (AssertionError, ValueError, TypeError, KeyError, OSError) as error:
        result = dict(status='FAIL', error=f'{type(error).__name__}: {error}')
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps(result, indent=2))
    return 0 if result['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
