"""Read-only comparison across the reviewed package-path migration.

Only trusted locally generated checkpoints may be supplied. The explicit class
map is solely for inspection: training restore never uses it, never rewrites an
old manifest, and continues to reject a different source identity.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import pickle
from pathlib import Path
import types

from simulation.native.configuration import SOURCE_FILES, CONTRACT
from simulation.native.paths import PROJECT
from .compare_resume import StateComparison, checked_manifest, complete_run, digest, optimizer_bindings, run


# Both earlier module layouts are recognized only for offline comparison.
CLASS_MAP = {
    (source, name): (target, name)
    for source, target, names in (
        ('formal_agents', 'agents.scheduling.policy', ('DuelingS24', 'RealStageS24')),
        ('formal_agents', 'agents.deployment.policy', ('DirectMatrix39',)),
        ('formal_agents', 'agents.timing.policy', ('Timing74', 'DecisionCredit')),
        ('strict_agents', 'agents.scheduling.policy', ('StrictS',)),
        ('strict_agents', 'agents.timing.policy', ('DSample', 'StrictP8')),
        ('formal_demand', 'simulation.demand', ('FormalDemand', 'Arrival')),
        ('formal_userplan', 'simulation.demand', ('UserPlan',)),
        ('edge_s.native7200', 'agents.scheduling.policy', ('DuelingS24', 'RealStageS24', 'StrictS')),
        ('edge_d.native7200', 'agents.deployment.policy', ('DirectMatrix39',)),
        ('edge_joint.native7200.timing', 'agents.timing.policy', ('Timing74', 'DecisionCredit', 'DSample', 'StrictP8')),
        ('edge_joint.native7200.formal_demand', 'simulation.demand', ('FormalDemand', 'Arrival')),
        ('edge_joint.native7200.formal_userplan', 'simulation.demand', ('UserPlan',)),
        ('edge_joint.native7200.training_records', 'agents.scheduling.replay', ('replay_from_storage',)),
    )
    for name in names
}


def check_source_migration(old, new):
    # Pin all 29 source/config identities recorded by 1ed2beb9. The current
    # YAML inputs have no byte-equivalent legacy file. Never rewrite an old
    # receipt to claim they did. Native C++ files must match across both trees.
    if 'configs/native7200/contract.json' in old:
        sources = {k: v for k, v in old.items() if not k.startswith('artifacts/')}
        body = json.dumps(sources, sort_keys=True, separators=(',', ':')).encode()
        if hashlib.sha256(body).hexdigest() != '4b6bbc9a7e3f71a3e945a79030ed9e3c5b28a2014e7e79ef72c751330a59c75d':
            raise AssertionError('Unknown pre-restructure source identity')
        prefix = 'edge_joint/native7200/native/'
    else:
        # Inputs formerly shared byte-for-byte by the flat and packaged runners.
        legacy = {
            'physical_inputs.json': 'd2c47de258064b8ea39c9360d9a371bc35739b692a17e209cd1efa3baeb34802',
            'configs/exp112_lifecycle.json': 'cb4b3845b79e3c68393e256a771425faad899c171b86000cb6043946fad0602e',
            'configs/exp086_long_demand.json': 'b5d64df3acd0fd2a04d6d552a55722e97995502e82f5cd57912bc48b6f017fbe',
            'deployment_resources.py': '469a3fd0751ea9566581a667b73af2a494aac5bda25215fe27b7d440c23a4bbe',
        }
        if any(old[k] != v for k, v in legacy.items()):
            raise AssertionError('Unknown legacy deployment or input identity')
        prefix = ''
    for name in ('native_exact.cpp', 'native_api.cpp', 'scenario.hpp'):
        if old[prefix + name] != new['simulation/native/' + name]:
            raise AssertionError(f'Frozen native source differs: {name}')


class InspectionUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        target = CLASS_MAP.get((module, name))
        if target:
            return getattr(importlib.import_module(target[0]), target[1])
        if module in {key[0] for key in CLASS_MAP}:
            raise pickle.UnpicklingError(f'Unregistered legacy class: {module}.{name}')
        return super().find_class(module, name)


def load_trusted_old(path):
    import torch
    inspection = types.ModuleType('native7200_inspection_only_pickle')
    inspection.Unpickler = InspectionUnpickler
    inspection.load = pickle.load
    inspection.loads = pickle.loads
    return torch.load(path, map_location='cpu', pickle_module=inspection, weights_only=False)


def compare(baseline, candidate, seed=13):
    import torch
    roots = [Path(p) for p in (baseline, candidate)]
    summaries = [complete_run(p, seed) for p in roots]
    output = dict(csv=run(*roots, seed), checkpoints={}, class_map={
        '.'.join(k): '.'.join(v) for k, v in CLASS_MAP.items()})
    checkpoint_roots = [p / f'seed{seed}_checkpoints' for p in roots]
    names = [sorted(p.name for p in folder.glob('gs[0-9][0-9][0-9][0-9][0-9]'))
             for folder in checkpoint_roots]
    if not names[0] or names[0] != names[1]:
        raise AssertionError('Missing or unequal checkpoint periods')
    if any(int(names[i][-1][2:]) != summaries[i]['gs'] for i in (0, 1)):
        raise AssertionError('Final checkpoint does not reach completed horizon')
    expected = {name: digest(PROJECT / name) for name in (*SOURCE_FILES, CONTRACT)}
    for name in names[0]:
        left, right = [p / name for p in checkpoint_roots]
        lm, rm = checked_manifest(left), checked_manifest(right)
        for manifest, summary in zip((lm, rm), summaries):
            if (manifest['seed'] != seed or manifest['next_period'] != int(name[2:])
                    or manifest['total_periods'] != summary['gs']
                    or manifest['physical_time'] != int(name[2:]) * 7200
                    or manifest['physical_verify']['code'] != 0):
                raise AssertionError('Manifest, period and physical state disagree')
        check_source_migration(lm['code_sha256'], rm['code_sha256'])
        current_sources = {k: v for k, v in rm['code_sha256'].items() if not k.startswith('artifacts/')}
        if current_sources != expected:
            raise AssertionError('Candidate checkpoint sources differ from this checkout')
        normalized = []
        for manifest in (lm, rm):
            value = json.loads(json.dumps(manifest))
            value.pop('code_sha256')
            value['files'].pop('learner.pt')
            normalized.append(value)
        if normalized[0] != normalized[1]:
            raise AssertionError('Physical bytes or non-code manifest metadata differs')
        old_state = load_trusted_old(left / 'learner.pt')
        new_state = torch.load(right / 'learner.pt', map_location='cpu', weights_only=False)
        if any(s['next_period'] != int(name[2:]) for s in (old_state, new_state)):
            raise AssertionError('Learning and physical clocks disagree')
        bindings = [optimizer_bindings(s) for s in (old_state, new_state)]
        comparator = StateComparison()
        comparator.equal(old_state, new_state)
        if bindings[0] != bindings[1]:
            raise AssertionError('Optimizer binding mismatch')
        output['checkpoints'][name] = dict(
            physical_bin_exact=True, physical_sha256=lm['files']['physical.bin'],
            learning_values_exact_after_explicit_class_map=True,
            optimizer_bindings=bindings[0], compared_nodes=dict(comparator.counts),
            excluded_machine_fields=comparator.excluded,
        )
    output['exact_files'] = {}
    for suffix in ('initial_layout.npy', 'final_layout.npy', 'userplan.json'):
        name = f'seed{seed}_{suffix}'
        values = [digest(root / name) for root in roots]
        if values[0] != values[1]:
            raise AssertionError(f'{name} differs')
        output['exact_files'][name] = values[0]
    for summary in summaries:
        summary.pop('runtime_s')
        summary.pop('peak_rss_kib')
    StateComparison().equal(*summaries, path='summary')
    evaluation = [torch.load(root / f'seed{seed}_evaluation.pt', map_location='cpu', weights_only=False)
                  for root in roots]
    StateComparison().equal(*evaluation, path='evaluation')
    output.update(status='PASS', physical_GS_executed=0,
                  summary_excluded=['runtime_s', 'peak_rss_kib'],
                  scope='Inspection only. No cross-version simulator restore or checkpoint conversion.')
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('--seed', type=int, default=13)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        result = compare(args.baseline, args.candidate, args.seed)
    except (AssertionError, KeyError, TypeError, ValueError, OSError) as error:
        result = dict(status='FAIL', error=f'{type(error).__name__}: {error}')
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps({'status': result['status'], 'report': str(args.output)}))
    return int(result['status'] != 'PASS')


if __name__ == '__main__':
    raise SystemExit(main())
