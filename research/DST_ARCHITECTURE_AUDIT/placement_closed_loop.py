"""Change the first D placement, then return every action to the frozen joint policy."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
from unittest.mock import patch

import torch

from edge_joint import matched_service as native
from edge_joint.adaptive_training import matrix_hex
from edge_joint.joint_report import physical_evaluation
from research.DST_5040.evaluate_policy_ablation import PERIOD_FIELDS
from research.DST_ARCHITECTURE_AUDIT.placement_control import release_training_replay, relocate
from scripts import exp088_run as physics, exp115_parallel
from scripts.joint_compare_frozen import file_hash, load_policy, save
from scripts.prepare_joint_inputs import prepare


def hamming(first, second):
    return (int(first,16) ^ int(second,16)).bit_count()


def run(args):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    prepare()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    native.ROOT = root / 'private'
    native.install('multi')
    exp115_parallel.plan_guard = lambda seed: nullcontext()
    archived = json.loads((args.baseline / 'registration.json').read_bytes())
    before = [json.loads(line) for line in (args.baseline / 'periods.jsonl').open()]
    baseline = json.loads((args.baseline / 'metrics.json').read_bytes())
    flows = json.loads((args.baseline / 'flows.json').read_bytes())['external_step_hashes']
    ckpt = args.checkpoint.resolve(strict=True)
    sha = file_hash(ckpt)
    if (archived['training'] or archived['policy'] != 'joint' or archived['periods'] != 168
            or archived['checkpoint']['sha256'] != sha or len(before) != 168 or len(flows) != 168):
        raise ValueError('Expected the matched full native joint baseline')
    learner, identity = load_policy(dict(kind='checkpoint', path=str(ckpt), sha256=sha))
    release_training_replay(learner, identity)
    if (learner.hashes() != archived['active_hashes'] or identity['seed'] != archived['seed']
            or identity['training_gs'] != archived['training_gs']):
        raise ValueError('Model differs from the archive')
    case = archived['case']
    candidate = native.read('runs/results/EXP112/protocol.json')['candidate']
    original = physics.observation
    intervention = {}

    def observe(env, sim, ctx, period, case, model):
        result = original(env, sim, ctx, period, case, model)
        if period == 1:
            if sim is not None or intervention or matrix_hex(result['candidate']) != before[0]['active_matrix']:
                raise ValueError('Original native first placement differs from baseline')
            moved, moves = relocate(env, result['candidate'], args.moves)
            intervention.update(original=matrix_hex(result['candidate']), relocated=matrix_hex(moved), moves=moves)
            result['candidate'] = moved
        return result

    def report(period):
        if period % 42 == 0:
            print(f'Joint policy completed {period}/168 periods', flush=True)

    with patch.object(physics, 'observation', observe):
        result = physical_evaluation(learner, case, candidate, policy='joint', on_period=report)
    rows = result['rows']
    if not result['complete_episode'] or result['external_step_hashes'] != flows or len(rows) != 168:
        raise ValueError('Unmatched arrivals or incomplete trajectory')
    if rows[0]['active_matrix'] != intervention['relocated'] or any(
            abs(before[0][key] - rows[0][key]) > 1e-10 for key in ('holding_cost', 'switch_cost')):
        raise ValueError('Intervention placement or first period cost mismatch')
    if result['metrics']['requests'] != baseline['requests'] or any(a['requests'] != b['requests'] for a,b in zip(before, rows, strict=True)):
        raise ValueError('Window request counts differ')
    save(root / 'registration.json', dict(ident=identity, checkpoint_sha256=sha, case=case, case_name=archived['case_name'],
         policy='joint', move_limit=args.moves, baseline_registration_sha256=file_hash(args.baseline / 'registration.json'),
         **intervention))
    comparisons = [dict(period=b['period'], original_action=a['action'], relocated_action=b['action'],
                   active_hamming=hamming(a['active_matrix'],b['active_matrix']),
                   candidate_hamming=hamming(a['candidate_matrix'],b['candidate_matrix'])) for a,b in zip(before,rows,strict=True)]
    with (root / 'periods.jsonl').open('w', encoding='utf-8') as f:
        for b in rows:
            f.write(json.dumps({key:b[key] for key in PERIOD_FIELDS})+'\n')
    same = [r['period'] for r in comparisons if r['active_hamming']==0]
    different = [r['period'] for r in comparisons if r['active_hamming']!=0]
    save(root / 'complete.json', dict(checked_period_hashes=len(flows), baseline=baseline,
         relocated=result['metrics'], first_equal_active_period=min(same, default=None),
         last_different_active_period=max(different, default=None), different_layout_periods=len(different),
         different_t_actions_after_bootstrap=sum(r['original_action'] != r['relocated_action'] for r in comparisons[1:]),
         periods=comparisons))
    print(archived['case_name'], identity['seed'], 1000*(result['metrics']['task_penalized']-baseline['task_penalized']),flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--checkpoint', type=Path, required=True)
    cli.add_argument('--baseline', type=Path, required=True, help='Matched evaluate_policy_ablation joint output')
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--moves', type=int, default=8)
    run(cli.parse_args())
