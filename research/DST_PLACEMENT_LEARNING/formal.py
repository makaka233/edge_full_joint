"""Train a placement head for each retained 4,400 GS model and check it in the joint simulator."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from research.DST_ARCHITECTURE_AUDIT.formal_recheck import FLOW_A, FORMAL
from research.DST_PLACEMENT_LEARNING.summarize import summarize
from scripts.prepare_joint_inputs import PROJECT, prepare


EXPERIMENT = 'research.DST_PLACEMENT_LEARNING.experiment'
ON_POLICY = 'research.DST_PLACEMENT_LEARNING.on_policy_check'
REFIT = 'research.DST_PLACEMENT_LEARNING.refit'
NATIVE = 'research.DST_5040.evaluate_policy_ablation'
CASES = {'first': ('A', 'B', 'C'), 'second': ('A', 'B', 'C', 'H1', 'H2')}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def file_digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify_checkpoint(path, seed):
    if file_digest(path) != FORMAL[seed][0]:
        raise ValueError(f'{path}: SHA-256 does not match the archived formal seed {seed}')


def verify_official_a(seed, baseline):
    metrics = read(baseline / 'metrics.json')
    flows = read(baseline / 'flows.json')['external_step_hashes']
    flow_sha = hashlib.sha256('\n'.join(flows).encode()).hexdigest()
    archived_mean_ms = FORMAL[seed][1]
    observed_mean_ms = 1000 * metrics['task_penalized']
    if (len(flows) != 168 or flow_sha != FLOW_A or metrics['requests'] != 64344
            or not abs(observed_mean_ms - archived_mean_ms) <= .01):
        raise ValueError(f'{seed}: failed archived A arrival or latency check ({observed_mean_ms:.4f} ms)')
    return dict(seed=seed, requests=metrics['requests'], flow_sha256=flow_sha,
                official_mean_ms=archived_mean_ms, reproduced_mean_ms=observed_mean_ms)


def run_module(module, options, log):
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    with log.open('x', encoding='utf-8') as stream:
        result = subprocess.run([sys.executable, '-m', module, *map(str, options)], cwd=PROJECT,
                                stdout=stream, stderr=subprocess.STDOUT, env=env)
    if result.returncode:
        raise RuntimeError(f'{module} exited with {result.returncode}. See {log}')


def compare_seed(seed, checkpoint, output, cases, iteration='first'):
    output.mkdir()
    common = ['--checkpoint', checkpoint, '--expected-seed', seed, '--expected-gs', 4400]
    baseline_paths = {case: output / f'native_{case}' for case in cases}
    # Establish the original formal reference before fitting or applying the external D head.
    run_module(NATIVE, [*common, '--case', 'A', '--output', baseline_paths['A']], output / 'native_A.log')
    official = verify_official_a(seed, baseline_paths['A'])
    (output / 'formal_A_check.json').write_text(json.dumps(official, indent=2) + '\n', encoding='utf-8')
    training = output / 'training'
    run_module(EXPERIMENT, ['train', *common, '--output', training], output / 'training.log')
    selected = training
    if iteration == 'second':
        emitted = output / 'emitted'
        run_module(ON_POLICY, [*common, '--training', training, '--output', emitted], output / 'emitted.log')
        selected = output / 'refit'
        run_module(REFIT, [*common, '--training', training, '--emitted', emitted, '--output', selected],
                   output / 'refit.log')
    head = selected / 'head.pt'
    head_sha = file_digest(head)
    training_receipt = read(selected / 'complete.json')
    if (training_receipt['head_sha256'] != head_sha or training_receipt['checkpoint_sha256'] != FORMAL[seed][0]
            or training_receipt['seed'] != seed or training_receipt['training_gs'] != 4400):
        raise ValueError(f'{seed}: selected location head does not match the training receipt')
    if iteration == 'second':
        reg = read(selected / 'registration.json')
        if (training_receipt['parent_head_sha256'] != file_digest(training / 'head.pt')
                or reg['version'] != 2 or reg['measured_policy_sha256'] != file_digest(emitted / 'complete.json')):
            raise ValueError(f'{seed}: refit has different first-round weights or physical training evidence')
    for case in cases:
        baseline = baseline_paths[case]
        if case != 'A':
            run_module(NATIVE, [*common, '--case', case, '--output', baseline], output / f'native_{case}.log')
        trial = output / case
        run_module(EXPERIMENT, ['evaluate', *common, '--case', case, '--periods', 168,
                                '--head', head, '--baseline', baseline, '--output', trial],
                   output / f'learned_{case}.log')
        result = read(trial / 'complete.json')
        native = read(baseline / 'metrics.json')
        learned = result['learned']
        flow_data = read(baseline / 'flows.json')
        flows = flow_data['external_step_hashes']
        if (result['training_gs'] != 4400 or result['model_seed'] != seed
                or result['head_sha256'] != head_sha or result['checkpoint_sha256'] != FORMAL[seed][0]
                or result['case'] != case or result['periods'] != 168
                or result['request_identity_sha256'] != flow_data['request_identity_sha256']
                or len(flows) != 168 or result['arrival_hashes'] != flows
                or native != result['native'] or native['requests'] != learned['requests']):
            raise ValueError(f'{seed}/{case}: provenance or paired trajectory mismatch')
        print(f"{seed}/{case} native {1000*native['task_penalized']:.2f} ms, "
              f"learned {1000*learned['task_penalized']:.2f} ms", flush=True)
    verify_checkpoint(checkpoint, seed)


def report_gate(iteration, seeds, per_case):
    required = CASES[iteration]
    complete = set(seeds) == set(FORMAL) and set(required) == set(per_case)
    failed = [case for case in per_case if not per_case[case]['passes_case_gate']]
    decision = 'incomplete'
    if complete:
        decision = 'failed' if failed else 'passed'
    return dict(iteration=iteration, required_seeds=list(FORMAL), required_cases=required,
                evaluated_seeds=list(seeds), evaluated_cases=list(per_case),
                failed_evaluated_cases=failed, decision=decision)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshots', required=True, type=Path, help='Folder containing <seed>/4400.pt')
    parser.add_argument('--output', type=Path, help='New experiment folder (required for a physical run)')
    parser.add_argument('--seeds', nargs='+', choices=tuple(FORMAL), type=int, default=list(FORMAL))
    parser.add_argument('--iteration', choices=tuple(CASES), default='first',
                        help='First location head, or refit it from the physical reward for its own decisions')
    parser.add_argument('--cases', nargs='+', choices=CASES['second'],
                        help='Default A/B/C for first and A/B/C/H1/H2 for second. Physical runs include A.')
    parser.add_argument('--parallel', type=int, choices=range(1, 6), default=1, help='Number of seeds run concurrently')
    parser.add_argument('--check-only', action='store_true', help='Validate the formal checkpoint file hashes and exit')
    args = parser.parse_args()
    if args.cases is None:
        args.cases = list(CASES[args.iteration])
    if not set(args.cases).issubset(CASES[args.iteration]):
        parser.error(f'Unsupported case for --iteration {args.iteration}')
    if len(args.seeds) != len(set(args.seeds)) or len(args.cases) != len(set(args.cases)):
        parser.error('Seeds and cases must each be distinct')
    if not args.check_only and ('A' not in args.cases or args.output is None):
        parser.error('A physical run needs --output and the formal anchor case A')
    models = {seed: (args.snapshots / str(seed) / '4400.pt').resolve(strict=True) for seed in args.seeds}
    for seed, model in models.items():
        verify_checkpoint(model, seed)
    print(f'Verified {len(models)} archived formal checkpoints.', flush=True)
    if args.check_only:
        return
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    prepare()
    registration = dict(training_gs=4400, periods=168, cases=args.cases, iteration=args.iteration,
                        inputs={seed: {'path': str(path), 'sha256': FORMAL[seed][0]} for seed, path in models.items()})
    (root / 'registration.json').write_text(json.dumps(registration, indent=2) + '\n', encoding='utf-8')
    with ThreadPoolExecutor(max_workers=args.parallel) as pool:
        jobs = [pool.submit(compare_seed, seed, model, root / str(seed), args.cases, args.iteration)
                for seed, model in models.items()]
        for job in jobs:
            job.result()
    rows, per_case = summarize(root, list(models), args.cases)
    with (root / 'paired_results.csv').open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (root / 'summary.json').write_text(json.dumps(per_case, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    gate = report_gate(args.iteration, models, per_case)
    (root / 'decision.json').write_text(json.dumps(gate, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
