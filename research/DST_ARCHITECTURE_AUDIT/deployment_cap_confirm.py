"""Fresh 168-window paired test of the same D proposal limited to 0.30 or 0.60."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import os
import multiprocessing
from pathlib import Path
from statistics import mean

from edge_joint import matched_service as native
from research.DST_ARCHITECTURE_AUDIT.deployment_step_cap import SEEDS, one_update
from research.DST_ARCHITECTURE_AUDIT.formal_recheck import FORMAL
from scripts.exp115_train import make_case
from scripts.joint_compare_frozen import save
from scripts.prepare_joint_inputs import prepare
from scripts.train_paired_joint import configure


def trial(args, seed, evaluation):
    root = args.output.resolve()
    folder = root / str(seed)
    # one_update creates the per-seed directory; use a separate private plan root.
    configure(root / 'private' / str(seed))
    candidate = native.read('runs/results/EXP112/protocol.json')['candidate']
    if args.formal_snapshots:
        checkpoint = args.formal_snapshots / str(seed) / '4400.pt'
        budget, screen, sha = 4400, None, FORMAL[seed][0]
    else:
        checkpoint = args.workers / str(seed) / 'last.pt'
        budget, screen, sha = 2048, args.screen / str(seed), None
    return one_update(checkpoint, folder, candidate, None, evaluation, None, seed, expected_gs=budget,
                      caps=(.30,.60), periods=168, screen_folder=screen, expected_sha=sha)


def run(args):
    if args.formal_snapshots and args.screen:
        raise ValueError('Formal checkpoints require fresh native training pairs')
    if not args.formal_snapshots and not args.screen:
        raise ValueError('Confirmation at GS 2048 requires completed screening measurements')
    seeds = args.seeds or (list(FORMAL) if args.formal_snapshots else list(SEEDS))
    if len(set(seeds)) != len(seeds) or (not args.formal_snapshots and not set(seeds) <= set(SEEDS)):
        raise ValueError('Invalid or duplicated seed')
    prepare()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    evaluation = make_case(20270129, 'test', 15, h=168)
    save(root/'registration.json', dict(seeds=seeds, caps=[.30,.60], evaluation=evaluation,
        previous_evaluation='EXP115.20270127.test.14' if args.workers else None,
        periods=168, tail_seconds=8, training_gs=4400 if args.formal_snapshots else 2048))
    for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[variable] = '1'
    with ProcessPoolExecutor(max_workers=args.parallel, mp_context=multiprocessing.get_context('spawn'),
                             max_tasks_per_child=1) as pool:
        futures = [pool.submit(trial, args, seed, evaluation) for seed in seeds]
        reports = [f.result() for f in futures]
    if any(r['flow'] != reports[0]['flow'] for r in reports):
        raise ValueError('Holdout demand differs across seeds')
    metrics = ('reward','mean_ms','p99_ms','total_cost')
    failures = ('severe','censored','dropped','terminal')
    save(root/'summary.json', dict(seeds=seeds, case=evaluation['id'],
        requests_per_seed=reports[0]['arms']['0.30']['requests'],
        means={cap:{k:mean(r['arms'][cap][k] for r in reports) for k in metrics} for cap in ('0.30','0.60')},
        failures={cap:{k:sum(r['arms'][cap][k] for r in reports) for k in failures} for cap in ('0.30','0.60')},
        paired_deltas={r['seed']:r['delta_060_minus_030'] for r in reports},
        mean_paired_delta={k:mean(r['delta_060_minus_030'][k] for r in reports) for k in metrics}))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    group = cli.add_mutually_exclusive_group(required=True)
    group.add_argument('--formal-snapshots', type=Path, help='Five formally stopped snapshots/<seed>/4400.pt')
    group.add_argument('--workers', type=Path, help='Legacy resumed-S learn/workers/paired directory')
    cli.add_argument('--screen', type=Path, help='Previously completed 2048-GS step-cap screening root')
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--seeds', type=int, nargs='+', choices=list(FORMAL))
    cli.add_argument('--parallel', type=int, choices=(1,2), default=2)
    run(cli.parse_args())
