"""Train and evaluate physical D/S/T policies from independent random starts."""
import argparse
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

from edge_joint import matched_service as native
from edge_joint.adaptive_storage import publish
from edge_joint.joint_report import record_episode
from edge_joint.paired_native import episode
from scripts import exp115_parallel, exp115_train

ROOT = Path("runs/results/JOINT_PAIRED_V1")
DEMAND_SEED = 20261113
WARMUP = 32


def compact_record(folder, result, seed, arm, run, phase, checkpoint, **options):
    return record_episode(folder, result, seed=seed, arm=arm, run_name=run, phase=phase,
                          checkpoint_gs=checkpoint, **options)


def configure(folder):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    native.ROOT = folder/'private'
    native.install('multi')
    # Each worker has its own plan store and its own exclusive process lock.
    exp115_parallel.plan_guard = lambda seed: nullcontext()


def write(path, value):
    native.write(path, value)


def init_scales(learners, totals):
    C, P, A, n = totals
    scales = dict(C0=C/n*168, P0=P/n*168, A0=A/n*168, bA=-1/167,
                  mean_cost_C0=1/167, mean_P_P0=1/167, b0=-2/167,
                  source_steps=n, source='from-zero native training prefix')
    native.c.seal_scales(learners, scales)
    return scales


def warmup(seed, root, worker, candidate, *, learner=None, save=True, after_episode=None):
    learners = native.Learners(seed) if learner is None else learner
    write(worker/'initial.json', dict(hashes=learners.hashes(), counts=learners.counts()))
    totals = np.zeros(4)
    for i in range(WARMUP//8):
        case = exp115_train.make_case(DEMAND_SEED, 'DS', i, 8)
        result = episode(learners, case, candidate)
        m = result['metrics']
        totals += (m['total'], m['penalized_sum'], -m['reward_sum'], 8)
        compact_record(root, result, seed, 'paired', f'warmup_{i:03}', 'training', learners.steps,
                       training_start=i*8, policy='native_2h')
        if after_episode is not None:
            after_episode(learners)
        print('warmup', i+1, m['reward'], m['task_penalized'], flush=True)
    scales = init_scales(learners, totals)
    write(worker/'scales.json', scales)
    if save:
        publish(worker/'warmup.pt', dict(state=learners.state(), seed=seed, scales=scales))
    return learners


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--arm', choices=('paired','control'), default='paired')
    parser.add_argument('--phase', choices=('warmup','train','evaluate'), default='train')
    length = parser.add_mutually_exclusive_group()
    length.add_argument('--cycles', type=int, default=1)
    length.add_argument('--until-gs', type=int, help='Absolute factual training budget after a completed cycle')
    parser.add_argument('--timing-prior', action='store_true', help='Use the registered load-based T initialization')
    parser.add_argument('--timing-bounded-queue', action='store_true',
                        help='Use q/(1+q) in the two learned queue-and-layout interactions')
    parser.add_argument('--timing-system-credit', choices=('reward', 'risk'),
                        help='Train a separate timing action contrast on measured two-window system rewards')
    parser.add_argument('--staged-timing', action='store_true', help='Train D/S first and observe 32 real fixed-period decisions before autonomous timing')
    parser.add_argument('--handover-t-from',type=Path,help='Load only the independently prepared timing learner at the first staged handover')
    parser.add_argument('--continue-from', type=Path, help='Resume a completed 168-period cycle in a fresh output directory')
    parser.add_argument('--online-improvements', action='store_true',
                        help='Learn deployment outputs and calibrate the timing contrast from this run')
    parser.add_argument('--freeze-scheduler', action='store_true',
                        help='Continuation control: admit S experience but hold its weights fixed')
    parser.add_argument('--checkpoint-dir', type=Path, help='Preserve evaluation checkpoints on this filesystem')
    args=parser.parse_args()
    if args.freeze_scheduler and not (args.online_improvements and args.continue_from):
        parser.error('--freeze-scheduler is an ablation from a completed improved-policy checkpoint')
    if args.online_improvements and not (args.staged_timing and args.timing_system_credit == 'risk'
            and args.timing_bounded_queue and args.phase == 'train' and args.until_gs is not None):
        parser.error('--online-improvements requires the staged bounded-queue risk training schedule and a factual budget')
    if args.timing_bounded_queue and (not args.timing_system_credit or args.phase != 'train'):
        parser.error('--timing-bounded-queue requires training with --timing-system-credit')
    if args.timing_system_credit and (args.arm != 'paired' or args.timing_prior or args.handover_t_from):
        parser.error('--timing-system-credit requires the paired arm without an old timing prior or a donor')
    if args.handover_t_from is not None and (not args.staged_timing or not args.timing_prior or args.phase != 'train'
            or args.arm != 'paired' or args.continue_from is not None):
        parser.error('--handover-t-from requires a fresh paired training run with --staged-timing and --timing-prior')
    if args.until_gs is not None and ((args.continue_from is None and not args.online_improvements) or args.phase != 'train'
            or not args.staged_timing or args.timing_system_credit != 'risk' or not args.timing_bounded_queue):
        parser.error('--until-gs requires the staged, bounded-queue risk continuation')
    if args.cycles < 1:
        parser.error('cycles must be positive')
    root=args.root
    worker=root/'workers'/args.arm/str(args.seed)
    worker.mkdir(parents=True, exist_ok=True)
    from edge_joint.adaptive_storage import run_lock
    with run_lock(worker):
        configure(worker)
        candidate=native.read('runs/results/EXP112/protocol.json')['candidate']
        prefix=root/'workers'/'paired'/str(args.seed)/'warmup.pt'
        if args.phase=='warmup':
            if prefix.exists() or args.arm!='paired':
                raise ValueError('Warmup requires a new paired worker')
            warmup(args.seed,root,worker,candidate)
            return
        start_cycle=0
        if args.continue_from is not None:
            if args.phase!='train':
                parser.error('Continuation requires the train phase')
            checkpoint=torch.load(args.continue_from,weights_only=False,map_location='cpu')
            if checkpoint.get('kind') in ('handover','budget_boundary'):
                parser.error('A checkpoint inside a timing episode supports frozen evaluation only')
            if bool(checkpoint.get('online_improvements')) != args.online_improvements:
                raise ValueError('Continuation must preserve the deployment and timing update protocol')
            if bool(checkpoint.get('staged_timing'))!=args.staged_timing:
                parser.error('Continuation must preserve the original training schedule')
            if checkpoint['stopped'] or checkpoint['arm']!=args.arm or checkpoint['seed']!=args.seed:
                raise ValueError('Continuation requires the same seed and arm at a complete long-episode boundary')
            learners=native.Learners(args.seed,scales=checkpoint['scales'])
            learners.restore(checkpoint['state'])
            saved_credit = checkpoint['state']['t'].get('system_credit', {}).get('mode')
            if args.until_gs is not None and (
                    checkpoint['checkpoint_gs'] != learners.steps+168*(checkpoint['cycle']+1)
                    or checkpoint['checkpoint_gs'] < (368 if args.online_improvements else 704)
                    or (checkpoint['checkpoint_gs'] != 368 and checkpoint['state']['t']['system_credit'].get('queue_transform') != 'q/(1+q)')
                ):
                parser.error('Expected a complete bounded-queue checkpoint at or after 704 GS')
            if saved_credit != args.timing_system_credit:
                raise ValueError('Continuation must preserve the system timing objective')
            has_prior=bool(checkpoint['state']['t']['meta'].get('timing_prior_spec'))
            if has_prior!=args.timing_prior:
                raise ValueError('Continuation must preserve the timing architecture')
            if checkpoint.get('handover_t_source_sha256'):
                learners.handover_t_source_sha256=checkpoint['handover_t_source_sha256']
            start_cycle=checkpoint['cycle']+1
            del checkpoint
        elif not prefix.exists():
            if args.arm!='paired':
                raise RuntimeError('The common matched warmup is required')
            learners=warmup(args.seed,root,worker,candidate)
        else:
            checkpoint=torch.load(prefix,weights_only=False,map_location='cpu')
            learners=native.Learners(args.seed,scales=checkpoint['scales'])
            learners.restore(checkpoint['state'])
            del checkpoint
        if args.timing_system_credit:
            from edge_joint.system_timing import configure_system_timing
            price = native.read('configs/experiment.json')['cost_model']['delay_weight']
            configure_system_timing(learners.t, args.timing_system_credit, price,
                                    bounded_queue=True if args.timing_bounded_queue and (start_cycle or not args.online_improvements) else None)
        if args.timing_prior:
            from edge_joint.timing_prior import attach_timing_prior
            attach_timing_prior(learners.t)
        from edge_joint.paired_runner import run, evaluate
        if args.phase=='train':
            run(learners,root,worker,candidate,args.arm,args.cycles,start_cycle=start_cycle,staged_timing=args.staged_timing,
                handover_t_from=args.handover_t_from,until_gs=args.until_gs,
                online_improvements=args.online_improvements,checkpoint_dir=args.checkpoint_dir,
                freeze_scheduler=args.freeze_scheduler)
        else:
            evaluate(learners,root,worker,candidate,args.arm)


if __name__=='__main__':
    main()
