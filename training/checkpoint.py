"""Atomic training checkpoints and strict source/physical identity checks.

Includes the checked restart loop for train-safe. Checkpoints are tied to the files that
created them; this module does not migrate or rewrite historical states.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import subprocess
import sys
import time
import json
import pickle
from pathlib import Path
import random
import shutil
import tempfile

import numpy as np
import torch

from simulation.native.configuration import SOURCE_FILES, CONTRACT
from simulation.demand import H
from simulation.environment import Runner, NATIVE_LIBRARY_PATH, SAMPLE_DTYPE
from simulation.native.paths import PROJECT, build_directory

from agents.scheduling.replay import replay_from_storage
from simulation.native.inputs import TRAINING


ROOT = PROJECT
SCHEMA = 'EXP112-P7-P8-native-formal-flow-v4-registered-arrival-law'
SOURCES = [*SOURCE_FILES, CONTRACT]


METRIC_UNITS = {
    'gs': '7200 physical seconds; not a representative window',
    'e2e_penalized_ms': 'legacy field, mean elapsed ms until completion or cancellation, no surcharge',
    'mean_penalized_s': 'legacy field, mean elapsed seconds until completion or cancellation, no surcharge',
    'holding_cost': 'original normalized footprint cost per GS',
    'switch_cost': 'original normalized footprint change cost',
    'reward_raw': '-(10 * mean_penalized_s + holding_cost + switch_cost)',
    'rss_max_kib': 'KiB on the existing Linux path; -1 means unavailable on Windows',
    'timed_out': 'deadline-censored requests, not silent packet drops',
}


def write_run_identity(folder, seed, steps, mode, traffic_scale, arrival_mode,
                       advance_chunk_seconds, checkpoint_interval, *, demand_seed=None):
    manifest = build_directory() / 'build_manifest.json'
    core = dict(
        schema='native7200-run-v1', checkpoint_schema=SCHEMA,
        configuration=dict(seed=seed, steps=steps, lifecycle_mode=mode,
                           demand_seed=seed if demand_seed is None else demand_seed,
                           traffic_scale=traffic_scale, arrival_mode=arrival_mode,
                           advance_chunk_seconds=advance_chunk_seconds),
        code_sha256=code_identity(),
        contract_sha256=hashlib.sha256((PROJECT / CONTRACT).read_bytes()).hexdigest(),
        native_build_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
        metric_units=METRIC_UNITS,
        checkpoint_boundary='Pre-final-deadline-tail physical GS; complete learning and native state',
    )
    path = Path(folder) / f'seed{seed}_run_identity.json'
    if path.exists():
        previous = json.loads(path.read_text(encoding='utf-8'))
        if any(previous.get(key) != value for key, value in core.items()):
            raise RuntimeError('Existing run identity differs; choose matching source/input or a new output')
        return previous
    git = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=PROJECT,
                         capture_output=True, text=True)
    result = dict(core, provenance=dict(
        git_head_at_first_start=git.stdout.strip() if git.returncode == 0 else None,
        checkpoint_interval_at_first_start=checkpoint_interval,
        native_build_directory=str(build_directory()),
        note='File hashes identify executed code even when HEAD has uncommitted changes.',
    ))
    with path.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    return result


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def code_identity():
    out = {name: digest(ROOT / name) for name in SOURCES}
    out['artifacts/' + NATIVE_LIBRARY_PATH.name] = digest(NATIVE_LIBRARY_PATH)
    return out


class _ReplayPickler(pickle.Pickler):
    """Keep the packed stage records out of the in-memory pickle stream."""
    def reducer_override(self, obj):
        if (type(obj) is np.ndarray and obj.dtype == SAMPLE_DTYPE and obj.ndim == 1
                and obj.flags.c_contiguous and obj.flags.writeable and obj.size):
            # StrictS already packed the records. Torch writes this same memory
            # as a binary storage member, with no second full replay copy here.
            storage = torch.from_numpy(obj.view(np.uint8))
            return replay_from_storage, (storage, obj.dtype, len(obj))
        return NotImplemented


class _CheckpointPickle:
    # Per-save adapter. Never change the process-wide pickle registry.
    Pickler = _ReplayPickler


def save_learner(state, destination):
    torch.save(state, destination, pickle_module=_CheckpointPickle)


def save_cp(folder, seed, next_period, steps, mode, runstate, runner, *, keep=2):
    root = folder / f'seed{seed}_checkpoints'
    root.mkdir(exist_ok=True, parents=True)
    final = root / f'gs{next_period:05d}'
    if final.exists():
        raise RuntimeError('Refusing to overwrite a committed training checkpoint')
    tmp = Path(tempfile.mkdtemp(prefix='.pending_', dir=root))
    try:
        runner.save_physical(tmp / 'physical.bin')
        runstate['next_period'] = next_period
        runstate['python_rng'] = random.getstate()
        runstate['torch_rng'] = torch.get_rng_state()
        runstate['numpy_rng'] = np.random.get_state()
        save_learner(runstate, tmp / 'learner.pt')
        manifest = dict(
            schema=SCHEMA, seed=seed, next_period=next_period, total_periods=steps,
            lifecycle_mode=mode, arrival_mode=runstate['arrival_mode'],
            advance_chunk_seconds=runstate['advance_chunk_seconds'],
            code_sha256=code_identity(), physical_time=runner.time,
            physical_verify=runner.verify(),
            files={name: digest(tmp / name) for name in ['physical.bin', 'learner.pt']},
        )
        if manifest['physical_verify']['code'] != 0:
            raise RuntimeError('Physical conservation failure')
        (tmp / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
        tmp.rename(final)
        for old in sorted(root.glob('gs[0-9]*'))[:-keep]:
            shutil.rmtree(old)
        return final
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def load_cp(path, seed, steps, mode, arrival_mode, advance_chunk_seconds):
    path = Path(path)
    manifest = json.loads((path / 'manifest.json').read_text())
    if (manifest['schema'], manifest['seed'], manifest['total_periods'], manifest['lifecycle_mode']) != (SCHEMA, seed, steps, mode):
        raise RuntimeError('Checkpoint identity mismatch')
    if manifest.get('arrival_mode') != arrival_mode:
        raise RuntimeError('Checkpoint arrival-law identity mismatch')
    if manifest.get('advance_chunk_seconds') != advance_chunk_seconds:
        raise RuntimeError('Checkpoint physical-call partition mismatch')
    if manifest['code_sha256'] != code_identity():
        raise RuntimeError('Code/physical input changed since checkpoint')
    for name, sha in manifest['files'].items():
        if digest(path / name) != sha:
            raise RuntimeError('Checkpoint file corrupted: ' + name)
    # Only use self-generated, trusted pickled project states.
    state = torch.load(path / 'learner.pt', map_location='cpu', weights_only=False)
    runner = Runner('A')
    runner.restore_physical(path / 'physical.bin')
    if abs(runner.time - state['next_period'] * H) > 1e-8:
        raise RuntimeError('Physical clock split-brain')
    if runner.verify()['code'] != 0:
        raise RuntimeError('Restored physical state invalid')
    random.setstate(state['python_rng'])
    torch.set_rng_state(state['torch_rng'])
    np.random.set_state(state['numpy_rng'])
    return state, runner


# Restartable runs advance one checked segment per child process.
ENGINE = 'training.trainer'


def checkpoint_at(out, seed, gs):
    folder = out / f'seed{seed}_checkpoints' / f'gs{gs:05d}'
    if not (folder / 'manifest.json').is_file():
        raise RuntimeError('Missing atomic checkpoint: ' + str(folder))
    man = json.loads((folder / 'manifest.json').read_text())
    if man['next_period'] != gs or abs(man['physical_time'] - 7200.0 * gs) > 1e-07:
        raise RuntimeError('Checkpoint physical GS clock mismatch')
    if man['physical_verify']['code'] != 0:
        raise RuntimeError('Checkpoint physical conservation failed')
    for filename, sha in man['files'].items():
        if digest(folder / filename) != sha:
            raise RuntimeError('Checkpoint member integrity failure ' + filename)
    return (folder, man)


def latest(out, seed):
    checks = sorted((out / f'seed{seed}_checkpoints').glob('gs[0-9][0-9][0-9][0-9][0-9]'))
    if not checks:
        return (0, None)
    path = checks[-1]
    gs = int(path.name[2:])
    checkpoint_at(out, seed, gs)
    return (gs, path)


def verified_result(args, seed, out):
    summary = out / f'seed{seed}_summary.json'
    if not summary.exists():
        raise RuntimeError('Terminal physical/reward summary missing')
    done = json.loads(summary.read_text())
    if done.get('status') != 'DONE' or done.get('gs') != args.steps:
        raise RuntimeError('Terminal physical/reward summary not DONE')
    if (done.get('arrival_mode') != args.arrival_mode
        or done.get('demand_mode',args.mode) != args.mode
        or done.get('demand_seed',seed) != (seed if args.demand_seed is None else args.demand_seed)
        or done.get('advance_chunk_seconds') != args.advance_chunk_seconds
        or done.get('traffic_scale') != args.traffic_scale):
        raise RuntimeError('Final training identity disagrees with current request')
    ck, man = checkpoint_at(out, seed, args.steps)
    if (man['arrival_mode'] != args.arrival_mode
        or man['advance_chunk_seconds'] != args.advance_chunk_seconds):
        raise RuntimeError('Final checkpoint does not match registered physical process')
    if (done['final_physics_verify']['code'] != 0
        or done['final_physical_seconds'] < args.steps * 7200 + 1.5):
        raise RuntimeError('Terminal deadline tail or resource conservation not complete')
    if not 0 <= done['S_steps'] <= args.steps:
        raise RuntimeError('Impossible original S optimizer update count')
    with (out / f'seed{seed}_raw.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    if [int(x['gs']) for x in rows] != list(range(args.steps)):
        raise RuntimeError('Original Reward ledger has missing/duplicate GS')
    if any(
        x['reward_source'] != 'FULL_PHYSICAL_ARRIVAL_PERIOD'
        or int(x['arrived']) != int(x['completed']) + int(x['timed_out'])
        for x in rows
    ):
        raise RuntimeError('Censored/unsettled or fabricated reward ledger')
    return dict(
        seed=seed,
        status='DONE',
        gs=args.steps,
        arrival_mode=args.arrival_mode,
        total_requests=sum(int(x['arrived']) for x in rows),
        total_timeouts=sum(int(x['timed_out']) for x in rows),
        physical_time=done['final_physical_seconds'],
        S_updates=done['S_steps'],
        D_updates=done['D_steps'],
        T_updates=done['T_steps'],
        raw_csv_sha256=digest(out / f'seed{seed}_raw.csv'),
    )


def run_one(args, seed):
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    logdir = out / 'segment_logs'
    logdir.mkdir(exist_ok=True)
    receipt = out / f'seed{seed}_segment_receipts.jsonl'
    summary = out / f'seed{seed}_summary.json'
    if summary.exists():
        data = json.loads(summary.read_text())
        if data.get('status') == 'DONE' and data.get('gs') == args.steps:
            return verified_result(args, seed, out)
    n, ck = latest(out, seed)
    if n > args.steps:
        raise RuntimeError('Existing physical checkpoint exceeds requested horizon')
    while True:
        # A crash after the last checkpoint needs only the deadline tail.
        target = min(args.steps, n + args.restart_every)
        if n == args.steps:
            target = n
        arguments = [
            sys.executable, '-u', '-m', ENGINE,
            '--seeds', str(seed),
            '--steps', str(args.steps),
            '--mode', args.mode,
            '--output', str(out),
            '--checkpoint-every', str(args.restart_every),
            '--arrival-mode', args.arrival_mode,
            '--advance-chunk-seconds', str(args.advance_chunk_seconds),
            '--traffic-scale', str(args.traffic_scale),
        ]
        if args.demand_seed is not None:
            arguments += ['--demand-seed', str(args.demand_seed)]
        if target < args.steps:
            arguments += ['--stop-after', str(target)]
        if ck:
            arguments += ['--resume', str(ck)]
        logfile = logdir / f'seed{seed}_{n:05d}_to_{target:05d}.log'
        if logfile.exists():
            raise FileExistsError('Cannot silently overwrite existing segment log: ' + str(logfile))
        env = os.environ.copy()
        env.update(
            OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
            PYTHONPATH=str(ROOT) + os.pathsep + env.get('PYTHONPATH', ''),
        )
        started = time.perf_counter()
        with logfile.open('x') as stream:
            proc = subprocess.run(
                arguments, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT,
                timeout=args.max_segment_seconds if args.max_segment_seconds > 0 else None,
            )
        if proc.returncode:
            raise RuntimeError(f'Seed {seed} segment {n}->{target} failed (exit {proc.returncode}); see {logfile}')
        ck, manifest = checkpoint_at(out, seed, target)
        result = dict(
            seed=seed,
            start_gs=n,
            end_gs=target,
            checkpoint_sha256=digest(ck / 'physical.bin'),
            manifest_sha256=digest(ck / 'manifest.json'),
            log_sha256=digest(logfile),
            elapsed_seconds=time.perf_counter() - started,
            physical_time=manifest['physical_time'],
            arrival_mode=args.arrival_mode,
            advance_chunk_seconds=args.advance_chunk_seconds,
        )
        with receipt.open('a') as f:
            f.write(json.dumps(result, separators=(',', ':')) + '\n')
        print(
            'SEGMENT',
            json.dumps({k: result[k] for k in ('seed', 'start_gs', 'end_gs', 'elapsed_seconds')},
                       ensure_ascii=False),
            flush=True,
        )
        if target == args.steps:
            return verified_result(args, seed, out)
        n = target


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds', type=int, nargs='+', default=TRAINING['seeds'])
    p.add_argument('--steps', type=int, default=TRAINING['restart_steps'])
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--mode', choices=['evolving', 'variable', 'stable', 'grow', 'decline'], default=TRAINING['mode'])
    p.add_argument('--demand-seed', type=int)
    p.add_argument('--arrival-mode', choices=['source-thinning', 'poisson-batched'], default=TRAINING['arrival_mode'])
    p.add_argument('--traffic-scale', type=float, default=TRAINING['traffic_scale'])
    p.add_argument('--restart-every', type=int, default=TRAINING['restart_every'])
    p.add_argument('--advance-chunk-seconds', type=int, default=TRAINING['advance_chunk_seconds'])
    p.add_argument('--max-segment-seconds', type=int, default=TRAINING['max_segment_seconds'])
    args = p.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or args.steps < 1 or (args.mode != 'evolving' and args.steps > 336):
        p.error('Require unique seeds, positive steps and at most 336 GS in legacy modes')
    if args.restart_every < 1 or args.steps % args.restart_every:
        p.error('Restart interval must divide the total GS horizon exactly')
    if args.advance_chunk_seconds < 0 or (args.advance_chunk_seconds and 7200 % args.advance_chunk_seconds):
        p.error('Invalid exact subinterval')
    all_results = [run_one(args, seed) for seed in args.seeds]
    final = args.output / 'restartable_training_verified.json'
    final.write_text(json.dumps(all_results, ensure_ascii=False, indent=2) + '\n')
    print('FULL_GS_DONE', json.dumps(all_results, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
