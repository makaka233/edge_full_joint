"""Finite, paired non-learning deployment trials, separate from scored arrivals."""
from hashlib import file_digest, sha256
from operator import index
from pathlib import Path
import time
import traceback

import numpy as np

from simulation.control203 import verify
from simulation.layout208 import proposals
from simulation.physical205 import KEYS, REQUEST_COLUMNS
from training.physical208 import LIB, context, evaluate, paired_metrics, save


def _frozen(w, o, seconds):
    """Only static physical fields and state at the decision instant."""
    ticks = int(np.ceil(seconds / 900.))
    view = dict(o, names=w['names'],
                cpu=np.repeat(o['cpu'][None], 3*ticks, axis=0),
                bw=np.repeat(o['bw'][None], 3*ticks, axis=0),
                demand=np.repeat(o['rates'][None], ticks, axis=0),
                scale=np.repeat(o['sizes'][None], ticks, axis=0))
    model = {k:view[k] for k in (*KEYS, 'names', 'biz')}
    if 'edge' in w:
        model['edge'] = w['edge']
    return model


def _hash(path):
    with path.open('rb') as handle:
        return file_digest(handle, 'sha256').hexdigest()


def _target(x):
    return sha256(x.astype(np.uint8).tobytes()).hexdigest()


def _stamp(r, seed, method, duration, sha, target):
    if (r['sha'] != sha or r['target_sha'] != target or r['horizon'] != duration
            or not np.isfinite(r['delay_ms']) or r['all_requests'] <= 0):
        raise ValueError('invalid trial metadata')
    paired_metrics([r], (seed,), [(method, 'social')])
    return (r['all_requests'], r['horizon'], r['tape'], r['sha'],
            r['meta']['hash_hi'], r['meta']['hash_lo'], r['request_audit']['floor_sha256'])


def trials(w, seed, method, folder, sha, end=900, budget=12, seconds=30, cpu_cap=120):
    """Run one arm. Search uses process CPU including candidate generation and
    evidence accounting. No cap ever truncates a physical trajectory. A failed
    or over-budget search retains its evidence and cannot enter paired scores.
    """
    budget, seed = index(budget), index(seed)
    if (method not in ('joint', 'portfolio', 'whole') or budget < 1 or seed < 0
            or not np.isfinite([end, seconds, cpu_cap]).all() or min(end, seconds, cpu_cap) <= 0):
        raise ValueError('invalid deployment trials')
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name in ('report.json', 'trials.json', 'target.npy', 'requests.npy', 'account.npz'):
        if (folder/name).exists():
            raise FileExistsError(folder/name)
    dest = folder/'trial'
    dest.mkdir()
    key = seed * 10000
    # evaluate adds 700_000_000 to either seed. Same forecast tape for every
    # arm, same independent held-out tape for every final target.
    probe = key + 300_000_000
    rows = []
    log = dict(sha=sha, seed=seed, method=method, mode='social', key=key, budget=budget,
               probe_seed=probe, trial_engine_seed=probe+700_000_000,
               eval_engine_seed=seed+700_000_000, trial_seconds=seconds, horizon=end,
               cpu_cap=cpu_cap, request_columns=REQUEST_COLUMNS, state='running',
               trials=rows, chosen=None, stamp=None, within_cap=False,
               dll=_hash(LIB) if LIB.is_file() else None)
    save(folder/'trials.json', log)
    cpu_start, wall_start = time.process_time(), time.perf_counter()

    def checkpoint():
        spent = time.process_time()-cpu_start
        log.update(cpu_seconds=spent, wall_seconds=time.perf_counter()-wall_start,
                   within_cap=spent <= cpu_cap)
        save(folder/'trials.json', log)

    try:
        o = context(w)
        model = _frozen(w, o, seconds)
        np.savez_compressed(dest/'frozen.npz', **model)
        log['frozen_sha256'] = _hash(dest/'frozen.npz')
        candidates = iter(proposals(o, method, key, budget))
        best = None
        for i in range(budget):
            trial = dest/f'{i:03d}'
            trial.mkdir()
            start, wall = time.process_time(), time.perf_counter()
            row = dict(index=i, state='running', path=f'trial/{i:03d}', sha=sha,
                       method=method, mode='social', key=key, seed=seed, probe_seed=probe)
            rows.append(row)
            save(trial/'trial.json', row)
            try:
                tag, x = next(candidates)
                row['tag'] = tag
                x = x.copy()
                np.save(trial/'target.npy', x, allow_pickle=False)
                verify(o, x)
                verify(o, x | o['pinned'])
                row['target_sha'] = _target(x)
                save(trial/'trial.json', row)
                # Even a colocated portfolio matrix retains all stage choices.
                result = evaluate(model, x, probe, method, 'social', seconds, trial, sha)
                stamp = _stamp(result, probe, method, seconds, sha, row['target_sha'])
                row.update(ms=result['delay_ms'], requests=result['all_requests'], stamp=stamp,
                           events=result['meta']['physical_events'], gap=result['meta']['max_gap'],
                           drain_s=result['meta']['drain_s'], raw_reward=result['raw_reward'])
                if log['stamp'] is not None and stamp != log['stamp']:
                    raise ValueError('unpaired forecast streams')
                log['stamp'] = stamp
                if best is None or row['ms'] < best[0]:
                    best = (row['ms'], i, x)
                row['state'] = 'settled'
            except Exception:
                row.update(state='failed', failure=traceback.format_exc())
                (trial/'failure.txt').write_text(row['failure'], encoding='utf8')
            finally:
                row['sha256'] = {p.name:_hash(p) for p in trial.iterdir()
                                 if p.is_file() and p.name != 'trial.json'}
                row.update(cpu_seconds=time.process_time()-start,
                           wall_seconds=time.perf_counter()-wall)
                save(trial/'trial.json', row)
                checkpoint()
            if not log['within_cap']:
                break
        if not log['within_cap']:
            raise RuntimeError('search CPU budget exceeded after settlement')
        if any(r['state'] != 'settled' for r in rows) or len(rows) != budget:
            raise RuntimeError('failed or missing trial, see trials.json')
        log.update(chosen=best[1], chosen_tag=rows[best[1]]['tag'],
                   target_sha=rows[best[1]]['target_sha'],
                   total_trial_requests=sum(r['requests'] for r in rows),
                   total_trial_events=sum(r['events'] for r in rows),
                   unique_targets=len({r['target_sha'] for r in rows}))
        checkpoint()
        if not log['within_cap']:
            raise RuntimeError('search CPU budget exceeded after settlement')
        log['state'] = 'settled'
        save(folder/'trials.json', log)
        np.save(folder/'target.npy', best[2], allow_pickle=False)
        report = evaluate(w, best[2], seed, method, 'social', end, folder, sha)
        report['search'] = log
        _stamp(report, seed, method, end, sha, log['target_sha'])
        save(folder/'report.json', report)
        return report
    except Exception:
        if log['state'] == 'running':
            log.update(state='incomplete', unstarted=budget-len(rows))
            checkpoint()
        else:
            log['evaluation_failed'] = True
        log['failure'] = traceback.format_exc()
        (folder/'failure.txt').write_text(log['failure'], encoding='utf8')
        save(folder/'trials.json', log)
        raise
