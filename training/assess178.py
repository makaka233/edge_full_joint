"""Frozen evaluations of REBUILD178 using identical scenario and sampling streams."""

import hashlib
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import subprocess
from time import monotonic

import numpy as np
import torch

from training.flow178 import ROOT, World, engine


def _directory(name):
    if (not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.-]*', name) or name.endswith('.') or
            (ROOT / name).resolve().parent != ROOT.resolve()):
        raise ValueError('Specify an immediate run name under REBUILD178')
    return ROOT / name


def _write(file, data):
    with file.open('x', encoding='utf8') as out:
        json.dump(data, out, indent=2, allow_nan=False)


def _policy(path):
    from agents.policy178 import Policy
    state = torch.load(path, map_location='cpu', weights_only=True)['net']
    actor = Policy(route='anneal' in state)
    actor.load_state_dict(state)
    return actor.eval().requires_grad_(False)


def _draw(seed, period):
    return int(np.random.SeedSequence([178, seed, period]).generate_state(1)[0])


def _check_action(result):
    steps = np.asarray(result['actions'])
    lp = np.asarray(result['logp'])
    if (steps.ndim != 1 or not len(steps) or steps[-1] != 704 or
            not np.issubdtype(steps.dtype, np.integer) or lp.shape != steps.shape or
            np.any((steps[:-1] < 0) | (steps[:-1] >= 704)) or
            not np.isfinite(lp).all() or not np.isfinite(result['z']).all() or
            not math.isfinite(result['logz'])):
        raise RuntimeError('Invalid policy trace')
    # Audit only. The simulator receives the original x directly.
    if not np.array_equal(np.sort(steps[:-1]), np.flatnonzero(result['x'])):
        raise RuntimeError('Chosen actions disagree with the executed placement')


@torch.no_grad()
def _rollout(directory, dll, actor, step, seed, periods, deadline):
    start = monotonic()
    key = f'step_{step:04d}_seed_{seed}'
    file = directory / (key + '.jsonl')
    rec = dict(step=step, seed=seed, log=file.name, periods=0, complete=False,
               arrived=0, completed=0, pending=0, peak_pending=0, request_s=0.,
               tail_s=0., cpu_s=0., wire_s=0., access_s=0., peak_boundary_s=0.)
    previous = None
    if start >= deadline:
        return dict(rec, log=None, reason='budget_before_start')
    with World(dll, seed, periods) as env, file.open('x', encoding='utf8') as events:
        for i in range(periods):
            t0 = monotonic()
            if t0 >= deadline:
                break
            state = env.observe()
            draw = _draw(seed, i)
            action = actor.draw(state, draw, previous)
            _check_action(action)
            result = env.step(action['x'])
            if bool(result['done']) != (i + 1 == periods):
                raise RuntimeError('Unexpected terminal state')
            previous = result
            fp = np.asarray(env.fingerprint(), dtype=np.uint64)
            backlog = (state['carry'][:, :32, 0] + state['carry'][:, :32, 2] +
                       result['od'].sum(1) - result['completed_stage'])
            trace = directory / f'{key}_t{i:03d}.npz'
            with trace.open('xb') as out:
                np.savez_compressed(
                    out, fingerprint=fp, draw=draw, assigned_end=backlog,
                    **{k: action[k] for k in ('x', 'actions', 'logp', 'z', 'logz')},
                    **{k: result[k] for k in ('od', 'completed_stage', 'dwell', 'boundary_dwell',
                                              'feedback', 'served', 'bins', 'tail', 'cost')})
            area = result['dwell']
            row = dict(index=i, draw=draw, input_hash=int(fp[0]), trace=trace.name,
                       replicas=int(np.sum(action['x'])), logz=float(action['logz']),
                       conditional_logp=float(np.sum(action['logp'])), arrived=int(result['arrived']),
                       completed=int(result['completed']), pending=int(result['pending']),
                       boundary_pending=int(result['boundary_pending']),
                       stage_unfinished=backlog.sum(1).astype(np.int64).tolist(),
                       cpu_s=float(area[:704].sum()), wire_s=float(area[704:2992].sum()),
                       access_s=float(area[2992:].sum()), tail_s=float(result['tail']),
                       request_s=float(result['cost']), settled=bool(result['done']),
                       seconds=monotonic()-t0)
            events.write(json.dumps(row, allow_nan=False) + '\n')
            events.flush()
            rec.update(periods=i+1, arrived=row['arrived'], completed=row['completed'],
                       pending=row['pending'], peak_pending=max(rec['peak_pending'],row['boundary_pending']),
                       peak_boundary_s=max(rec['peak_boundary_s'],row['request_s']-row['tail_s']))
            for metric in ('request_s', 'cpu_s', 'wire_s', 'access_s', 'tail_s'):
                rec[metric] += row[metric]
            if row['settled']:
                if not rec['arrived'] or rec['arrived'] != rec['completed'] or rec['pending']:
                    raise RuntimeError('Incomplete scored cohort')
                if not math.isclose(rec['request_s'], result['delay'], rel_tol=2e-8, abs_tol=1e-5):
                    raise RuntimeError('Request-seconds do not match the settled delays')
                rec.update(mean_s=rec['request_s']/rec['arrived'], complete=True)
    if not rec['complete']:
        rec['reason'] = 'budget_at_boundary'
    return dict(rec, seconds=monotonic()-start)


def _aggregate(episodes):
    if not episodes or not all(e['complete'] for e in episodes):
        raise ValueError('Cannot score an incomplete evaluation')
    if len({e['seed'] for e in episodes}) != len(episodes):
        raise ValueError('Duplicate scenario')
    combined = {k: sum(e[k] for e in episodes)
                for k in ('request_s','cpu_s','wire_s','access_s','tail_s','arrived','completed')}
    combined.update(peak_pending=max(e['peak_pending'] for e in episodes),
                    peak_boundary_s=max(e['peak_boundary_s'] for e in episodes),
                    mean_s=combined['request_s']/combined['arrived'])
    return combined


def _inputs(directory, item):
    file = directory / item['log']
    if file.resolve().parent != directory.resolve():
        raise ValueError('Invalid trace name')
    with file.open(encoding='utf8') as f:
        sequence = [(r['index'], r['draw'], r['arrived'], r['input_hash'])
                    for r in map(json.loads, f)]
    if len(sequence) != item['periods'] or [v[0] for v in sequence] != list(range(len(sequence))):
        raise RuntimeError('Incomplete period log')
    return sequence


def _compare(first_dir, second_dir, first, second):
    a,b = _aggregate(first),_aggregate(second)
    left = {e['seed']:e for e in first}
    right = {e['seed']:e for e in second}
    if left.keys() != right.keys():
        raise ValueError('Mismatched seed sets')
    pairs = []
    for seed in sorted(left):
        u,v = left[seed],right[seed]
        if u['arrived'] != v['arrived'] or _inputs(first_dir,u) != _inputs(second_dir,v):
            raise RuntimeError('Input fingerprints, draws or request counts differ')
        pairs.append(dict(seed=seed, before_s=u['mean_s'], after_s=v['mean_s'],
                          delta_s=v['mean_s']-u['mean_s']))
    return dict(before=a, after=b, scenarios=pairs, delta_s=b['mean_s']-a['mean_s'],
                wins=sum(p['delta_s'] < 0 for p in pairs), ties=sum(p['delta_s']==0 for p in pairs),
                inputs_match=True)


def compare_runs(first_dir, second_dir, first_step, second_step):
    """Compare matching complete panels, including panels stored in separate runs."""
    panels = []
    specs = []
    first_dir, second_dir = Path(first_dir), Path(second_dir)
    for directory, step in [(first_dir,first_step),(second_dir,second_step)]:
        meta = json.loads((directory/'run.json').read_text(encoding='utf8'))
        specs.append((meta['periods'], meta['dll_sha256'], sorted(meta['seeds'])))
        summary = json.loads((directory/'summary.json').read_text(encoding='utf8'))
        entries = [e for e in summary['episodes'] if e['step']==step]
        if sorted(e['seed'] for e in entries) != specs[-1][2]:
            raise ValueError('Missing scenarios')
        panels.append(entries)
    if specs[0] != specs[1]:
        raise ValueError('Incompatible evaluation protocol')
    return _compare(first_dir, second_dir, *panels)


def evaluate(args):
    start = monotonic()
    steps,seeds = list(args.steps),list(args.seeds)
    if (not steps or not seeds or len(set(steps))!=len(steps) or len(set(seeds))!=len(seeds)
            or min(steps+seeds)<0 or min(args.threads,args.workers,args.periods,args.seconds)<=0
            or not math.isfinite(args.seconds)):
        raise ValueError('Invalid evaluation settings')
    source, directory = _directory(args.source), _directory(args.run)
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    dll = engine()
    models, weights = {}, {}
    for step in steps:
        path = source/f'step_{step:04d}.pt'
        if path.resolve().parent != source.resolve():
            raise ValueError('Invalid checkpoint location')
        models[step] = _policy(path)
        weights[str(step)] = hashlib.sha256(path.read_bytes()).hexdigest()
    directory.mkdir(exist_ok=False)
    sha = subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    _write(directory/'run.json', dict(source=args.source, commit=sha, steps=steps,
           weights=weights, seeds=seeds, periods=args.periods, seconds=args.seconds,
           threads=args.threads, workers=args.workers, dll_sha256=hashlib.sha256(dll.read_bytes()).hexdigest(),
           draw='uint32 seed from SeedSequence([178, scenario, zero-based period])'))
    deadline = start+args.seconds
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(_rollout, directory, dll, models[k], k, seed, args.periods, deadline)
                for seed in seeds for k in steps]
        episodes = [j.result() for j in jobs]
    summary = dict(episodes=episodes,complete=all(e['complete'] for e in episodes),
                   aggregate={},paired={})
    panels = {k:[e for e in episodes if e['step']==k] for k in steps}
    for k, panel in panels.items():
        if all(e['complete'] for e in panel):
            summary['aggregate'][str(k)] = _aggregate(panel)
    base = 0 if 0 in steps else steps[0]
    if str(base) in summary['aggregate']:
        for k in steps:
            if k!=base and str(k) in summary['aggregate']:
                summary['paired'][str(k)] = _compare(directory,directory,panels[base],panels[k])
    summary.update(seconds=monotonic()-start, base=base)
    _write(directory/'summary.json',summary)
    print(json.dumps({k:v for k,v in summary.items() if k!='episodes'}, allow_nan=False),flush=True)
    return summary
