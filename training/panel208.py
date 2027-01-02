"""Paired 900 s mechanism screens. Neither study is a learning result."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path
import time
import traceback

import numpy as np

from simulation.controls207 import DIRECT, choose
from simulation.feasible208 import check
from training.physical208 import (LIB, REQUEST_COLUMNS, context, evaluate,
                                  inventory, paired_metrics, save)
from training.trials208 import trials


SEEDS = tuple(range(208201, 208205))
SCREEN = ('whole', 'colocate', 'resource', 'cutbalance', 'fit', 'speed')
SEARCH = ('whole', 'portfolio', 'joint')
LIMITS = dict(budget=12, seconds=30, cpu_cap=120)
END = 900


def _generate(seed):
    from simulation.world208 import generate
    return generate(seed)


def _cell(job):
    path, sha, study, seed, kind = job
    folder = path/f'{seed}_{kind}_social'
    folder.mkdir()
    try:
        # Only the newly generated world in this exclusive panel directory.
        # No deployment, past report, probe or older system is loaded.
        with np.load(path/f'{seed}_world.npz', allow_pickle=False) as archive:
            w = dict(archive)
        if study == 'search' and kind in SEARCH:
            r = trials(w, seed, kind, folder, sha, end=END, **LIMITS)
            x = np.load(folder/'target.npy', allow_pickle=False)
        else:
            start = time.perf_counter()
            x = choose(context(w), kind, seed*10000)
            planning = time.perf_counter()-start
            np.save(folder/'target.npy', x, allow_pickle=False)
            r = evaluate(w, x, seed, kind, 'social', END, folder, sha)
            r['direct_seconds'] = planning
        if (r['target_sha'] != sha256(x.astype(np.uint8).tobytes()).hexdigest()
                or r['eligibility'] != 'legal' or r['relaxation']):
            raise ValueError('target or eligibility mismatch')
        with np.load(folder/'account.npz', allow_pickle=False) as rec:
            if not np.array_equal(x, rec['target']):
                raise ValueError('deployed target differs from the proposal')
        raw = np.load(folder/'requests.npy', mmap_mode='r', allow_pickle=False)
        if raw.shape != (r['all_requests'], len(REQUEST_COLUMNS)):
            raise ValueError('incomplete final request file')
        floor = float(raw[:, 8].sum(dtype=np.float64))
        if not np.isclose(floor, r['request_audit']['floor_sum_s'], rtol=1e-10, atol=1e-9):
            raise ValueError('different raw lower bound')
        # Post-decision diagnostics only. Never feed expected or realized
        # future workloads back into a trial or use them to select a layout.
        start = time.perf_counter()
        r.update(raw_floor_s=floor, feasibility={
            'stationary': check(w, x, kind == 'whole', window=False),
            'window': check(w, x, kind == 'whole', window=True)})
        r['feasibility_seconds'] = time.perf_counter()-start
        save(folder/'report.json', r)
        return r
    except Exception:
        failure = traceback.format_exc()
        (folder/'panel_failure.txt').write_text(failure, encoding='utf8')
        return dict(seed=seed, kind=kind, failure=failure)


def _budgets(rows, study):
    """Cross-arm forecast checks. These stamps never enter score aggregation."""
    stamps = {}
    records = []
    for r in rows:
        wanted = study == 'search' and r['kind'] in SEARCH
        if wanted != ('search' in r):
            raise ValueError('incorrect direct or search treatment')
        if not wanted:
            continue
        s, log = r['seed'], r['search']
        stamp = tuple(log['stamp'])
        n = LIMITS['budget']
        if (log['state'] != 'settled' or not log['within_cap']
                or log['budget'] != n or len(log['trials']) != n
                or log['cpu_cap'] != LIMITS['cpu_cap'] or log['cpu_seconds'] > log['cpu_cap']
                or log['trial_seconds'] != LIMITS['seconds'] or stamp[1] != log['trial_seconds']
                or stamp[3] != r['sha'] or stamp[0] <= 0 or stamp[0]*n != log['total_trial_requests']
                or log['key'] != s*10000 or log['trial_engine_seed'] != s*10000 + 1_000_000_000
                or log['eval_engine_seed'] != s+700_000_000 or stamp[2] == r['tape']
                or log['target_sha'] != r['target_sha']
                or log['chosen'] != min(range(n), key=lambda i: log['trials'][i]['ms'])
                or log['trials'][log['chosen']]['target_sha'] != r['target_sha']
                or any(t['state'] != 'settled' or tuple(t['stamp']) != stamp
                       for t in log['trials'])
                or stamps.setdefault(s, stamp) != stamp):
            raise ValueError('unpaired or invalid search budget')
        records.append(dict(seed=s, method=r['kind'], stamp=stamp,
                            cpu_seconds=log['cpu_seconds'], wall_seconds=log['wall_seconds'],
                            requests=log['total_trial_requests'], events=log['total_trial_events'],
                            chosen=log['chosen'], unique_targets=log['unique_targets']))
    return records


def _gates(scores, direct, floor_ms):
    """Use a single best direct method over the entire panel, never per-seed winners."""
    best = min(direct, key=lambda k: scores[k+'_social']['J'])
    o = scores['whole_social']['J']
    b = scores[best+'_social']['J']
    h = scores.get('joint_social')
    p = scores.get('portfolio_social')
    limits = dict(absolute=400., whole=.8*o, direct_relative=.85*b, direct_ms=b-30.)
    if p is not None:
        limits.update(portfolio_relative=.85*p['J'], portfolio_ms=p['J']-30.)
    lo = max(200., floor_ms/.85)
    hi = min(limits.values())
    necessary = dict(floor_ms=floor_ms, lower_ms=lo, upper_ms=hi, upper_sources_ms=limits,
                     conflict=lo > hi+1e-7,
                     conflicting_sources=[k for k, u in limits.items() if lo > u+1e-7],
                     scope='necessary conditions on the common arrivals and measured controls only')
    gates = dict(O=o, B=b, best_direct=best, H=None if h is None else h['J'],
                 P=None if p is None else p['J'], all_numeric_pass=None, checks=None,
                 interpretation='H is a non-learning proposal, long-run stability untested')
    if h is not None and p is not None:
        j = h['J']
        tests = dict(delay=200. <= j <= 400., wire=.15 <= h['wire_fraction'] <= .40,
                     whole_relative=j <= .80*o, direct_relative=j <= .85*b,
                     direct_ms=b-j >= 30., portfolio_relative=j <= .85*p['J'],
                     portfolio_ms=p['J']-j >= 30.)
        gains = {k:dict(ms=ref-j, fraction=(ref-j)/ref)
                 for k, ref in [('whole', o), ('direct', b), ('portfolio', p['J'])]}
        whole = scores['whole_social']
        gates.update(checks=tests, all_numeric_pass=all(tests.values()), gains=gains,
                     cpu_saved_ms=whole['cpu']-h['cpu'],
                     ingress_added_ms=h['ingress']-whole['ingress'],
                     middle_added_ms=h['middle']-whole['middle'])
    return gates, necessary


def _aggregate(rows, sha, study, cases):
    if any(r['sha'] != sha or r['horizon'] != END or r['mode'] != 'social'
           or r['relaxation'] or r['eligibility'] != 'legal' for r in rows):
        raise ValueError('unexpected evaluation stream or treatment')
    budgets = _budgets(rows, study)
    metrics = paired_metrics(rows, SEEDS, cases)
    floor = {}
    for r in rows:
        key = r['seed']
        pair = (r['request_audit']['floor_sha256'], r['raw_floor_s'], r['all_requests'])
        saved = floor.setdefault(key, pair)
        if saved[0] != pair[0] or not np.isclose(saved[1], pair[1], rtol=1e-10, atol=1e-9):
            raise ValueError('unpaired request lower bounds')
    q = sum(v[2] for v in floor.values())
    floor_ms = 1000.*sum(v[1] for v in floor.values())/q
    for k, mode in cases:
        group = [r for r in rows if r['kind'] == k]
        metrics[k+'_'+mode].update(
            finite_screen_all=all(r['stable'] for r in group),
            max_stationary_pressure=max(r['feasibility']['stationary']['pressure'] for r in group),
            max_window_pressure=max(r['feasibility']['window']['pressure'] for r in group))
    direct = [k for k, _ in cases if k in DIRECT]
    gates, necessary = _gates(metrics, direct, floor_ms)
    return dict(metrics=metrics, gates=gates, necessary=necessary, budgets=budgets,
                direct_methods=direct, requests_per_arm=q, formal_acceptance=False)


def panel(path, sha, jobs, study):
    """Generate fresh worlds, settle all arms, then report one paired study."""
    if study not in ('screen', 'search') or jobs < 1:
        raise ValueError((study, jobs))
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    if any(path.iterdir()):
        raise FileExistsError('use a fresh panel directory')
    arms = SCREEN if study == 'screen' else SEARCH + DIRECT
    cases = [(k, 'social') for k in arms]
    cfg = dict(sha=sha, study=study, seeds=SEEDS, arms=cases, jobs=jobs, horizon=END,
               dll=sha256(LIB.read_bytes()).hexdigest(), request_columns=REQUEST_COLUMNS,
               limits=LIMITS if study == 'search' else None,
               formal_acceptance=False, state='running')
    save(path/'run.json', cfg)
    start = time.perf_counter()
    try:
        for seed in SEEDS:
            w = _generate(seed)
            np.savez_compressed(path/f'{seed}_world.npz', **w)
            save(path/f'{seed}_resources.json', dict(sha=sha, **inventory(w, END)))
        tasks = [(path, sha, study, seed, k) for seed in SEEDS for k in arms]
        rows, failures = [], []
        with (nullcontext() if jobs == 1 else ProcessPoolExecutor(jobs)) as pool:
            for r in (map(_cell, tasks) if pool is None else pool.map(_cell, tasks)):
                if 'failure' in r:
                    failures.append(r)
                    print(r['seed'], r['kind'], 'FAILED', flush=True)
                else:
                    rows.append(r)
                    print(r['seed'], r['kind'], r['all_requests'], round(r['delay_ms'], 3), flush=True)
        if failures:
            cfg['failures'] = failures
            raise RuntimeError('incomplete panel, see run.json')
        cfg.update(_aggregate(rows, sha, study, cases), state='settled')
        for name, score in cfg['metrics'].items():
            print(name, *(round(score[k], 4) for k in ('J','cpu','wire_fraction')), flush=True)
        print(cfg['gates'], cfg['necessary'], flush=True)
    except Exception:
        cfg.update(state='incomplete', failure=traceback.format_exc())
        raise
    finally:
        cfg['seconds'] = time.perf_counter()-start
        save(path/'run.json', cfg)
    return cfg
