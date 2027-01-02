"""REBUILD207. Shared entry for independent systems, paired controls and learning."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import time
import traceback

import numpy as np

from simulation.build207 import LIB, ROOT
from simulation.compare205 import observe
from simulation.controls207 import DIRECT, choose, proposals
from simulation.physical205 import Engine, REQUEST_COLUMNS, summary
from simulation.support207 import support
from simulation.world207 import generate

STEP = 7200
DEV = tuple(range(207101, 207105))
HOLD = tuple(range(207201, 207205))
SEARCH = ('whole', 'portfolio', 'joint')
PROBE_SECONDS = 30
CPU_LIMIT = 10.  # CPU seconds per search action, never a simulation cut-off.


def save(path, obj):
    def native(v):
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, np.generic):
            return v.item()
        raise TypeError(type(v))
    path.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, default=native,
                               indent=2), encoding='utf8')


def revision():
    return subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()


def inventory(w, end):
    offsets = w['offset'][:-1]
    ram, ssd = w['ram'], w['ssd']
    def fit(r, s):
        return (r[:, None] <= ram) & (s[:, None] <= ssd)
    R, S = (np.add.reduceat(w[k], offsets) for k in ('r', 's'))
    whole = fit(R, S)
    each = np.logical_and.reduceat(fit(w['r'], w['s']), offsets, axis=0)
    rate = (w['demand'][:end//900]*w['scale'][:end//900]).sum(1).mean(0)
    load = np.add.reduceat(w['work'], offsets, axis=0)
    cap = w['cpu'][:end//300].mean(0)
    hz = w['demand'][:end//900].sum((1, 2)).mean()
    return dict(nodes=len(ram), services=len(R), stages=len(w['r']), bits=w['work'].size,
                service_names=w['names'], expected_hz=hz,
                users=w['users'].sum(), subscriptions=w['subs'].sum(),
                expected_work_median_node=rate@np.median(load, axis=1), capacity=cap.sum(),
                cpu_ratio_reference=rate@np.median(load, axis=1)/cap.sum(),
                ram_catalogs=ram.sum()/R.sum(), ssd_catalogs=ssd.sum()/S.sum(),
                whole_sites=whole.sum(1), whole_pairs=whole.sum(), pairs=whole.size,
                no_whole_node=(~whole.any(0)).sum(), each_but_not_whole=(each & ~whole).sum(),
                ssd_only_exclusions=((R[:, None] <= ram) & (S[:, None] > ssd)).sum(),
                expected_logical_mib=rate@np.add.reduceat(w['data'], offsets)/hz)


def search(o, method, key, budget, folder):
    """Same independently sampled forecast stream for all trials; no evaluation lookahead."""
    start = time.process_time()
    model = dict(o, cpu=np.tile(o['cpu'], (3, 1)), bw=np.tile(o['bw'], (3, 1)),
                 demand=o['rates'][None], scale=o['sizes'][None])
    trials, best, stamp = [], None, None
    for i, (tag, x) in enumerate(proposals(o, method, key, budget)):
        with closing(Engine(model, key+1_000_000_000, LIB, whole=method=='whole',
                            record=True)) as engine:
            rec = engine.run(x, PROBE_SECONDS, True)
            score = summary(rec, PROBE_SECONDS, model)
            np.savez(folder/f'trial_{i:03d}.npz', requests=engine.requests(), target=x)
        seen = (score['all_requests'], score['meta']['hash_hi'], score['meta']['hash_lo'])
        if stamp is not None and stamp != seen:
            raise ValueError('different exogenous trials')
        stamp = seen
        trials.append(dict(tag=tag, ms=score['delay_ms'], requests=seen[0],
                           stamp=seen, events=score['meta']['physical_events'],
                           gap=score['meta']['max_gap']))
        if best is None or score['delay_ms'] < best[0]:
            best = (score['delay_ms'], i, x.copy())
    spent = time.process_time()-start
    log = dict(trials=trials, chosen=best[1], cpu_seconds=spent, cpu_cap=CPU_LIMIT,
               trial_seconds=PROBE_SECONDS, within_cap=spent<=CPU_LIMIT)
    save(folder/'trials.json', log)
    if not log['within_cap']:
        raise RuntimeError('planning budget exceeded after settlement')
    return best[2], log


def episode(seed, steps, method, folder, sha, *, policy=None, train_agents='',
            trigger='periodic', budget=11, profile=False, screen=False):
    from simulation.account207 import audit
    if (steps < 1 or (screen and (steps != 1 or train_agents)) or budget < 1 or
            method not in DIRECT + SEARCH or trigger not in ('periodic', 'hold') or
            (train_agents and (policy is None or method in SEARCH or set(train_agents)-set('DST')))):
        raise ValueError('invalid control or horizon')
    start = time.perf_counter()
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    end = 900 if screen else STEP*steps
    info = dict(sha=sha, seed=seed, horizon=end, method=method, agents=train_agents,
                trigger=trigger, profile=profile, screen=screen, steps=0 if screen else steps,
                dll=sha256(LIB.read_bytes()).hexdigest(), request_columns=REQUEST_COLUMNS)
    save(folder/'run.json', info)
    try:
        w = generate(seed, (end+86399)//86400)
        np.savez_compressed(folder/'world.npz', **w)
        info['inventory'] = inventory(w, end)
        whole = method == 'whole'
        dispatch = policy.dispatch if 'S' in train_agents else None
        history, decisions = [], []
        x = counts = None
        link_rate = np.zeros_like(w['bw'][0])
        with closing(Engine(w, seed+700_000_000, LIB, whole=whole, record=True,
                            dispatch=dispatch, profile=profile)) as engine:
            for step in range(steps):
                t = step*STEP
                boundary = min(end, t+STEP)
                rec = engine.rec
                o = observe(w, t//300, x, counts, rec['refs'])
                o.update(backlog=rec['backlog'].copy(), open=int(rec['meta'][1]),
                         traffic=np.maximum(0., rec['traffic']-rec['sent']), link_rate=link_rate)
                base = rec['seen'].copy()
                traffic = rec['traffic'].copy()
                begin = time.perf_counter()
                install = step == 0 or (policy.trigger(o) if 'T' in train_agents
                                        else trigger == 'periodic')
                log = {}
                if install:
                    key = seed*10000+step
                    if 'D' in train_agents:
                        x = policy.deploy(o)
                    elif method in SEARCH:
                        path = folder/f'search_{step:03d}'
                        path.mkdir()
                        x, log = search(o, method, key, budget, path)
                    else:
                        x = choose(o, method, key)
                pinned = o['pinned']
                decisions.append(dict(start_s=t, requested=install, open=o['open'],
                    backlog_node_s=o['backlog'].sum(), outstanding_link_mib=o['traffic'].sum(),
                    pinned=int(pinned.sum()), copies=int(x.sum()),
                    ram_union=(w['r'] @ (x | pinned)).sum()/w['ram'].sum(),
                    ssd_union=(w['s'] @ (x | pinned)).sum()/w['ssd'].sum(),
                    seconds=time.perf_counter()-begin, search=log))
                for tick in range(t, boundary, 900):
                    rec = engine.run(x if tick==t and install else None, tick+900)
                    history.append({k: v.copy() for k, v in rec.items()})
                counts = (rec['seen']-base)/(boundary-t)
                link_rate = (rec['traffic']-traffic)/(boundary-t)
                save(folder/'progress.json', dict(until=boundary, open=rec['meta'][1],
                                                  decisions=decisions))
            rec = engine.run(None, end, True)
            raw = engine.requests()
            np.save(folder/'requests.npy', raw)
            history.append(rec)
            np.savez_compressed(folder/'account.npz',
                                **{k: np.stack([row[k] for row in history]) for k in rec})
            report = summary(rec, end, w)
            report.update(audit(w, x, rec, raw, end, whole=whole))
        report.update(info, decisions=decisions, raw_reward=-float(rec['stats'][:, 2].sum()),
                      seconds=time.perf_counter()-start)
        if screen and method in SEARCH:
            from simulation.capacity207 import capacity
            report['fluid'] = capacity(w, x, end, whole)
            report['including_lp_seconds'] = time.perf_counter()-start
        save(folder/'report.json', report)
        return report
    except Exception:
        (folder/'failure.txt').write_text(traceback.format_exc(), encoding='utf8')
        raise


def combine(groups):
    """Do not score missing cells, substitute stable subsets, or average system means."""
    rows = groups['joint']
    if not rows:
        raise ValueError('no systems')
    def identify(rr):
        return [(r['seed'], r['horizon'], r['tape'], r['all_requests'], r['sha'], r['dll'],
                 r['request_audit']['floor_sha256'])
                for r in rr]
    source = identify(rows)
    if len({r['seed'] for r in rows}) != len(rows):
        raise ValueError('duplicate system')
    total = sum(r['all_requests'] for r in rows)
    metrics = {}
    for arm in DIRECT+SEARCH:
        series = groups[arm]
        if (identify(series) != source or
                any(r['method'] != arm or r['agents'] or not r['meta']['numeric_pass'] for r in series)):
            raise ValueError('unpaired or invalid evidence')
        def avg(fn):
            return sum(fn(r)*r['all_requests'] for r in series)/total
        ms = {k: avg(lambda r: r['ms'][k]) for k in ('upload','cpu','ingress','middle','wire')}
        j = avg(lambda r: r['delay_ms'])
        metrics[arm] = dict(ms, J=j, wire_fraction=ms['wire']/j,
                            settled=len(series), stable_proxy=sum(int(r['stable']) for r in series),
                            max_gap=max(r['meta']['max_gap'] for r in series),
                            worst_s=max(r['longest_s'] for r in series),
                            seconds=sum(r['seconds'] for r in series),
                            planning_cpu_s=sum(d['search'].get('cpu_seconds', 0.)
                                               for r in series for d in r['decisions']))
    plans = []
    for arm in SEARCH:
        plans.append([[(d['search']['cpu_cap'], d['search']['trial_seconds'],
                        [t['stamp'] for t in d['search']['trials']]) for d in r['decisions']
                       if d['requested']] for r in groups[arm]])
    if not all(plans[0]) or plans[0] != plans[1] or plans[1] != plans[2]:
        raise ValueError('unequal trial budget or external stream')
    best = min(DIRECT, key=lambda arm: metrics[arm]['J'])
    h = metrics['joint']
    l = sum(r['floor_ms']*r['all_requests'] for r in rows)/total
    upper = {'target':400.}
    gate = dict(delay=200<=h['J']<=400, wire=.15<=h['wire_fraction']<=.4,
                stability_proxy=all(metrics[k]['stable_proxy']==len(rows) for k in SEARCH))
    for arm in ('whole',best,'portfolio'):
        m = metrics[arm]
        m['saving_ms'] = m['J']-h['J']
        m['saving_rel'] = m['saving_ms']/m['J']
        if arm == 'whole':
            upper[arm] = .80*m['J']
        else:
            upper[arm] = min(.85*m['J'], m['J']-30)
        gate[arm] = h['J'] <= upper[arm]
    low, high = max(200., l/.85), min(upper.values())
    return dict(metrics=metrics, requests_per_arm=total, best_direct=best,
                lower_ms=l, required_min_ms=low, allowable_max_ms=high, ceilings_ms=upper,
                incompatible=low>high, mechanism_checks=gate,
                cpu_saving_ms=metrics['whole']['cpu']-h['cpu'],
                extra_wire_ms=h['wire']-metrics['whole']['wire'],
                formal_acceptance=False)


def cell(job):
    s, steps, arm, path, sha, budget, screen = job
    return episode(s, steps, arm, path, sha, budget=budget, profile=True, screen=screen)


def panel(path, sha, jobs, budget, *, screen, steps, holdout):
    path.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    seeds = HOLD if holdout else DEV
    arms = SEARCH+DIRECT
    config = dict(sha=sha, seeds=seeds, arms=arms, jobs=jobs, budget=budget, screen=screen,
                  horizon=900 if screen else STEP*steps, state='running')
    save(path/'panel.json', config)
    tasks = [(s, steps, arm, path/f'{s}_{arm}', sha, budget, screen)
             for s in seeds for arm in arms]
    groups = {k: [] for k in arms}
    try:
        if jobs == 1:
            for r in map(cell, tasks):
                groups[r['method']].append(r)
                print(r['seed'],r['method'],r['all_requests'],round(r['delay_ms'],3),flush=True)
        else:
            with ProcessPoolExecutor(jobs) as pool:
                for r in pool.map(cell, tasks):
                    groups[r['method']].append(r)
                    print(r['seed'],r['method'],r['all_requests'],round(r['delay_ms'],3),flush=True)
        result = combine(groups)
        config.update(state='settled', **result)
    except Exception:
        config.update(state='incomplete', failure=traceback.format_exc())
        raise
    finally:
        save(path/'panel.json', dict(config, seconds=time.perf_counter()-start))


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('supply','screen','panel','episode','train'))
    parser.add_argument('label')
    parser.add_argument('--method', choices=DIRECT+SEARCH, default='resource')
    parser.add_argument('--agents', choices=('D','S','T','DS','DT','ST','DST'), default='D')
    parser.add_argument('--trigger', choices=('hold','periodic'), default='periodic')
    parser.add_argument('--steps', type=int, default=2)
    parser.add_argument('--seed', type=int, default=207101)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--budget', type=int, default=11)
    parser.add_argument('--updates', type=int, default=1)
    parser.add_argument('--batch', type=int, default=2)
    parser.add_argument('--eval-every', type=int, default=1)
    parser.add_argument('--holdout', action='store_true')
    args = parser.parse_args(argv)
    if not args.label.isascii() or not args.label.replace('_','').isalnum():
        parser.error('use an ASCII run label containing letters, digits or underscores')
    path = ROOT/args.label
    sha = revision()
    if args.command == 'supply':
        path.mkdir(parents=True, exist_ok=False)
        for seed in HOLD if args.holdout else DEV:
            w = generate(seed)
            data = support(w)
            save(path/f'{seed}.json',dict(sha=sha, seed=seed, **data, inventory=inventory(w,900)))
            print(seed, data['total_pressure'],data['critical_services'],data['critical_ratio'])
        return
    if args.command == 'train':
        from training.learn207 import train
        return train(path, sha, args.agents, args.seed, args.steps, args.updates,
                     args.batch, args.eval_every)
    if args.command == 'episode':
        report = episode(args.seed, args.steps, args.method, path, sha,
                         trigger=args.trigger, profile=True, budget=args.budget)
        print(report['all_requests'], report['delay_ms'])
        return
    screen = args.command == 'screen'
    panel(path, sha, args.jobs, args.budget, screen=screen, steps=1 if screen else args.steps,
          holdout=args.holdout)
