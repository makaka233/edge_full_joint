"""Physical crossover diagnostic on a precommitted asynchronous carrier.

python -B research/REBUILD187/shift.py --run shift --count 8 --workers 2 --mode 11 --candidates 2 --quantile median

No policy training or checkpoint loading. Scoring branches settle naturally,
then are discarded. Only the independent carrier advances the physical flow.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import re
from statistics import median
import sys
from time import monotonic

import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
PERIODS = 12
PROBES = (0, 3, 6, 9, 11)
LEVELS_MS = (2, 20, 50, 100)
ARMS = tuple(range(4))
MASKS = ('all', 'normal', 'broad')


def require(ok, detail):
    if not ok:
        raise ValueError(f'REBUILD187 shift: {detail}')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(array):
    return sha(np.ascontiguousarray(array).tobytes())


def state_digest(state):
    h = hashlib.sha256()
    for name, item in sorted(state.items()):
        x = np.asarray(item)
        require(not x.dtype.hasobject, name)
        h.update(f'{name} {x.shape} {x.dtype}\n'.encode())
        h.update(x.tobytes())
    return h.hexdigest()


def write(path, obj):
    with path.open('x', encoding='utf8') as output:
        json.dump(obj, output, indent=2, allow_nan=False)


def append(handle, row):
    handle.write(json.dumps(row, allow_nan=False, separators=(',', ':'))+'\n')
    handle.flush()


def score(world, x, start, state_hash, seed, t, arm, draw):
    # The absolute fork horizon can differ. All physical counters and the
    # complete observation at the fork must agree with the carrier.
    current = world.metrics()
    require(all(current[k] == v for k,v in start.items() if k != 'periods')
            and state_digest(world.observe()) == state_hash, (seed,t,arm,'fork'))
    action = np.ascontiguousarray(x, dtype=np.uint8)
    packed = np.packbits(action).tobytes()
    y = world.step(action)
    require(np.packbits(action).tobytes() == packed, 'action mutation')
    fresh = y['arrived']-start['arrived']
    n = fresh+start['pending']
    done = y['completed']-start['completed']
    terminal = arm is not None or t == PERIODS-1
    require(y['done'] == terminal and fresh > 0 and n == done+y['pending'], (seed,t,arm,'cohort'))
    charge = y['cost']
    total = charge+start['age']
    delay = y['delay']-start['delay']
    close = lambda a,b: math.isclose(a,b,rel_tol=3.e-8,abs_tol=.001)
    require(close(total,delay+y['age']) and close(charge,y['area']-start['area'])
            and close(charge,y['boundary_dwell'].sum()+y['tail']), (seed,t,arm,'cost'))
    if terminal:
        require(done == n and y['pending'] == 0 and y['age'] == 0
                and close(total,delay), (seed,t,arm,'incomplete settlement'))
    dwell = y['dwell']
    parts = [float(v.sum()) for v in (dwell[:704], dwell[704:2992], dwell[2992:])]
    require(close(sum(parts),charge), (seed,t,arm,'residence'))
    fp = world.fingerprint()
    return dict(seed=seed, index=t, arm=arm, draw=draw, state=state_hash, network=world.network_digest,
                factor=world.factor_digest, fingerprint=int(fp[0]), windows_sha256=digest(y['windows']),
                x_hex=packed.hex(), x_sha256=sha(packed), copies=int(action.sum()),
                new_arrivals=fresh, inherited=start['pending'], inherited_age_s=start['age'], n=n,
                cumulative_arrivals=y['arrived'], completed=done, boundary_pending=y['boundary_pending'],
                remaining=y['pending'], settled=terminal, request_s=charge, mean_s=charge/n,
                full_delay_s=delay if terminal else None, full_mean_s=delay/n if terminal else None,
                parts_s=parts, parts_ms=[1000*x/n for x in parts], tail_s=y['tail'],
                cpu_excess_s=float(y['queue'][:,:32].sum()), wire_excess_s=float(y['queue'][:,32:].sum()),
                ending_age_s=y['age'], elapsed_sim_s=y['time']-start['time'])


def scenario(plan, actor, world, pool, workers, rows, carriers):
    seed = plan['seed']
    initial = world.observe()
    actions = [actor.draw(initial,d)['x'] for d in plan['matrix_seeds']]
    matrices = [np.packbits(x).tobytes().hex() for x in actions]
    out = {}
    for t,draw in enumerate(plan['carrier_seeds']):
        start, state = world.metrics(), world.observe()
        require(start['t'] == t and not start['done'], (seed,t,'clock'))
        sid = state_digest(state)
        carry = actor.draw(state,draw)['x']  # fixed before any counterfactual result
        trials = []
        if t in PROBES:
            # Limit live fork memory as well as the number of simultaneous native calls.
            for first in range(0,len(ARMS),workers):
                with ExitStack() as stack:
                    group = ARMS[first:first+workers]
                    copies = [stack.enter_context(world.fork(periods=t+1)) for _ in group]
                    futures = [pool.submit(score,w,actions[i],start,sid,seed,t,i,plan['matrix_seeds'][i])
                               for i,w in zip(group,copies)]
                    wait(futures)
                    trials.extend(f.result() for f in futures)
            require([r['x_hex'] for r in trials] == matrices, (seed,t,'deployment drift'))
        actual = score(world,carry,start,sid,seed,t,None,draw)
        append(carriers,actual)
        if trials:
            for r in trials:
                for key in ('state','network','factor','fingerprint','windows_sha256','cumulative_arrivals',
                            'new_arrivals','inherited','inherited_age_s','n'):
                    require(r[key] == actual[key], (seed,t,key,'unmatched inputs'))
                append(rows,r)
            out[t] = trials
            print(seed,t,'ms',[round(1000*r['mean_s'],3) for r in trials],
                  'pending',[r['boundary_pending'] for r in trials], flush=True)
    require(tuple(out) == PROBES and world.metrics()['done'] and world.metrics()['pending'] == 0,
            (seed,'unfinished carrier'))
    return out, dict(seed=seed, distinct_matrices=len(set(matrices)), carrier=world.metrics())


def keep(r, mask):
    if mask == 'all':
        return True
    if mask == 'normal':
        return r['boundary_pending'] <= 300 and r['mean_s'] < 2.
    require(mask == 'broad', mask)
    return r['boundary_pending'] <= 1000 and r['mean_s'] <= 5.


def describe(values):
    return dict(count=len(values), minimum=min(values), median=median(values), maximum=max(values)) if values else None


def hindsight(grid, times, arms):
    """Exactly the same actions and states on both sides. No repeated reweighting."""
    if len(arms) < 2 or not times:
        return None
    totals = {i:math.fsum(grid[t][i]['request_s'] for t in times) for i in arms}
    best = min(totals,key=totals.get)
    winners = [min(arms,key=lambda i:grid[t][i]['request_s']) for t in times]
    adaptive = math.fsum(grid[t][i]['request_s'] for t,i in zip(times,winners))
    n = sum(grid[t][arms[0]]['n'] for t in times)
    fixed = totals[best]
    return dict(times=times, arms=arms, n=n, best_fixed_arm=best, best_by_time=winners,
                fixed_request_s=fixed, by_time_request_s=adaptive,
                fixed_ms=1000*fixed/n, by_time_ms=1000*adaptive/n,
                gap_ms=1000*(fixed-adaptive)/n, gain_pct=100*(fixed-adaptive)/fixed)


def paired(seed, grid, eligible, a, b):
    times = [t for t in PROBES if a in eligible[t] and b in eligible[t]]
    delta = [1000*(grid[t][a]['request_s']-grid[t][b]['request_s'])/grid[t][a]['n'] for t in times]
    lo = delta.index(min(delta)) if delta else None
    hi = delta.index(max(delta)) if delta else None
    flips = [d for d in LEVELS_MS if delta and delta[lo] <= -d and delta[hi] >= d]
    return dict(seed=seed, a=a, b=b, times=times, a_minus_b_ms=delta, reversals_ms=flips,
                strongest_a_win=times[lo] if delta and delta[lo]<0 else None,
                strongest_b_win=times[hi] if delta and delta[hi]>0 else None)


def summarize_oracles(items):
    comparable = [i for i in items if i is not None]
    n = sum(i['n'] for i in comparable)
    if not n:
        return None
    fixed = math.fsum(i['fixed_request_s'] for i in comparable)
    adaptive = math.fsum(i['by_time_request_s'] for i in comparable)
    return dict(scenes=len(comparable), multi_time_scenes=sum(len(i['times'])>=2 for i in comparable),
                periods=sum(len(i['times']) for i in comparable), n=n, fixed_ms=1000*fixed/n,
                by_time_ms=1000*adaptive/n, gap_ms=1000*(fixed-adaptive)/n,
                gain_pct=100*(fixed-adaptive)/fixed, gaps_ms=describe([i['gap_ms'] for i in comparable]))

def analyze(results, mask):
    scenes, comparisons, intervals, selected = [], [], [], []
    for seed,grid in results.items():
        eligible = {t:[i for i in ARMS if keep(grid[t][i],mask)] for t in PROBES}
        for t,arms in eligible.items():
            sample = [grid[t][i] for i in arms]
            selected.extend(sample)
            values = [1000*r['mean_s'] for r in sample]
            intervals.append(dict(seed=seed, index=t, arms=arms, costs_ms=values,
                                  spread_ms=max(values)-min(values) if len(values)>=2 else None))
        pairs = [paired(seed,grid,eligible,a,b) for a,b in combinations(ARMS,2)]
        comparisons.extend(pairs)
        complete_times = [t for t in PROBES if len(eligible[t]) == len(ARMS)]
        common = [a for a in ARMS if all(a in eligible[t] for t in PROBES)]
        scenes.append(dict(seed=seed, eligible=eligible, comparisons=pairs,
                           all_four=hindsight(grid,complete_times,ARMS),
                           all_times=hindsight(grid,PROBES,common)))
    n = sum(r['n'] for r in selected)
    deltas = [abs(v) for q in comparisons for v in q['a_minus_b_ms']]
    spreads = [r['spread_ms'] for r in intervals if r['spread_ms'] is not None]
    comparable = [q for q in comparisons if len(q['times'])>=2]
    levels = {}
    for d in LEVELS_MS:
        flips = [q for q in comparable if d in q['reversals_ms']]
        levels[str(d)] = dict(pair_times_ge=sum(x>=d for x in deltas),
                              states_spread_ge=sum(x>=d for x in spreads),
                              reversed_pairs=len(flips), scenes_with_reversal=len({q['seed'] for q in flips}),
                              witnesses=[[q['seed'], q['a'], q['b']] for q in flips])
    return dict(observations=len(selected), n=n, states=len(intervals),
                comparable_states=len(spreads), four_arm_states=sum(len(r['arms']) == 4 for r in intervals),
                mean_ms=1000*math.fsum(r['request_s'] for r in selected)/n if n else None,
                full_ms=1000*math.fsum(r['full_delay_s'] for r in selected)/n if n else None,
                parts_ms=[1000*math.fsum(r['parts_s'][j] for r in selected)/n for j in range(3)] if n else None,
                severe=sum(r['boundary_pending']>10000 for r in selected),
                peak=max((r['boundary_pending'] for r in selected),default=None),
                state_spread_ms=describe(spreads), absolute_pair_gap_ms=describe(deltas),
                possible_scene_pairs=len(comparisons), comparable_scene_pairs=len(comparable),
                eligible_scenes_for_reversal=len({q['seed'] for q in comparable}),
                thresholds_ms=levels, all_four=summarize_oracles([r['all_four'] for r in scenes]),
                all_times=summarize_oracles([r['all_times'] for r in scenes]),
                intervals=intervals, scenes=scenes)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', required=True)
    p.add_argument('--count', type=int, default=8, choices=range(1,9))
    p.add_argument('--workers', type=int, default=2, choices=range(1,5))
    p.add_argument('--mode', type=int, default=11)
    p.add_argument('--candidates', type=int, default=2)
    p.add_argument('--quantile', choices=['median','p25','p75'], default='median')
    p.add_argument("--runtime", choices=["compiler","avx2","mixed"],default="mixed")
    args = p.parse_args()
    if not re.fullmatch(r'[a-zA-Z0-9_-]+',args.run):
        p.error('Use a simple, new run directory name')

    import torch
    from agents.policy185 import Actor
    from simulation.catalog187 import table187
    from training.flow187 import World, ROOT, engine
    from training.run178 import uniform_seed

    folder = ROOT/args.run
    require(ROOT.resolve() == (PROJECT/'runs'/'results'/'REBUILD187').resolve()
            and folder.resolve().parent == ROOT.resolve(), folder)
    if folder.exists():
        raise FileExistsError(folder)
    table = table187(runtime=args.runtime,candidates=args.candidates,quantile=args.quantile)
    plans = [dict(seed=seed, matrix_seeds=[uniform_seed(187,seed,i,0) for i in ARMS],
                  carrier_seeds=[uniform_seed(187,seed,t,1) for t in range(PERIODS)])
             for seed in range(187101,187101+args.count)]
    draws = [s for plan in plans for s in plan['matrix_seeds']+plan['carrier_seeds']]
    require(len(draws) == len(set(draws)), 'draw collision')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(187061)
    actor = Actor('graph','uniform').eval()
    dll = engine()
    folder.mkdir()
    files = ('agents/policy185.py','training/flow187.py','training/run178.py','simulation/catalog185.py')
    meta = dict(config=vars(args), probes=PROBES, periods=PERIODS, plans=plans,
                actor_seed=187061, actor='graph/uniform', dll=dll.name, dll_sha256=sha(dll.read_bytes()),
                table_sha256=digest(table), script_sha256=sha(Path(__file__).read_bytes()),
                sources={k:sha((PROJECT/k).read_bytes()) for k in files})
    write(folder/'run.json',meta)
    start = monotonic()
    results, carriers = {}, []
    with (folder/'rows.jsonl').open('x',encoding='utf8') as rows, \
         (folder/'carrier.jsonl').open('x',encoding='utf8') as trace, \
         ThreadPoolExecutor(max_workers=args.workers) as pool:
        for plan in plans:
            seed = plan['seed']
            with World(dll,seed,PERIODS,mode=args.mode,table=table) as world:
                grid, observed = scenario(plan,actor,world,pool,args.workers,rows,trace)
            results[seed] = grid
            carriers.append(observed)
    stats = {mask:analyze(results,mask) for mask in MASKS}
    notes = dict(
        design='The same four matrices per seed are replayed at every probe. Uniform free decisions '
               'do not imply uniform sampling over feasible matrices. No training or action selection.',
        population='n = new arrivals plus inherited population. Counts across held-out forks overlap.',
        cost='Primary is residence after the fork through settlement / n. Full adds prior age once. '
             'Both imply identical pair differences. Carrier mean_s is an interval cost until the final drain.',
        parts='CPU, directed links, access. Excess residence before drain and tail are already included.',
        all='All probes and arms, with no failure exclusions.',
        normal='Both arms must have <=300 pending before drain and mean_s <2.',
        broad='Both arms must have <=1000 pending before drain and mean_s <=5.',
        comparisons='Each distinct unordered arm pair within a seed counts once. A reversal at d ms '
                    'requires two different probe times with signed differences >=d and <=-d. '
                    'Each pair uses all times at which both arms pass the stated diagnostic.',
        all_four='Use only probe times with all four eligible arms. Compare the single best fixed arm '
                 'within each seed to the best arm at each probe, weighting by n. One time implies zero gap.',
        all_times='Alternate diagnostic: use all five times with the same intersection of eligible arms. '
                  'Report only seeds with at least two such arms.',
        limits='These hindsight minima are descriptive only. The branches do not form a continuous '
               'alternative policy. Neither learning nor generalization can be inferred.')
    output = dict(**meta, complete=True, seconds=monotonic()-start, scoring_deployments=args.count*20,
                  carrier_deployments=args.count*PERIODS, carriers=carriers, **stats, notes=notes,
                  files={name:sha((folder/name).read_bytes()) for name in ('run.json','rows.jsonl','carrier.jsonl')})
    write(folder/'summary.json',output)
    for key,summary in stats.items():
        print(key,'states',summary['comparable_states'],'pairs',summary['comparable_scene_pairs'],
              'reversals',{d:r['reversed_pairs'] for d,r in summary['thresholds_ms'].items()},
              'all_four',summary['all_four'],flush=True)
    print(folder/'summary.json',flush=True)


if __name__ == '__main__':
    main()
