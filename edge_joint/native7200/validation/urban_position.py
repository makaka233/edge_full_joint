"""Locked same-count offline host comparisons for the urban inference study."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch

from edge_d.density_head import DensityHead
from edge_d.score_calibration import StartupScale
from edge_d.urban_graph import UrbanGraphPolicy, observe
from ..paths import PROJECT, RESULTS
from .environment_b import dump, table
from .environment_b_design import legal, resources, fees
from .environment_b_pair import H, S_FILE, S_SHA, require
from .urban_density_audit import ROOT as PREVIOUS
from .urban_graph_audit import fingerprint, identity
from .urban_graph_history import STUDY, RECEIPT_SHA, _sealed, load_prefix
from .urban_position_clocks import analyze
from .urban_position_paths import MODES, Paths, score_difference
from .urban_profile import city_profile
from .urban_review import CASES, HARDWARE
from .urban_score_audit import digest, matrix, read
from .urban_score_physics import _day, _runtime

ROOT = RESULTS/'URBAN_D_POSITION_20261213'
LOCK = 'f496e0866d3749273a0b2f9a0f07dc45756a2b317d0c974401c6154c578597a6'
ARMS = 'Q'+MODES
GROUPS = [(s, mode) for s in (13, 14) for mode in ('mean','sample')]
BUDGET = 42


def inputs():
    src = identity()
    here = Path(__file__).parent
    files = [*here.glob('urban_position*.py'), here/'urban_study.py',
             here/'urban_density_services.py', PROJECT/'research'/ROOT.name/'PROTOCOL.md']
    original = json.loads(_sealed(PREVIOUS/'receipt.json', LOCK))
    seals = original['evidence']
    old = json.loads(_sealed(PREVIOUS/'check/identity.json', seals['check/identity.json']))
    for name, stamp in old['source_sha256'].items():
        require(digest(PROJECT/name) == stamp, f'Source drift: {name}')
    src['source_sha256'].update(old['source_sha256'])
    src['source_sha256'].update({f.relative_to(PROJECT).as_posix():digest(f) for f in files})
    src.update(previous_sha256=LOCK, urban_sha256=RECEIPT_SHA)
    city = city_profile()
    receipt = json.loads(_sealed(STUDY/'receipt.json', RECEIPT_SHA))
    keys = receipt['hashes']
    base = str(HARDWARE)+'/scenario.json'
    require(city == json.loads(_sealed(STUDY/base, keys[base])), 'Different city')
    return src, city, receipt, seals


def history(city, receipt, day, key):
    (past,) = [(d, k) for d,k,t,v in city['urban']['reference_and_test'] if (t,v)==(day,key)]
    name = f'{HARDWARE}/prior_{past[0]}.json'
    prior = json.loads(_sealed(STUDY/name, receipt['hashes'][name]))
    require((prior['reference_day'], prior['reference_key']) == past and past[0]<day, 'History drift')
    counts = np.array(prior['counts_by_ap'][0], dtype=np.int64)
    return counts, dict(day=past[0], key=past[1], counts=counts.tolist(),
                        input_sha256=prior['sha256'][0], file_sha256=receipt['hashes'][name])


def reconstruct(seed, day, mode, seals, hw):
    name = f'check/s{seed}_day{day}_p0.json'
    original = json.loads(_sealed(PREVIOUS/name, seals[name]))
    hardware, hist, evidence = load_prefix(day, 0)
    require(hardware == hw and evidence == original['input'], 'Cold state mismatch')
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = UrbanGraphPolicy().eval()
    require(fingerprint(model)==original['model'], 'D identity drift')
    with torch.no_grad():
        scores = model.scores(observe(hw, **hist))
    scale = StartupScale.fit(scores)
    sample = mode == 'sample'
    actual = original['Q'][int(sample)]
    draw = 10000*seed+100*day if sample else None
    rng = torch.Generator().manual_seed(draw) if sample else None
    action = scale.propose(DensityHead(*resources(hw)), scores, 'B', generator=rng)
    latent = action.latent.numpy()
    require(draw == actual.get('key') and sha256(latent).hexdigest()==actual['latent_sha256']
            and action.solution.objective==actual['objective']
            and np.array_equal(action.solution.matrix, matrix(actual)), 'Q replication failure')
    return action.solution.matrix, latent, dict(draw=draw, model=original['model'],
                                               scores=actual['latent_sha256'], offset=scale.offset)


def plan(out, city, receipt, seals):
    started = time.perf_counter()
    groups, rows = [], []
    hw = city['hardware']
    for day, key in CASES:
        counts, past = history(city, receipt, day, key)
        paths = Paths(hw, counts)
        for seed, mode in GROUPS:
            q, latent, provenance = reconstruct(seed, day, mode, seals, hw)
            group = dict(day=day, key=key, seed=seed, mode=mode, history=past, **provenance, layouts={})
            for a in ARMS:
                x, trace = (q, []) if a=='Q' else paths.search(q, a)
                require(legal(x, hw), 'Illegal position')
                gap = score_difference(q, x, latent)
                vals = {k+'_ms':float(paths.score(x[None], k)[0]) for k in MODES}
                name = f's{seed}_{a}_{mode}'
                row = dict(day=day, key=key, arm=name, seed=seed, mode=mode, replicas=int(x.sum()),
                           holding=fees(x,x,hw)[0], **gap, **vals,
                           matrix_sha256=sha256(x).hexdigest())
                rows.append(row)
                group['layouts'][a] = dict(**row, steps=trace, matrix_hex=np.packbits(x).tobytes().hex())
                print('LOCK', day, name, gap['replaced'], round(vals['J_ms'],3),
                      row['matrix_sha256'], flush=True)
            groups.append(group)
            dump(out/f's{seed}_{day}_{mode}.json', group)
    table(out/'positions.csv', rows)
    dump(out/'plan.json', dict(status='verified', groups=len(groups), layouts=len(rows),
         seconds=time.perf_counter()-started, hashes={p.name:digest(p) for p in sorted(out.iterdir())}))


def select(folder, src, hw, seals):
    manifest = read(folder/'plan.json')
    expected = {'identity.json', 'positions.csv'} | {
        f's{s}_{d}_{m}.json' for d,_ in CASES for s,m in GROUPS}
    require(manifest['status']=='verified' and manifest['groups']==8 and manifest['layouts']==40
            and set(manifest['hashes'])==expected and all(digest(folder/p)==v
            for p,v in manifest['hashes'].items()), 'Incomplete or changed position audit')
    require(read(folder/'identity.json')['source_sha256']==src['source_sha256'], 'Study source drift')
    cases = {}
    for day, key in CASES:
        cases[day] = {}
        for seed, mode in GROUPS:
            group = read(folder/f's{seed}_{day}_{mode}.json')
            require((group['day'],group['key'],group['seed'],group['mode'])==(day,key,seed,mode)
                    and set(group['layouts'])==set(ARMS), 'Unregistered case')
            name = f'check/s{seed}_day{day}_p0.json'
            original = json.loads(_sealed(PREVIOUS/name, seals[name]))['Q'][int(mode=='sample')]
            q = matrix(original)
            require(group['scores']==original['latent_sha256'] and group['draw']==original.get('key')
                    and np.array_equal(matrix(group['layouts']['Q']),q), 'Different Q source')
            for a, item in group['layouts'].items():
                x = matrix(item)
                require(legal(x,hw) and np.array_equal(q.sum(1),x.sum(1))
                        and item['arm']==f's{seed}_{a}_{mode}' and item['q_gap_units']>=0,
                        'Physical support or score mismatch')
                cases[day][item['arm']] = x
    return cases


def pairs(rows):
    index = {(r['day'],r['arm']):r for r in rows}
    require(len(index)==len(rows)==BUDGET, 'Duplicate or missing replay')
    for day, key in CASES:
        for seed, mode in GROUPS:
            for a,b in ('CQ','NQ','JQ','UQ','JC','JN','JU'):
                t,r = [index[day,f's{seed}_{k}_{mode}'] for k in (a,b)]
                require(t['key']==r['key']==key and all(t[k]==r[k] for k in (
                    'request_sha256','main_external_sha256','arrived','replicas')), 'Unpaired input')
                gain = r['penalized_ms']-t['penalized_ms']
                ok = (gain >= 10 and t['reward_raw']>r['reward_raw'] and t['timeouts']<=r['timeouts']
                      and None not in (t['p99_completed_ms'],r['p99_completed_ms'])
                      and t['p99_completed_ms']<=r['p99_completed_ms'])
                yield dict(day=day,seed=seed,mode=mode,pair=a+b,passed=ok,saved_ms=gain,
                           same_matrix=t['matrix_sha256']==r['matrix_sha256'],
                           reward_gain=t['reward_raw']-r['reward_raw'],
                           timeout_delta=t['timeouts']-r['timeouts'],
                           p99_delta_ms=None if None in (t['p99_completed_ms'],r['p99_completed_ms'])
                           else t['p99_completed_ms']-r['p99_completed_ms'],
                           **{k+'_saved':r[k]-t[k] for k in
                              ('cpu','wireless','access','inter','penalty','holding')})


def replay(out, cases, city, receipt, seals, src):
    started = time.perf_counter()
    lib, weights, source = _runtime(receipt, city)
    name = 'physical/physical.json'
    old = json.loads(_sealed(PREVIOUS/name, seals[name]))
    require(old['status']=='PASS' and source==old['source'], 'S or DLL drift')
    original = {(r['day'],r['arm']):r for r in old['rows']}
    root = out/'physics'
    root.mkdir()
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(_day, root, day, key, cases[day], city, receipt, lib, weights.copy(), None)
                for day,key in CASES]
        results = [j.result() for j in jobs]
    rows = [r for records,_ in results for r in records]
    for r in rows:
        day, name = r['day'], r['arm']
        if name != 'ref':
            x = cases[day][name]
            require(sha256(x).hexdigest()==r['matrix_sha256'] and x.sum()==r['replicas']
                    and abs(fees(x,x,city['hardware'])[0]-r['holding'])<1e-10, 'Layout drift')
        require(abs(r['reward_raw']+.01*r['penalized_ms']+r['holding']+r['switch'])<1e-8,
                'Reward mismatch')
        if name=='ref' or '_Q_' in name:
            prior = original[day,name]
            require(all(prior[k]==r[k] for k in ('matrix_sha256','request_sha256','main_external_sha256',
                'ticks_sha256','hosts_sha256','terminal_sha256','timeouts','arrived','reward_raw',
                'completed_ms','penalized_ms','p99_completed_ms','holding')), 'Reference drift')
    require(digest(S_FILE)==S_SHA and len(rows)==BUDGET, 'Identity or budget error')
    paired = list(pairs(rows))
    table(out/'pairs.csv', paired)
    passed = {f'{p}_{m}':sum(t['passed'] for t in paired if t['pair']==p and t['mode']==m)
              for p in sorted({t['pair'] for t in paired}) for m in ('mean','sample')}
    dump(out/'physical.json',dict(status='PASS', commit=src['commit'], source=source, rows=rows,
         plan_sha256=src['plan_sha256'], training_updates=0, gs=len(rows), simulation_seconds=H,
         tail_seconds=1.50001, reference_checks=[v for _,v in results], pass_counts=passed,
         distinct_requests=sum(v[0]['arrived'] for v,_ in results),
         scored_requests=sum(r['arrived'] for r in rows), seconds=time.perf_counter()-started))
    analyze(out)
    print('MATCHED_POSITION_RESULTS',passed,flush=True)


def run(out, folder):
    torch.set_num_threads(1)
    require(out.parent==ROOT.resolve(), 'Fresh position output below '+str(ROOT))
    src, city, receipt, seals = inputs()
    if folder:
        folder = folder.resolve()
        require(folder.parent==out.parent, 'Unknown plan')
        cases = select(folder, src, city['hardware'], seals)
        del src['new_physical_gs']
        src.update(plan_sha256=digest(folder/'plan.json'), planned_gs=BUDGET)
    out.mkdir(exist_ok=False, parents=True)
    dump(out/'identity.json',src)
    if folder:
        replay(out, cases, city, receipt, seals, src)
    else:
        plan(out, city, receipt, seals)
