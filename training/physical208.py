"""Paired physical studies. Only closed request streams are comparable."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing, nullcontext
from hashlib import sha256
from pathlib import Path
import time
import traceback

import numpy as np

from simulation.build208 import LIB, ROOT
from simulation.compare205 import observe
from simulation.controls207 import choose
from simulation.physical205 import Engine, REQUEST_COLUMNS, summary
from simulation.account207 import audit
from simulation.support207 import support
from simulation.world207 import generate
from training.physical207 import DEV, revision, save, inventory

POPULATION = tuple(range(208001, 208129))
SCHEDULERS = ('eta', 'social')
DIAGNOSTIC = ('whole', 'colocate', 'relaxed')


def population(path, sha):
    rows = []
    for seed in POPULATION:
        w = generate(seed)
        row = support(w)
        row.update(seed=seed, sha=sha, services=len(w['names']), nodes=len(w['ram']),
                   bits=w['work'].size, no_whole=bool(np.any(row['whole_sites']==0)),
                   blocked_total=bool(row['total_pressure']>1),
                   work_s=np.sum(w['reference_seconds']*w['base'].sum(0)[w['biz']]),
                   assignments=w['work'].size)
        rows.append(row)
        save(path/f'system_{seed}.json',row)
    n = len(rows)
    z = 1.95996398454
    frac = sum(int(r['blocked']) for r in rows)/n
    centre = (frac + z*z/(2*n))/(1+z*z/n)
    half = z*np.sqrt(frac*(1-frac)/n+z*z/(4*n*n))/(1+z*z/n)
    result = dict(sha=sha, systems=n, seeds=POPULATION,
        blocked=sum(int(r['blocked']) for r in rows),
        no_whole=sum(int(r['no_whole']) for r in rows),
        blocked_total=sum(int(r['blocked_total']) for r in rows),
        blocked_share=frac, wilson95=[centre-half,centre+half],
        blocked_request_weight=sum(r['expected_hz'] for r in rows if r['blocked'])/
                               sum(r['expected_hz'] for r in rows),
        percentiles=[5,50,95],
        distributions={k:np.percentile([r[k] for r in rows],[5,50,95]) for k in
                       ('bits','services','nodes','expected_hz','total_pressure')})
    save(path/'population.json',result)
    print(result, flush=True)


def context(w):
    o = observe(w,0)
    o.update(backlog=np.zeros(len(w['ram'])),open=0,
             traffic=np.zeros_like(o['bw']),link_rate=np.zeros_like(o['bw']))
    return o


def evaluate(w, x, seed, kind, mode, end, folder, sha):
    """No invalid placement may be counted as a legal policy."""
    if mode not in SCHEDULERS:
        raise ValueError(mode)
    ideal = kind == 'relaxed'
    whole = kind == 'whole'
    start = time.perf_counter()
    with closing(Engine(w,seed+700_000_000,LIB,record=True,whole=whole,profile=True,
                        social=mode=='social',ideal=ideal)) as e:
        rec = e.run(x,end,True)
        raw = e.requests()
        np.save(folder/'requests.npy',raw)
        np.savez_compressed(folder/'account.npz',**rec)
        report = summary(rec,end,w)
        if bool(rec['meta'][29])!=ideal or bool(rec['meta'][28])!=(mode=='social'):
            raise ArithmeticError('engine mode mismatch')
        if ideal:
            if not x.all():
                raise ArithmeticError('relaxation must enable all sites')
            # Audit only. The real world sent to the engine is unchanged.
            check = dict(w,ram=np.full_like(w['ram'],w['r'].sum()+1.),
                         ssd=np.full_like(w['ssd'],w['s'].sum()+1.))
        else:
            check = w
        report.update(audit(check,x,rec,raw,end,whole=whole))
    report.update(seed=seed,kind=kind,mode=mode,relaxation=ideal,
                  eligibility='diagnostic only' if ideal else 'legal',
                  sha=sha, horizon=end, seconds=time.perf_counter()-start,
                  target_sha=sha256(x.astype(np.uint8).tobytes()).hexdigest(),
                  raw_reward=-float(rec['stats'][:,2].sum()))
    if ideal:
        for k in ('scarcity','last_deployment','light'):
            report.pop(k,None)
    save(folder/'report.json',report)
    return report


def diagnostic(job):
    path, sha, seed, kind, mode = job
    folder = path/f'{seed}_{kind}_{mode}'
    folder.mkdir()
    try:
        w = generate(seed)
        x = (np.ones_like(w['work'],bool) if kind=='relaxed' else
             choose(context(w),'colocate',seed*10000))
        return evaluate(w,x,seed,kind,mode,900,folder,sha)
    except Exception:
        (folder/'failure.txt').write_text(traceback.format_exc(),encoding='utf8')
        raise


def paired_metrics(rows, seeds, cases):
    by_case = {case:{} for case in cases}
    stamps, targets = {}, {}
    for r in rows:
        arm = (r['kind'],r['mode'])
        s = r['seed']
        if s in by_case[arm] or s not in seeds or not r['meta']['numeric_pass'] or r['meta']['open']:
            raise ValueError('duplicate, missing or invalid cell')
        if (arm[0]=='relaxed')!=r['relaxation']:
            raise ValueError('incorrect resource treatment')
        stamp = (r['all_requests'],r['horizon'],r['tape'],r['sha'],
                 r['meta']['hash_hi'],r['meta']['hash_lo'])
        if stamps.setdefault(s,stamp)!=stamp:
            raise ValueError('unpaired arrivals')
        if 'search' not in r:
            key = (s,'colocate' if arm[0]=='whole' else arm[0])
            if targets.setdefault(key,r['target_sha'])!=r['target_sha']:
                raise ValueError('different static control')
        by_case[arm][s] = r
    result = {}
    for case, group in by_case.items():
        if set(group)!=set(seeds):
            raise ValueError('incomplete score')
        q = sum(r['all_requests'] for r in group.values())
        def avg(fn):
            return sum(r['all_requests']*fn(r) for r in group.values())/q
        fields = {k:avg(lambda r:r['ms'][k]) for k in
                  ('upload','cpu','solo_cpu','wire','ingress','middle')}
        delay = avg(lambda r:r['delay_ms'])
        fields.update(J=delay,q=q,wire_fraction=fields['wire']/delay,
                      cpu_competition=fields['cpu']-fields['solo_cpu'],
                      remote_mib=sum(r['flow']['remote_mib'] for r in group.values())/q,
                      worst_s=max(r['longest_s'] for r in group.values()),
                      max_gap=max(r['meta']['max_gap'] for r in group.values()),
                      peak=max(r['meta']['peak'] for r in group.values()),
                      max_drain_s=max(r['meta']['drain_s'] for r in group.values()),
                      milliseconds_by_system=[group[s]['delay_ms'] for s in seeds],
                      seconds=sum(r['seconds'] for r in group.values()),
                      relaxation=case[0]=='relaxed')
        result['_'.join(case)] = fields
    return result


def panel(path, sha, jobs, study):
    cases = [(k,m) for k in DIAGNOSTIC for m in SCHEDULERS]
    worker = diagnostic
    cfg = dict(sha=sha,study=study,seeds=DEV,arms=cases,jobs=jobs,horizon=900,
               dll=sha256(LIB.read_bytes()).hexdigest(),request_columns=REQUEST_COLUMNS,
               formal_acceptance=False,state='running')
    save(path/'run.json',cfg)
    start = time.perf_counter()
    try:
        for seed in DEV:
            w = generate(seed)
            np.savez_compressed(path/f'{seed}_world.npz',**w)
            save(path/f'{seed}_resources.json',dict(sha=sha,**inventory(w,900)))
        tasks = [(path,sha,seed,k,m) for seed in DEV for k,m in cases]
        rows = []
        with (nullcontext() if jobs==1 else ProcessPoolExecutor(jobs)) as pool:
            for r in (map(worker,tasks) if pool is None else pool.map(worker,tasks)):
                rows.append(r)
                print(r['seed'],r['kind'],r['mode'],r['all_requests'],round(r['delay_ms'],3),flush=True)
        cfg.update(metrics=paired_metrics(rows,DEV,cases),state='settled')
        for name, r in cfg['metrics'].items():
            print(name, *(round(r[key],3) for key in
                          ('J','cpu','solo_cpu','middle','wire_fraction')),flush=True)
    except Exception:
        cfg.update(state='incomplete',failure=traceback.format_exc())
        raise
    finally:
        save(path/'run.json',dict(cfg,seconds=time.perf_counter()-start))


def main(argv=None):
    parser=argparse.ArgumentParser()
    parser.add_argument('study',choices=('population','diagnostic','fleet','screen','search'))
    parser.add_argument('label')
    parser.add_argument('--jobs',type=int,default=4)
    args = parser.parse_args(argv)
    if not args.label.isascii() or not args.label.replace('_','').isalnum() or args.jobs<=0:
        parser.error('use a unique label with letters, digits, underscores and positive jobs')
    path = ROOT/args.label
    path.mkdir(parents=True,exist_ok=False)
    sha = revision()
    if args.study=='population':
        return population(path,sha)
    if args.study=='fleet':
        from training.fleet208 import inspect
        return inspect(path,sha,POPULATION)
    if args.study in ('screen','search'):
        from training.panel208 import panel as paired
        return paired(path,sha,args.jobs,args.study)
    return panel(path,sha,args.jobs,args.study)
