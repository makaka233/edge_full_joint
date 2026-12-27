"""Audit scored REBUILD178 files without launching a simulator or loading any policy."""
import argparse
import hashlib
import json
import math
from pathlib import Path, PureWindowsPath

import numpy as np

from training.assess178 import compare_runs
from training.flow178 import ROOT


def require(condition, message):
    if not condition:
        raise ValueError(message)


def child(parent, name):
    file = parent / name
    require(file.resolve().parent == parent.resolve() and file.name == name,
            f'Unexpected path {name!r}')
    return file


def read(file):
    return json.loads(file.read_text('utf8'))


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def same(a, b, where):
    require(math.isclose(a, b, rel_tol=3.e-8, abs_tol=1.e-4),
            f'Accounting mismatch {where}: {a}, {b}')


def metrics(placements, backlog, arrivals, completed, costs):
    """Each element is one ordinary physical deployment, including the last one."""
    x = np.asarray(placements)
    n = len(x)
    require(arrivals > 0 and completed == arrivals, 'Incomplete scored requests')
    require(x.shape == (n, 22, 32) and np.isin(x, [0, 1]).all() and x.any(2).all(),
            'Invalid or uncovered placement')
    require(len(backlog) == n and min(backlog) >= 0, 'Invalid pending counts')
    count = x.sum(2).astype(int)
    totals = count.sum(1)
    single = count == 1
    same(costs['request_s'], sum(costs[k] for k in ('cpu_s','wire_s','access_s')), 'cost sum')
    return dict(periods=n, arrived=int(arrivals), completed=int(completed),
                request_seconds=costs, mean_s=costs['request_s']/arrivals,
                mean_cpu_s=costs['cpu_s']/arrivals, mean_wire_s=costs['wire_s']/arrivals,
                mean_access_s=costs['access_s']/arrivals, mean_tail_s=costs['tail_s']/arrivals,
                peak_pending=int(max(backlog)), pending_median=float(np.median(backlog)),
                pending_gt_10000=int(np.count_nonzero(np.asarray(backlog) > 10000)),
                replica_mean=float(totals.mean()), replica_min=int(min(totals)),
                replica_median=float(np.median(totals)), replica_max=int(max(totals)),
                replica_histogram={str(v):int((totals == v).sum()) for v in np.unique(totals)},
                stage_replica_mean=count.mean(0).tolist(),
                stage_single_rate=single.mean(0).tolist(),
                single_stage_count_mean=float(single.sum(1).mean()),
                single_stage_rate=float(single.mean()),
                per_matrix_single_stage_rate=single.mean(1).tolist())


def costs_from_dwell(d, tail):
    return dict(request_s=float(d.sum()), cpu_s=float(d[..., :704].sum()),
                wire_s=float(d[..., 704:2992].sum()), access_s=float(d[..., 2992:].sum()),
                tail_s=float(np.sum(tail)))


def total_cost(groups):
    return {k:math.fsum(c[k] for c in groups) for k in groups[0]}


def train_block(folder, rows, config):
    x, pending, areas = [], [], []
    for r in rows:
        periods=config['periods']
        if config.get('route') and r['step'] % 8 == 0:
            periods*=3
        require(r.get('periods',periods)==periods, 'Unexpected horizon')
        n=config['lanes']*periods
        with np.load(child(folder,r['trace']), allow_pickle=False) as f:
            terminal = f['y_done'].astype(bool)
            require(np.array_equal(terminal, (np.arange(n)+1) % periods == 0),
                    'Bad terminal positions')
            require(int(f['y_arrived'][terminal].sum()) == r['arrivals']
                    and int(f['y_completed'][terminal].sum()) == r['completed']
                    and np.all(f['y_pending'][terminal] == 0), 'Bad training settlement')
            placement = f['action_x']
            require(len(placement) == n == r['length'], 'Missing training periods')
            require((placement.transpose(0,2,1)@f['s_stages'][:,:,6:8]
                     <=f['s_nodes'][:,:,1:3]).all(),'Infeasible training result')
            actions=f['action_actions']
            start=0
            for mat,length in zip(placement,f['length']):
                part=actions[start:start+length]
                require(part[-1]==704 and np.array_equal(np.sort(part[:-1]),np.flatnonzero(mat)),
                        'Wrong training matrix')
                start+=length
            require(start==len(actions) and len(f['length'])==n,'Action trace length')
            x.extend(placement)
            pending.extend(f['y_boundary_pending'])
            area = costs_from_dwell(f['y_dwell'],f['y_tail'])
            same(area['request_s'],f['y_delay'][terminal].sum(), 'training delay')
            same(area['request_s']/r['arrivals'],r['mean_s'],'training mean')
            require(0 <= r['replay'] <= 1.e-7,'Probability replay mismatch')
            areas.append(area)
    return dict(first=rows[0]['step'], last=rows[-1]['step'],
                seconds=math.fsum(r['seconds'] for r in rows),
                collection_s=math.fsum(r['collection'] for r in rows),
                replay_max=max(r['replay'] for r in rows),
                **metrics(x,pending,sum(r['arrivals'] for r in rows),
                          sum(r['completed'] for r in rows),total_cost(areas)))


def evaluate(folder, source, step, dll_hash):
    info, summary = read(folder/'run.json'),read(folder/'summary.json')
    weight_hash = sha(child(source, f'step_{step:04d}.pt'))
    require(info['source'] == source.name and info['steps'] == [step] and
            info['weights'][str(step)] == weight_hash and info['dll_sha256'] == dll_hash,
            f'Wrong policy or DLL in {folder.name}')
    require(summary['complete'] and all(e['complete'] for e in summary['episodes'])
            and sorted(e['seed'] for e in summary['episodes']) == sorted(info['seeds']),
            f'Incomplete {folder.name}')
    scenarios = []
    matrices, boundaries, costs = [], [], []
    for ep in summary['episodes']:
        events = [json.loads(s) for s in child(folder,ep['log']).read_text('utf8').splitlines()]
        n = len(events)
        require(n == ep['periods'] == info['periods'] and ep['step']==step and
                [r['settled'] for r in events] == [False]*(n-1)+[True]
                and events[-1]['pending']==ep['pending']==0, 'Truncated stream')
        x, pending, groups = [], [], []
        for r in events:
            with np.load(child(folder,r['trace']),allow_pickle=False) as f:
                require(f['fingerprint'].dtype == np.uint64 and
                        int(f['fingerprint'][0]) == r['input_hash'] and int(f['draw']) == r['draw'],
                        'Random stream mismatch')
                placement = f['x']
                require(placement.sum() == r['replicas'], 'Replica count mismatch')
                d = costs_from_dwell(f['dwell'], f['tail'])
                for k in d:
                    same(d[k],r[k],k)
                x.append(placement)
                pending.append(r['boundary_pending'])
                groups.append(d)
        area = total_cost(groups)
        for k in area:
            same(area[k],ep[k],k)
        require(ep['arrived']==events[-1]['arrived'] and ep['completed']==events[-1]['completed'],
                'Arrival mismatch')
        val = metrics(x,pending,ep['arrived'],ep['completed'],area)
        same(val['mean_s'],ep['mean_s'],'episode')
        scenarios.append(dict(seed=ep['seed'], seconds=ep['seconds'], **val))
        matrices.extend(x)
        boundaries.extend(pending)
        costs.append(area)
    all_scenes = metrics(matrices,boundaries,sum(s['arrived'] for s in scenarios),
                         sum(s['completed'] for s in scenarios),total_cost(costs))
    same(all_scenes['mean_s'],summary['aggregate'][str(step)]['mean_s'],'panel')
    return dict(run=folder.name,step=step,commit=info['commit'],weights=weight_hash,
                seconds=summary['seconds'], scenarios=scenarios, aggregate=all_scenes)


def build(args):
    src = child(ROOT,args.source)
    require(src.name.startswith('F_'), 'Source name must start with F_')
    cfg = read(src/'run.json')
    key = cfg['key']
    limit = args.steps[-1]
    require(args.steps == sorted(set(args.steps)) and args.steps[0] == 0 and limit > 0,
            'Increasing steps must begin at zero')
    require(cfg['config']['command']=='train178' and cfg['config']['run']==src.name,
            'Expected formal training run')
    native, = [(PureWindowsPath(path).name, digest) for path,digest in key['source'].items()
               if Path(path).suffix in ('.dll','.so','.dylib')]
    require(sha(child(ROOT,native[0]))==native[1], 'DLL digest mismatch')
    rows=[json.loads(s) for s in (src/'updates.jsonl').read_text('utf8').splitlines()[:limit]]
    require([r['step'] for r in rows] == list(range(1,limit+1)), 'Missing updates')
    if not args.preview:
        stop=read(src/'stop.json')
        require(stop['goal']==stop['step']==limit==read(src/'latest.json')['step'],
                'No complete formal training run at the requested final step')
    training=dict(steps=limit, seed=key['seed'], elapsed_s=rows[-1]['elapsed'],
                  replay_max=max(r['replay'] for r in rows),
                  blocks=[train_block(src, rows[i:i+16],key) for i in range(0,limit,16)])
    train_totals=training['blocks']
    training['arrived']=sum(r['arrived'] for r in train_totals)
    training['completed']=sum(r['completed'] for r in train_totals)
    training['mean_s']=sum(r['request_seconds']['request_s'] for r in train_totals)/training['arrived']
    out=dict(source=src.name,source_commit=cfg['commit'],dll_sha256=native[1],
             preview=args.preview,training=training,
             notes='Tail is included in CPU, wire and access. Pending uses the pre-settlement boundary. '
                   'Single stage rates are fractions across 22 stages per deployment, in trace order.')
    panels={'dev':args.steps}
    if not args.preview:
        panels['ind']=[0,limit]
    for label,steps in panels.items():
        out[label]={}
        for k in steps:
            folder=child(ROOT,f'{label}_{src.name[2:]}_s{k}')
            panel=evaluate(folder,src,k,native[1])
            if k==0:
                baseline=folder
            else:
                panel['paired']=compare_runs(baseline,folder,0,k)
            out[label][str(k)]=panel
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',required=True)
    p.add_argument('--steps',type=int,nargs='+',default=[0,16,32,64,96])
    p.add_argument('--out',required=True)
    p.add_argument('--preview',action='store_true',help='Developer checks only, omit independent evaluation')
    args=p.parse_args()
    directory=child(ROOT,args.out)
    if directory.exists():
        p.error('Choose a fresh output directory')
    report=build(args)
    text=json.dumps(report,allow_nan=False,indent=2)
    directory.mkdir(exist_ok=False)
    (directory/'report.json').write_text(text+'\n','utf8')
    print(directory/'report.json')
    for r in report['training']['blocks']:
        print('train',r['last'],r['mean_s'],r['pending_gt_10000'],r['replica_mean'],r['replay_max'])
    for name in ('dev','ind'):
        for k,panel in report.get(name,{}).items():
            r=panel['aggregate']
            print(name,k,r['mean_s'],r['pending_gt_10000'],r['replica_mean'],
                  [s['mean_s'] for s in panel['scenarios']])
