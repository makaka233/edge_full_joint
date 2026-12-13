"""Read only the small V2 evidence files. Separate cohorts from trajectories."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .environment_b import dump, table
from .environment_b_pair import require
from .urban_value import ROOT, SEEDS, TRAIN, TEST, city_profile, digest
from .urban_value_holdout import SEAL
from .urban_value_plot import _training, _evaluation, _placement


def rows(path):
    with path.open(encoding='utf8', newline='') as f:
        return list(csv.DictReader(f))


def load_group(folder, records, training):
    paths, maps, summary, services = {}, {}, [], []
    keys = TRAIN if training else TEST
    n = 1 if training else 4
    for day,slot,d in keys:
        group = folder/str(d)
        checked = json.loads((group/'verified.json').read_bytes())
        plans = json.loads((group/'plans.json').read_bytes())
        items = [x for x in records if int(x['demand'])==d]
        require(checked['status']=='PASS' and len(items)==(4 if training else 8)
                and set(checked['arms'])==set(plans)=={r['arm'] for r in items}, 'Missing arms')
        by_service = rows(group/'services.csv')
        for r in items:
            arm, mode = r['arm'],r['mode']
            seed, version = int(r['seed']),int(r['version'])
            key = (seed,d,version,mode,int(r['draw']) if training else None)
            cert = checked['arms'][arm]
            X = np.frombuffer(bytes.fromhex(plans[arm][0]),dtype='u1')
            matrix = np.unpackbits(X).reshape(28,32).astype(bool)
            require(key not in paths and seed in SEEDS and (int(r['day']),int(r['slot']))==(day,slot)
                    and plans[arm]==[plans[arm][0]]*n and sha256(matrix).hexdigest()==r['matrix_sha256']
                    and int(r['replicas'])==matrix.sum() and r['request_sha256']==checked['request_sha256']
                    and sha256(np.repeat(matrix[None],n,axis=0)).hexdigest()==cert['layout_sha256'],
                    'Pairing or placement mismatch')
            if mode=='mean':
                require(maps.setdefault((seed,version),plans[arm][0])==plans[arm][0], 'Different mean')
            raw = list(map(json.loads,(group/(arm+'.jsonl')).read_bytes().splitlines()))
            require([p['gs'] for p in raw]==list(range(1,n+1)) and all(p['arm']==arm for p in raw)
                    and all(abs(p['reward_raw']+.01*p['penalized_ms']+p['holding']+p['switch'])<1e-7
                            for p in raw), 'Invalid reward curve')
            for k in ('reward','arrived','completed','timeouts','penalized_ms','holding','switch'):
                require(abs(float(r[k])-cert[k])<1e-7, 'Summary mismatch '+k)
            paths[key] = np.array([[p['reward_raw'],p['penalized_ms']] for p in raw]).T
            parts = {p:sum(x['arrived']*a[p] for x,a in zip(raw,cert['per_period_ms'],strict=True))
                     /cert['arrived'] for p in ('cpu','wireless','access','inter','penalty')}
            require(abs(sum(parts.values())-cert['penalized_ms'])<1e-7 and
                    abs(paths[key][0].sum()-cert['reward'])<1e-7, 'Time or return mismatch')
            summary.append(dict(**r, **parts, max_boundary_active=max(p['active'] for p in raw)))
            if mode=='mean':
                services.extend(dict(**z,seed=seed,version=version) for z in by_service if z['arm']==arm)
    return paths,maps,summary,services


def service_deltas(services):
    result = []
    for s in SEEDS:
        for _,_,d in TEST:
            for i in range(10):
                a,b = sorted((v for v in services if (v['seed'],int(v['demand']),int(v['service_id']))
                              ==(s,d,i)),key=lambda v:v['version'])
                require(a['version']==0 and b['version']==1 and a['arrived']==b['arrived'],
                        'Service mismatch')
                change = {k:float(b[k])-float(a[k]) if a[k] and b[k] else None
                          for k in ('penalized_ms','completed_ms','p99_completed_ms','timeouts','replicas')}
                result.append(dict(seed=s,demand=d,service=a['service'],arrived=a['arrived'],**change))
    return result


def verify(folder, manifest):
    for rel,expected in manifest['hashes'].items():
        p = folder/rel
        if p.suffix not in ('.npy','.pt'):
            require(digest(p)==expected, 'Archived file changed: '+rel)


def dispatch(trial, manifest, samples):
    """Physical routing by service, including undispatched inference stages."""
    city = city_profile()
    sites = np.array(list(map(int,city['urban']['inference_sites'])))
    details = []
    for r in samples:
        folder, arm = trial/r['demand'], r['arm']
        def sealed(name):
            path = folder/name
            require(digest(path)==manifest['hashes'][path.relative_to(trial).as_posix()],
                    'Trace changed')
            return np.load(path,mmap_mode='r',allow_pickle=False)[:int(r['arrived'])]
        batch, hosts = sealed('requests.npy'), sealed(arm+'_hosts.npy')
        plan = json.loads((folder/'plans.json').read_bytes())[arm][0]
        x = np.unpackbits(np.frombuffer(bytes.fromhex(plan),'u1')).reshape(28,32)
        for service in rows(folder/'services.csv'):
            if service['arm']!=arm:
                continue
            i = int(service['service_id'])
            k = city['urban']['services'][i][1]
            if k is None:
                continue
            stage = city['hardware']['services'][i][k]
            node = hosts[batch['service']==i,k].astype(int)-1
            require(len(node)==int(service['arrived']) and x[stage,node[node>=0]].all(),
                    'Unmatched request or illegal dispatch')
            details.append(dict(**service,stage=stage,available_sites=','.join(
                str(s) for s in sites if x[stage,s]),dispatched_to_sites=int(np.isin(node,sites).sum()),
                missing_stage=int((node<0).sum()),share_ms=float(service['penalized_ms'] or 0)
                *len(node)/int(r['arrived'])))
    return details


def run(base, out, holdout=False):
    require(base==ROOT.resolve() and out.parent==base,'Invalid V2 root')
    trial = base/'trial'
    require(digest(base/'trial_seal.json')==SEAL,'Invalid archive marker')
    verify(trial,json.loads((base/'trial_seal.json').read_bytes()))
    train,_,samples,_ = load_group(trial,rows(trial/'train.csv'),True)
    out.mkdir(exist_ok=False)
    _training(out,train)
    table(out/'training.csv',samples)
    if holdout:
        test = base/'holdout'
        receipt = json.loads((test/'receipt.json').read_bytes())
        verify(test,receipt)
        paths,maps,summary,services = load_group(test,rows(test/'summary.csv'),False)
        _evaluation(out,paths)
        _placement(out,maps)
        table(out/'evaluation.csv',summary)
        table(out/'service_deltas.csv',service_deltas(services))
    dump(out/'figures.json',dict(training_paths=len(samples), holdout=holdout,
         hashes={p.name:digest(p) for p in sorted(out.iterdir())}))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--holdout',action='store_true')
    parser.add_argument('--with-host-traces',action='store_true')
    args = parser.parse_args()
    run(ROOT.resolve(),args.out.resolve(),args.holdout)
    if args.with_host_traces:
        table(args.out/'dispatch.csv',dispatch(ROOT/'trial',json.loads(
            (ROOT/'trial_seal.json').read_bytes()),rows(args.out/'training.csv')))
