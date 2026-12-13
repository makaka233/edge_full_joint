"""Zero-GS audit of the sealed score objectives, physical inputs and auxiliary timing."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import argparse

import numpy as np
import torch

from edge_d.density_head import DensityHead
from edge_d.graph_action import DELTA
from .environment_b import table, dump
from .environment_b_design import resources
from .environment_b_pair import require
from .urban_value import cold, city_profile, digest, SEEDS
from .urban_value_step import fresh, update
from .urban_v3 import ROOT, POLICIES, unpack, repeat_ok
from .urban_v3_step import candidate
from .urban_graph_audit import fingerprint


def read(path):
    return json.loads(path.read_bytes())


def verify_files(root, hashes, check_local):
    for name, h in hashes.items():
        if check_local or Path(name).suffix not in {'.npy','.pt'}:
            require(digest(root/name)==h, 'File changed: '+name)


def score_audit(root, hw, groups):
    """Reproduce A and B independently using the public matched labels and cold keys."""
    from edge_d.graph_action import Proposal, gaussian_log_density
    from .urban_value import DRAWS

    torch.set_num_threads(1)
    state = cold(hw)
    head = DensityHead(*resources(hw))
    with (root/'matched.csv').open(encoding='utf8') as f:
        samples = {r['arm']:r for r in csv.DictReader(f)}
    output = []
    for s in SEEDS:
        stats = read(root/f'update{s}.json')
        for p in POLICIES:
            agent = candidate(s,state) if p=='B' else fresh(s,state)
            model,_,scale = agent
            if p!='I':
                scores = model.scores(state).double()
                m = scores-scale.offset
                acts, values = [], []
                for j,k in enumerate(DRAWS):
                    item = samples[f's{s}_d{j}']
                    z = m.detach().clone().add_(torch.randn(m.shape,dtype=torch.double,
                                                generator=torch.Generator().manual_seed(k)),alpha=.5)
                    require(int(item['key'])==k and sha256(z.numpy()).hexdigest()==item['latent'],
                            'Draw mismatch')
                    acts.append(Proposal(None,m,z,gaussian_log_density(m,z,.5)))
                    values.append(float(item['reward']))
                g = update(agent,scores,acts,values)
                require(all(stats[p][name]==v for name,v in g.items()),'Adam replay drift')
            with torch.no_grad():
                mean = (model.scores(state).double()-scale.offset).numpy()
            quantized = np.rint(mean/DELTA).astype(np.int64)
            def objective(x):
                return int(quantized[x].sum()+head.prefix[x.sum(1)].sum())
            name = f's{s}_{p}_mean'
            tag = groups[0][2][name]
            require(sha256(mean).hexdigest()==tag['mean_sha256'] and tag['model']==fingerprint(model),
                    'Inference identity')
            for _,actions,tags in groups:
                x = actions[name]
                require(objective(x)==tag['objective'] and np.array_equal(x,groups[0][1][name]),
                        'Objective mismatch or changing mean')
                key = f's{s}_{p}_sample'
                st = tags[key]
                z = torch.tensor(mean).add_(torch.randn(mean.shape,dtype=torch.double,
                       generator=torch.Generator().manual_seed(st['draw'])),alpha=.5).numpy()
                mask = actions[key]
                value = int(np.rint(z/DELTA)[mask].sum()+head.prefix[mask.sum(1)].sum())
                require(sha256(z).hexdigest()==st['latent_sha256'] and st['model']==tag['model']
                        and value==st['objective'] and -.0001<=st['solver_upper_bound']-value<.9999,
                        'Sample drift')
            for q in POLICIES:
                y = groups[0][1][f's{s}_{q}_mean']
                upper = tag['solver_upper_bound']
                require(objective(y)<=upper+1.e-4,'Feasible witness exceeds declared upper bound')
                output.append(dict(seed=s,score_policy=p,layout_policy=q,objective=objective(y),
                    self_minus_other=objective(x)-objective(y),
                    certified_gap_units=upper-objective(x),
                    within_registered_gap=(upper-objective(y))<=.0005*abs(objective(y))+1.e-4))
    return output


def summarize(physical):
    with (physical/'summary.csv').open(encoding='utf8',newline='') as f:
        results = list(csv.DictReader(f))
    rows = []
    for mode in ('mean','sample'):
        for label in POLICIES:
            block = [x for x in results if (x['mode'],x['policy'])==(mode,label)]
            require(len(block)==4 and len({(x['seed'],x['demand']) for x in block})==4,
                    'Missing registered pair')
            def count(k):
                return sum(int(r[k]) for r in block)
            def weighted(metric, key):
                n = count(key)
                return sum(float(r[metric] or 0)*int(r[key]) for r in block)/n if n else None
            rows.append(dict(mode=mode, policy=label,arrived=count('arrived'),
                             completed=count('completed'),timeouts=count('timeouts'),
                             weighted_completed_ms=weighted('completed_ms','completed'),
                             weighted_penalized_ms=weighted('penalized_ms','arrived'),
                             mean_path_reward=sum(float(r['reward']) for r in block)/4,
                             mean_path_cost=sum(float(r['total_cost']) for r in block)/4))
    return rows


def trace_rows(folder, actions, key, city):
    batch = np.load(folder/'requests.npy',mmap_mode='r',allow_pickle=False)
    sites = list(map(int,city['urban']['inference_sites']))
    count = read(folder/'verified.json')['target_requests']
    with (folder/'services.csv').open(encoding='utf8',newline='') as f:
        services = list(csv.DictReader(f))
    for name,x in actions.items():
        hosts = np.load(folder/(name+'_hosts.npy'),mmap_mode='r',allow_pickle=False)[:count]
        for service in services:
            if name!=service['arm']:
                continue
            i = int(service['service_id'])
            j = city['urban']['services'][i][1]
            if j is None:
                continue
            stage = city['hardware']['services'][i][j]
            assigned = hosts[batch['service'][:count]==i,j].astype(int)-1
            require(len(assigned)==int(service['arrived']) and service['demand']==key
                    and x[stage,assigned[assigned>=0]].all(), 'Illegal activation')
            yield dict(**service,stage=stage,installed=' '.join(map(str,np.flatnonzero(x[stage]))),
                       not_dispatched=int((assigned<0).sum()),
                       **{f'host_{s}':int((assigned==s).sum()) for s in sites})


def run(base,out,check_local=False):
    require(out.parent==base,'Use a new directory in this round')
    training, physical = base/'run', base/'physical'
    interrupted, completed = read(base/'interrupted.json'),read(physical/'receipt.json')
    verify_files(training,interrupted['hashes'],check_local)
    verify_files(physical,completed['hashes'],check_local)
    require(read(training/'gate.json')['sha256']==digest(training/'locked.json')
            ==read(physical/'gate.json')['sha256'], 'Different locks')
    for name in ('plans.json','input.json'):
        require(digest(training/'20271401'/name)==digest(physical/'20271401'/name),'Changed initial tape')
    plan = read(training/'locked.json')
    first,second = [read(training/f'level1_pass{i}.json') for i in (1,2)]
    require(first==plan['evidence'] and all(repeat_ok(a,b) for a,b in zip(first,second,strict=True)),
            'Nondeterministic certificate')
    city = city_profile()
    hw = city['hardware']
    groups = unpack(plan,hw)
    cross = score_audit(training,hw,groups)
    rows = []
    for case,actions,tags in groups:
        key = str(case[2])
        folder = physical/key
        check = read(folder/'verified.json')
        for name,x in actions.items():
            actual = check['arms'][name]
            require(actual['layout_sha256']==sha256(np.repeat(x[None],4,axis=0)).hexdigest(),
                    'Execution differs from locked matrix')
            periods = list(map(json.loads,(folder/(name+'.jsonl')).read_bytes().splitlines()))
            clocks = {k:sum(r['arrived']*t[k] for r,t in zip(periods,actual['per_period_ms'],strict=True))
                      /actual['arrived'] for k in ('cpu','wireless','access','inter','penalty')}
            require(abs(sum(clocks.values())-actual['penalized_ms'])<1e-7,'Time accounting')
            rows.append(dict(arm=name,demand=key,replicas=int(x.sum()),**clocks,
                             penalized_ms=actual['penalized_ms'],timeouts=actual['timeouts'],
                             site8=' '.join(map(str,np.flatnonzero(x[:,8]))),
                             site24=' '.join(map(str,np.flatnonzero(x[:,24])))))
    out.mkdir(exist_ok=False)
    table(out/'score_cross.csv',cross)
    table(out/'clocks.csv',rows)
    table(out/'summary.csv',summarize(physical))
    if check_local:
        table(out/'dispatch.csv',[r for case,actions,_ in groups
             for r in trace_rows(physical/str(case[2]),actions,str(case[2]),city)])
    dump(out/'check.json',dict(Adam_replay=True,layouts=len(rows),local_binaries_checked=check_local,
                               train_files=len(interrupted['hashes']),test_files=len(completed['hashes'])))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--check-local',action='store_true')
    args = parser.parse_args()
    run(ROOT.resolve(),args.out.resolve(),args.check_local)
