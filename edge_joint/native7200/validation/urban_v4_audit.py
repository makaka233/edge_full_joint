"""Zero-physical replay from actual V4 records, without access to the native runtime."""
import argparse
import json
from hashlib import sha256
from itertools import product, combinations
from pathlib import Path

import numpy as np
import torch

from edge_d.graph_action import DELTA, Proposal
from edge_d.density_head import DensityHead
from .environment_b import dump, table
from .environment_b_design import legal, resources
from .environment_b_pair import require
from .urban_graph_audit import fingerprint
from .urban_v3_audit import read, trace_rows, verify_files
from .urban_v3_report import _rows
from .urban_v4 import (ROOT, TRAIN, TEST, DRAWS, EVAL, LABELS, GAP, SEEDS, cold,
                       city_profile, candidate, step, latent, width)


def objective(head,z,x):
    k = np.rint(z/DELTA).astype(np.int64)
    return int(k[x].sum()+head.prefix[x.sum(1)].sum())


def agreement(agent,state,actions,values,mode,s):
    """Exploratory only. Compare raw gradients from the three disjoint half splits."""
    scores = agent[0].scores(state).double()
    params = list(agent[0].parameters())
    pieces = []
    for j in range(0,8,2):
        h = (actions[j].latent-actions[j+1].latent)*(values[j]-values[j+1])
        g = torch.autograd.grad((scores*h).sum(),params,retain_graph=True)
        pieces.append(torch.cat([x.flatten() for x in g]))
    # A common positive factor 1/(8 sigma^2) cancels from cosines and norm shares.
    total = sum(pieces)
    norms = [v.norm().item() for v in pieces]
    for a,b in combinations(range(1,4),2):
        i = 6-a-b
        left,right = pieces[0]+pieces[i],pieces[a]+pieces[b]
        den = (left.norm()*right.norm()).item()
        yield dict(seed=s,mode=mode,first_pair=0,second_pair=i,
                   other_pairs=f'{a},{b}',cosine=float(left@right)/den if den else None,
                   max_pair_norm_share=max(norms)/sum(norms) if sum(norms) else None,
                   combined_over_sum=float(total.norm())/sum(norms) if sum(norms) else None)


def match(root, head, hw, row, entry, agent, state, policy, mode, draw, seed, cert_name):
    tag = entry['tag']
    with torch.no_grad():
        mean = agent[0].scores(state).double()-agent[2].offset
    sigma = None if mode=='mean' else width(agent[2],mode)
    z,logp = latent(mean,sigma,draw)
    x = np.unpackbits(np.frombuffer(bytes.fromhex(entry['hex']),'u1')).reshape(28,32).astype(bool)
    value = objective(head,z.numpy(),x)
    require(legal(x,hw) and row['matrix_sha256']==sha256(x).hexdigest()==tag['action_sha256']
            and tag['model']==row['model']==fingerprint(agent[0])
            and tag['mean_sha256']==row['mean_sha256']==sha256(mean.numpy()).hexdigest()
            and tag['latent_sha256']==row['latent_sha256']==sha256(z.numpy()).hexdigest()
            and (policy,mode,draw,seed,sigma)==tuple(tag[k] for k in ('policy','mode','draw','seed','sigma'))
            and tag['objective']==int(row['objective'])==value and int(row['replicas'])==x.sum()
            and tag['log_density']==(None if logp is None else logp.item()), 'Draw or model drift')
    for i in range(2 if mode=='mean' else 1):
        cert = read(root/'certs'/f'{cert_name}_{i}.json')
        require(cert['status']=='CERTIFIED' and cert['requested_gap']==GAP
                and cert['latent']==tag['latent_sha256'] and cert['objective']==value
                and -1e-4<=cert['upper_bound']-value<=GAP*max(1,abs(value))+1e-4,
                'Certificate mismatch')
    return Proposal(None,mean,z,logp),x


def audit_training(root, hw, state, head):
    data = _rows(root/'train.csv')
    plan = read(root/'locked_train.json')
    rows = {r['arm']:r for r in data}
    require(len(rows)==len(data)==32, 'Missing training records')
    frozen,stats,splits = {},[],[]
    for s,p in product(SEEDS,LABELS):
        agent = candidate(s,state)
        apply,values,layouts = [],[],[]
        for i,k in enumerate(DRAWS):
            key = str(TRAIN[i//2][2])
            folder = root/key
            name = f's{s}_{p}_d{i}'
            r = rows[name]
            entry = plan[key][name]
            a,x = match(root,head,hw,r,entry,agent,state,'I',LABELS[p],k,s,name)
            raw = read(folder/(name+'.jsonl'))
            check = read(folder/'verified.json')
            require(r['demand']==key and int(r['draw'])==k and check['status']=='PASS'
                    and read(folder/'plans.json')[name]==[entry['hex']]
                    and r['request_sha256']==check['request_sha256']==read(folder/'input.json')['abi_sha256']
                    and check['arms'][name]['layout_sha256']==r['matrix_sha256']
                    and int(r['arrived'])==raw['arrived']==raw['completed']+raw['timeouts']
                    and raw['reward_raw']==float(r['reward'])
                    and abs(raw['reward_raw']+.01*raw['penalized_ms']+raw['holding'])<=1e-7
                    and raw['switch']==0 and raw['arm']==name, 'Invalid training labels')
            apply.append(a)
            values.append(raw['reward_raw'])
            layouts.append(x)
        splits.extend(agreement(agent,state,apply,values,LABELS[p],s))
        result = step(agent,state,LABELS[p],DRAWS,apply,values)
        saved = read(root/f'update{s}_{p}.json')
        require(all(saved[k]==v for k,v in result.items()) and saved['replay_exact'],'Adam mismatch')
        frozen[s,p] = agent
        frozen[s,'I'] = candidate(s,state)
        distance = [int((x!=y).sum()) for i,x in enumerate(layouts) for y in layouts[:i]]
        stats.append(dict(seed=s,policy=p,sigma=result['sigma'],mean_sample_distance=np.mean(distance),
                          unique_layouts=len(set(sha256(x).hexdigest() for x in layouts)),
                          mean_train_reward=float(np.mean(values)),max_error=result['max_direction_error'],
                          raw_norm=result['raw_gradient_norm'],clip=result['clipped_norm'],
                          parameter_step=result['parameter_step_norm'],kl=result['shift']['latent_kl'],
                          rms=result['shift']['within_stage_rms'],**result['shift']['shares']))
    return frozen,stats,splits


def run(root, out, local):
    torch.set_num_threads(1)
    receipt = read(root/'receipt.json')
    verify_files(root,receipt['hashes'],local)
    city = city_profile()
    hw = city['hardware']
    state = cold(hw)
    head = DensityHead(*resources(hw))
    frozen,stats,splits = audit_training(root,hw,state,head)
    locked = read(root/'locked_test.json')
    records = _rows(root/'summary.csv')
    rows,dispatch,cross = [],[],[]
    for case,k in zip(TEST,EVAL,strict=True):
        key = str(case[2])
        folder = root/key
        verified,plans = read(folder/'verified.json'),read(folder/'plans.json')
        actions = {}
        for r in records:
            if r['demand']!=key:
                continue
            s,p,mode,name = int(r['seed']),r['policy'],r['mode'],r['arm']
            draw = None if mode=='mean' else k
            cert = name if mode=='mean' else f'{key}_{name}'
            entry = locked[key][name]
            _,x = match(root,head,hw,r,entry,frozen[s,p],state,p,mode,draw,s,cert)
            actions[name] = x
            actual = verified['arms'][name]
            require(plans[name]==[entry['hex']]*4 and
                    sha256(np.repeat(x[None],4,axis=0)).hexdigest()==actual['layout_sha256'],
                    'Execution differs from lock')
            raw = list(map(json.loads,(folder/(name+'.jsonl')).read_bytes().splitlines()))
            clocks = {j:sum(t[j]*v['arrived'] for t,v in zip(actual['per_period_ms'],raw,strict=True))
                      /actual['arrived'] for j in ('cpu','wireless','access','inter','penalty')}
            require(abs(sum(clocks.values())-actual['penalized_ms'])<=1e-7, 'Clock mismatch')
            rows.append(dict(demand=key,arm=name,**clocks,penalized_ms=actual['penalized_ms'],
                             timeouts=actual['timeouts'],gap=float(r['solver_gap'])))
        require(len(actions)==18,'Broken cross')
        if local:
            dispatch.extend(trace_rows(folder,actions,key,city))
        if k==EVAL[0]:
            for s,p,q in product(SEEDS,'IHL','IHL'):
                model,_,scale = frozen[s,p]
                z = model.scores(state).detach().numpy()-scale.offset
                name = f's{s}_{p}_mean'
                tag = locked[key][name]['tag']
                value = objective(head,z,actions[f's{s}_{q}_mean'])
                upper = tag['solver_upper_bound']
                require(value<=upper+1e-4,'Bound contradicted by a feasible action')
                cross.append(dict(seed=s,score=p,layout=q,self_minus_other=tag['objective']-value,
                     upper_minus_other=upper-value,within_gap=upper-value<=GAP*abs(value)+1e-4))
    out.mkdir(exist_ok=False)
    table(out/'training.csv',stats)
    table(out/'split_cosines.csv',splits)
    table(out/'score_cross.csv',cross)
    table(out/'clocks.csv',rows)
    if local:
        table(out/'dispatch.csv',dispatch)
    dump(out/'checked.json',dict(commit=receipt['commit'],replayed_steps=4,local=local,
                                 frozen_paths=len(rows),train_gs=32,physical_gs_added=0))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--check-local',action='store_true')
    args = parser.parse_args()
    require(args.out.resolve().parent==ROOT.resolve(),'Write to this round only')
    run(args.root,args.out,args.check_local)
