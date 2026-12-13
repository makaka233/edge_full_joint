"""Replay all V5 updates from original scalar rewards without a simulator or checkpoint."""
import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np
import torch

from edge_d.density_head import DensityHead
from .environment_b import dump, table
from .environment_b_design import legal, resources
from .environment_b_pair import require
from .urban_v3_audit import read, trace_rows, verify_files
from .urban_v3_report import _rows
from .urban_v4_audit import objective
from .urban_v5 import (GAP, ROOT, SAVE, SEEDS, TEST, TRAIN, DRAWS, Proposal,
                       advance, assert_equal, city_profile, cold, components, draw,
                       fingerprint, fresh)


def check_action(root, head, hw, row, item, coords, model):
    entry = item['tag']
    m,z,ll = coords
    x = np.unpackbits(np.frombuffer(bytes.fromhex(item['hex']),'u1')).reshape(28,32).astype(bool)
    value = objective(head,z.numpy(),x)
    train = int(row['gs'])==1
    index = int(row['index']) if train else None
    s,p,v = int(row['seed']),row['policy'],int(row['version'])
    key = None if not train else (DRAWS[v][index] if p=='A' else f'{v}:{index//2}:{index%2}')
    require((s,p,v,key,index)==tuple(entry[k] for k in ('seed','policy','version','draw','index'))
            and entry['mode']==row['mode']==('train' if train else 'mean')
            and row['draw']==('' if key is None else str(key))
            and legal(x,hw) and row['matrix_sha256']==entry['action_sha256']==sha256(x).hexdigest()
            and row['model']==entry['model']==model
            and row['mean_sha256']==entry['mean_sha256']==sha256(m.numpy()).hexdigest()
            and row['latent_sha256']==entry['latent_sha256']==sha256(z.numpy()).hexdigest()
            and entry['log_density']==(ll.item() if train else None)
            and value==entry['objective']==int(row['objective']) and int(x.sum())==int(row['replicas']),
            'Inconsistent action '+row['arm'])
    for rep in range(1 if train else 2):
        cert = read(root/'certs'/(row['arm']+f'_{rep}.json'))
        require(cert['status']=='CERTIFIED' and cert['solver_status']==0 and
                cert['latent']==entry['latent_sha256'] and cert['objective']==value
                and cert['requested_gap']==GAP and cert['time_limit_s']==30
                and -1e-4<=cert['upper_bound']-value<=GAP*max(1,abs(value))+1e-4,
                'Invalid solver bound')
    return x


def tape(root, case, plan, n):
    day,slot,key = case
    folder = root/str(key)
    actual,check,inputs = (read(folder/f'{name}.json') for name in ('plans','verified','input'))
    require(check['status']=='PASS' and inputs['abi_sha256']==check['request_sha256']
            and inputs['day_offset']==day+slot/12 and inputs['key']==key
            and set(actual)==set(check['arms'])==set(plan)
            and all(actual[name]==[entry['hex']]*n for name,entry in plan.items()),
            'Different plan or clock')
    for name in plan:
        data = check['arms'][name]
        require(data['arrived']==check['target_requests']==data['completed']+data['timeouts']
                and data['pending_target']==data['switch']==data['changes']==0
                and data['gs']==n, 'Invalid target cohort')
    return check


def replay(root, state, hw, steps=8, local=False):
    head = DensityHead(*resources(hw))
    agents = {(s,p):fresh(s,p,state) for s,p in product(SEEDS,'AB')}
    frozen,base,records,samples = {},{},[],[]
    initial = read(root/'initial.json')
    for s in SEEDS:
        agent = fresh(s,'I',state)
        base[s] = draw(agent,state,'I',0)[0]
        require(initial[str(s)]['mean']==sha256(base[s].numpy()).hexdigest()
                and initial[str(s)]['basis']==agents[s,'B'][0].basis.tolist()
                and all(torch.equal(base[s],draw(agents[s,p],state,p,0)[0]) for p in 'AB'),
                'Different initial scores')
        frozen[s,'I',0] = (base[s],fingerprint(agent[0]))
    for v in range(steps):
        cases = TRAIN[v]
        plan = read(root/f'train_lock{v}.json')
        saved = read(root/f'update{v+1}.json')
        batch = _rows(root/f'batch{v}.csv')
        rows = {r['arm']:r for r in batch}
        require(len(rows)==len(batch)==32,'Training budget')
        checks = [tape(root,c,plan[str(c[2])],1) for c in cases]
        samples.extend(batch)
        for (s,p),agent in agents.items():
            version = fingerprint(agent[0])
            actions,values,layouts = [],[],[]
            for i in range(8):
                name = f's{s}_{p}_v{v}_d{i}'
                r = rows[name]
                key = str(cases[i//2][2])
                item = plan[key][name]
                check = checks[i//2]
                coords = draw(agent,state,p,v,i)
                x = check_action(root,head,hw,r,item,coords,version)
                raw = read(root/key/(name+'.jsonl'))
                require((r['demand'],r['index'],r['request_sha256'])==
                        (key,str(i),check['request_sha256']) and int(r['gs'])==1
                        and check['arms'][name]['layout_sha256']==r['matrix_sha256']
                        and raw['arm']==name and raw['reward_raw']==float(r['reward'])
                        and abs(raw['reward_raw']-check['arms'][name]['reward'])<1e-7
                        and abs(raw['reward_raw']+.01*raw['penalized_ms']+raw['holding'])<1e-7
                        and raw['switch']==0 and raw['arrived']==check['target_requests'],
                        'Invalid physical response '+name)
                actions.append(Proposal(None,*coords))
                values.append(raw['reward_raw'])
                layouts.append(x)
            result = advance(agent,state,p,v,actions,values)
            record = saved[f's{s}_{p}']
            require(all(record[k]==val for k,val in json.loads(json.dumps(result)).items()),
                    f'Replay failed at {s} {p} {v}')
            if local:
                raw = torch.load(root/f's{s}_{p}_v{v+1}.pt',weights_only=True,map_location='cpu')
                assert_equal(agent[0].state_dict(),raw['model'])
                assert_equal(agent[1].state_dict() if agent[1] else None,raw['optimizer'])
                require(raw['next_draws']==(DRAWS[v+1] if v<7 else None),'Next noise keys')
            mean = draw(agent,state,p,v+1)[0]
            if v+1 in SAVE:
                frozen[s,p,v+1] = (mean,fingerprint(agent[0]))
            change = components((mean-base[s]).numpy())
            records.append(dict(seed=s,policy=p,version=v+1,model=fingerprint(agent[0]),
                mean_pair_bits=float(np.mean([(layouts[j]!=layouts[j+1]).sum() for j in range(0,8,2)])),
                unique=len(set(sha256(x).hexdigest() for x in layouts)),error=record['max_direction_error'],
                score_rms=change['rms_shift'],**change['shares']))
    return frozen,records,samples


def pair_credit(root):
    """Decompose the realized readout gradient after training. No reward modification."""
    for v,cases in enumerate(TRAIN):
        update = read(root/f'update{v+1}.json')
        for s in SEEDS:
            record = update[f's{s}_B']
            direction = np.asarray(record['probes'])[::2]
            delta = np.asarray(record['differences'])
            vectors = direction*delta[:,None]/8
            energy = (vectors**2).sum(1)
            np.testing.assert_allclose(vectors.sum(0),record['gradient'],rtol=0,atol=1e-11)
            np.testing.assert_allclose(energy.sum(),record['raw_gradient_norm']**2,rtol=1e-10)
            for j,(_,_,key) in enumerate(cases):
                services = _rows(root/str(key)/'services.csv')
                sides = []
                for i in (2*j,2*j+1):
                    sid = {r['service']:r for r in services if r['arm']==f's{s}_B_v{v}_d{i}'}
                    n = sum(int(r['arrived']) for r in sid.values())
                    require(len(sid)==10 and n>0,'Incomplete training service record')
                    sides.append({k:-.01*float(r['penalized_ms'] or 0)*int(r['arrived'])/n
                                  -float(r['holding'])-float(r['switch']) for k,r in sid.items()})
                values = {k:sides[0][k]-sides[1][k] for k in sides[0]}
                require(abs(sum(values.values())-delta[j])<1e-7,'Incorrect pair attribution')
                yield dict(seed=s,step=v+1,pair=j,demand=key,reward_difference=delta[j],
                           squared_norm_share=energy[j]/energy.sum() if energy.sum() else 0,
                           **values)


def site_scores(city,frozen):
    """Does the learned score change distinguish two equal-speed inference hosts?"""
    sites = list(map(int,city['urban']['inference_sites']))
    for s in SEEDS:
        m0 = frozen[s,'I',0][0].numpy()
        for p,v in product('AB',SAVE):
            m = frozen[s,p,v][0].numpy()
            for sid,service in enumerate(city['urban']['services']):
                if service[1] is None:
                    continue
                row = city['hardware']['services'][sid][service[1]]
                def contrast(x):
                    return x[row,sites]-np.delete(x[row],sites).mean()
                shift = contrast(m-m0)
                if p=='B':
                    require(np.ptp(shift)<1e-12,'Unequal matching increment at equal CPU profiles')
                for i,host in enumerate(sites):
                    yield dict(seed=s,policy=p,version=v,stage=row,service=service[0],host=host,
                               initial=contrast(m0)[i],trained=contrast(m)[i],delta=shift[i])


def run(root,out,local=False):
    torch.set_num_threads(1)
    receipt = read(root/'receipt.json')
    verify_files(root,receipt['hashes'],local)
    city = city_profile()
    hw = city['hardware']
    state,head = cold(hw),DensityHead(*resources(hw))
    frozen,records,train = replay(root,state,hw,local=local)
    require(train==_rows(root/'train.csv'),'Merged training ledger drift')
    test = _rows(root/'summary.csv')
    locked = read(root/'test_lock.json')
    cross,dispatch,clocks = [],[],[]
    for case in TEST:
        key = str(case[2])
        plan = locked[key]
        check = tape(root,case,plan,4)
        layouts = {}
        for r in test:
            if r['demand']!=key:
                continue
            name = r['arm']
            m,model = frozen[int(r['seed']),r['policy'],int(r['version'])]
            x = check_action(root,head,hw,r,plan[name],(m,m,None),model)
            actual = check['arms'][name]
            require(sha256(np.repeat(x[None],4,axis=0)).hexdigest()==actual['layout_sha256']
                    and r['request_sha256']==check['request_sha256'], 'Frozen execution')
            layouts[name] = x
            raw = list(map(json.loads,(root/key/(name+'.jsonl')).read_bytes().splitlines()))
            clock = {k:sum(row['arrived']*t[k] for row,t in zip(raw,actual['per_period_ms'],strict=True))
                     /actual['arrived'] for k in ('cpu','wireless','access','inter','penalty')}
            require(abs(sum(clock.values())-actual['penalized_ms'])<1e-7,'Clock accounting')
            clocks.append(dict(demand=key,arm=name,**clock,penalized_ms=actual['penalized_ms'],
                               timeouts=actual['timeouts']))
        require(len(layouts)==14,'Missing or duplicate frozen layouts')
        if local:
            dispatch.extend(trace_rows(root/key,layouts,key,city))
        if case==TEST[0]:
            for (s,p,v),(m,_) in frozen.items():
                name = f's{s}_{p}_v{v}'
                tag = plan[name]['tag']
                for other,x in layouts.items():
                    if other.startswith(f's{s}_'):
                        y = objective(head,m.numpy(),x)
                        slack = tag['solver_upper_bound']-y
                        require(slack>=-1e-4,'Another legal layout exceeds solver bound')
                        cross.append(dict(seed=s,score=name,layout=other,
                             own_minus_other=tag['objective']-y,upper_minus_other=slack,
                             within_gap=slack<=GAP*abs(y)+1e-4))
    tapes = {r['request_sha256']:int(r['arrived']) for r in train+test}
    require(receipt['distinct']==sum(tapes.values()) and len(tapes)==34
            and receipt['scored']==sum(int(r['arrived']) for r in train+test)
            and len(test)==28 and len(records)==32,'Unexpected archives')
    out.mkdir(exist_ok=False)
    table(out/'replay.csv',records)
    table(out/'score_cross.csv',cross)
    table(out/'clocks.csv',clocks)
    table(out/'pair_credit.csv',list(pair_credit(root)))
    table(out/'site_scores.csv',list(site_scores(city,frozen)))
    if local:
        table(out/'dispatch.csv',dispatch)
    dump(out/'check.json',dict(executed=receipt['commit'],updates=len(records),local=local,
         max_error=max(x['error'] for x in records),new_gs=0,tapes=len(tapes),scored=receipt['scored']))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--check-local',action='store_true')
    args = parser.parse_args()
    require(args.out.resolve().parent==ROOT.resolve(),'Write to the V5 directory only')
    run(args.root,args.out,args.check_local)
