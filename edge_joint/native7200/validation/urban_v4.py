"""V4. Fixed-noise paired D updates and a crossed frozen deployment experiment."""
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
import time
import traceback

import numpy as np
from scipy.special import ndtr
import torch

from edge_d.bounded_density import BoundedDensityHead
from edge_d.graph_action import Proposal, gaussian_log_density
from .environment_b import dump, table
from .environment_b_design import legal, resources
from .environment_b_pair import require, S_FILE, S_SHA
from .urban_graph_audit import fingerprint
from .urban_graph_history import RECEIPT_SHA, STUDY, _sealed
from .urban_score_physics import _runtime
from .urban_value import (PROJECT, RESULTS, SEEDS, city_profile, cold, digest, execute,
                          metadata, provenance, run_group)
from .urban_value_step import assert_equal
from .urban_v3_step import candidate
from .urban_v4_step import step

ROOT = RESULTS/'URBAN_D_VALUE_V4_20261213'
TRAIN = ((14,0,20271601), (17,3,20271602), (20,6,20271603), (22,9,20271604))
TEST = ((41,3,20271501), (46,6,20271502))
DRAWS = tuple(range(830000,830008))
EVAL = (840000,840001)
LABELS = {'H':'high','L':'low'}
GAP = .0005


def identity(source):
    info = provenance(source)
    here = Path(__file__).parent
    files = [here/(k+'.py') for k in ('urban_v4','urban_v4_step','urban_v3_step','urban_step_review')]
    files += [PROJECT/'edge_d'/f for f in ('row_policy.py','bounded_density.py')]
    files.append(PROJECT/'research'/ROOT.name/'PROTOCOL.md')
    info['source_sha256'].update({p.relative_to(PROJECT).as_posix():digest(p) for p in files})
    info.update(train=TRAIN, test=TEST, train_draws=DRAWS, test_draws=EVAL, planned_gs=176,
                policies=LABELS, sigma={'high':.5,'low':'StartupScale.sigma frozen at initial state'},
                model='RowPolicy', head='BoundedDensityHead on latent and mean', relative_gap=GAP,
                timeout_s=15, registration='7d34d4b1bdec458dc3d506a2f160d8a9103b6c40')
    return info


def width(scale, mode):
    return scale.parameters({'high':'B','low':'D'}[mode])[1]


def latent(mean, sigma, key):
    """Separate the continuous law from the shared, bounded deterministic map."""
    if key is None:
        require(sigma is None,'Unexpected mean scale')
        return mean.detach().clone(), None
    noise = torch.randn(mean.shape,dtype=torch.double,generator=torch.Generator().manual_seed(key))
    z = mean.detach().clone().add_(noise,alpha=sigma)
    return z, gaussian_log_density(mean,z,sigma)


def ranking(scores, sigma):
    a,b = np.triu_indices(scores.shape[1],k=1)
    gaps = np.abs(scores[:,a]-scores[:,b])
    return float(ndtr(gaps/(np.sqrt(2)*sigma)).mean())


@torch.no_grad()
def assign(folder, hw, state, agent, s, policy, mode, key, name):
    """Use the same solver on both laws. Never change the returned binary matrix."""
    mean = agent[0].scores(state).double()-agent[2].offset
    sigma = None if mode=='mean' else width(agent[2],mode)
    z,logp = latent(mean,sigma,key)
    head = BoundedDensityHead(*resources(hw),GAP)
    solution = None
    for index in range(2 if mode=='mean' else 1):
        try:
            sol = head.solve(z.numpy())
        finally:
            dump(folder/f'{name}_{index}.json',dict(head.certificate,
                 latent=sha256(z.numpy()).hexdigest(),key=key,mode=mode,seed=s,policy=policy))
        if solution is None:
            solution = sol
        require(legal(sol.matrix,hw) and np.array_equal(sol.matrix,solution.matrix)
                and sol.objective==solution.objective, 'Invalid or unstable layout')
    action = Proposal(solution,mean,z,logp)
    tag = metadata(agent,action,s,int(policy!='I'),mode,key)
    tag.update(policy=policy,sigma=sigma,solver_gap=(solution.upper_bound-solution.objective)
               /max(1,abs(solution.objective)),solver_upper_bound=solution.upper_bound,
               action_sha256=sha256(solution.matrix).hexdigest(),
               rank_retention=ranking(mean.numpy(),sigma) if sigma else 1.)
    return action,tag


def lock(path, groups):
    entries = {}
    for key,group in groups.items():
        entries[str(key)] = {name:dict(tag=tag,hex=np.packbits(a.solution.matrix).tobytes().hex())
                             for name,(a,tag) in group.items()}
    dump(path,entries)
    stamp = digest(path)
    print('LOCKED',path.name,stamp,flush=True)
    return stamp


def physical(out, city, lib, weights, cases, n, groups, path, stamp):
    def one(case, count, actions):
        require(digest(path)==stamp,'Deployment plan changed')
        return run_group(out/str(case[2]),city,lib,weights,*case,count,actions)

    all_rows = []
    for case in cases:
        key = case[2]
        group = groups[key]
        actions = {k:a.solution.matrix for k,(a,_) in group.items()}
        tags = {k:t for k,(_,t) in group.items()}
        require(len(actions)==(8 if n==1 else 18)
                and all(tags[k]['action_sha256']==sha256(x).hexdigest() for k,x in actions.items()),
                'Unexpected actions')
        rows = execute(one,case,n,actions,tags)
        all_rows.extend(rows)
        print('VERIFIED',key,len(rows)*n,'GS',rows[0]['arrived'],'targets',flush=True)
    require(digest(path)==stamp,'Unexpected plan change')
    return all_rows


def training_plan(folder, hw, state, learners):
    groups = {}
    for i,(_,_,key) in enumerate(TRAIN):
        group = groups[key] = {}
        for (s,p),agent in learners.items():
            for j in (2*i,2*i+1):
                name = f's{s}_{p}_d{j}'
                group[name] = assign(folder,hw,state,agent,s,'I',LABELS[p],DRAWS[j],name)
    return groups


def learn(out, state, learners, groups, rows, commit):
    frozen = {(s,'I'):candidate(s,state) for s in SEEDS}
    distances = []
    for (s,p),agent in learners.items():
        names = [f's{s}_{p}_d{j}' for j in range(8)]
        data = [r for r in rows if r['arm'] in names]
        require([r['arm'] for r in data]==names and all(r['model']==fingerprint(frozen[s,'I'][0])
                and r['mode']==LABELS[p] and r['draw']==k and r['demand']==TRAIN[j//2][2]
                for j,(r,k) in enumerate(zip(data,DRAWS,strict=True))), 'Off-policy update')
        samples = [groups[r['demand']][r['arm']][0] for r in data]
        args = (state,LABELS[p],DRAWS,samples)
        stats = step(agent,*args,[r['reward'] for r in data])
        model,opt,scale = agent
        checkpoint = out/f's{s}_{p}.pt'
        with checkpoint.open('xb') as f:
            torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),scale=vars(scale),
                            seed=s,policy=p,mode=LABELS[p],sigma=width(scale,LABELS[p]),draws=DRAWS,
                            gs=8,updates=1,commit=commit,torch_rng=torch.get_rng_state(),
                            fingerprint=fingerprint(model)),f)
        raw = torch.load(checkpoint,map_location='cpu',weights_only=True)
        replica = candidate(s,state)
        replica[0].load_state_dict(raw['model'])
        replica[1].load_state_dict(raw['optimizer'])
        require(raw['scale']==vars(replica[2]) and raw['fingerprint']==fingerprint(replica[0])
                and (raw['seed'],raw['policy'],raw['commit'],raw['sigma'])==
                (s,p,commit,width(replica[2],LABELS[p])), 'Invalid checkpoint')
        replay = candidate(s,state)
        torch.set_rng_state(raw['torch_rng'])
        actual = [json.loads((out/str(r['demand'])/(r['arm']+'.jsonl')).read_bytes())['reward_raw']
                  for r in data]
        require(stats==step(replay,*args,actual),'Gradient replay mismatch')
        for j in (0,1):
            assert_equal(replica[j].state_dict(),replay[j].state_dict())
        dump(out/f'update{s}_{p}.json',dict(**stats,checkpoint_sha256=digest(checkpoint),
                                           replay_exact=True))
        for i,j in combinations(range(8),2):
            x,y = (samples[k].solution.matrix for k in (i,j))
            distances.append(dict(seed=s,policy=p,i=i,j=j,same_tape=i//2==j//2,
                 bits=int((x!=y).sum()),jaccard=float((x&y).sum()/(x|y).sum())))
        frozen[s,p] = replica
        print('REPLAY_OK',s,p,stats['raw_gradient_norm'],stats['shift']['latent_kl'],flush=True)
    table(out/'exploration.csv',distances)
    return frozen


def evaluation_plan(folder, hw, state, frozen):
    means = {(s,p):assign(folder,hw,state,frozen[s,p],s,p,'mean',None,f's{s}_{p}_mean')
             for s,p in product(SEEDS,'IHL')}
    groups = {}
    for (_,_,key),draw in zip(TEST,EVAL,strict=True):
        group = groups[key] = {}
        for s,p in product(SEEDS,'IHL'):
            a,t = means[s,p]
            group[f's{s}_{p}_mean'] = (a,dict(t,mean_gap_bits=0))
            for mode in LABELS.values():
                name = f's{s}_{p}_{mode}'
                b,tag = assign(folder,hw,state,frozen[s,p],s,p,mode,draw,f'{key}_{name}')
                tag['mean_gap_bits'] = int((b.solution.matrix!=a.solution.matrix).sum())
                group[name] = (b,tag)
    return groups


def experiment(out, preflight):
    start = time.perf_counter()
    torch.set_num_threads(1)
    city = city_profile()
    hw = city['hardware']
    state = cold(hw)
    lib,w,source = _runtime(json.loads(_sealed(STUDY/'receipt.json',RECEIPT_SHA)),city)
    info = identity(source)
    dump(out/'identity.json',info)
    learners = {(s,p):candidate(s,state) for s,p in product(SEEDS,'HL')}
    folder = out/'certs'
    folder.mkdir()
    if preflight:
        checks = []
        for (s,p),agent in learners.items():
            a,tag = assign(folder,hw,state,agent,s,'I',LABELS[p],DRAWS[0],f's{s}_{p}')
            stats = step(agent,state,LABELS[p],DRAWS,
                         [Proposal(None,a.mean,*latent(a.mean,tag['sigma'],k)) for k in DRAWS],
                         [0.,1.]*4)
            checks.append(dict(**tag,synthetic_gradient_error=stats['max_direction_error']))
        dump(out/'preflight.json',dict(physical_gs=0,synthetic_only=True,checks=checks))
        print('PREFLIGHT',checks,flush=True)
        return
    train = training_plan(folder,hw,state,learners)
    locked = out/'locked_train.json'
    a = lock(locked,train)
    rows = physical(out,city,lib,w,TRAIN,1,train,locked,a)
    table(out/'train.csv',rows)
    frozen = learn(out,state,learners,train,rows,info['commit'])
    before = {k:fingerprint(v[0]) for k,v in frozen.items()}
    test = evaluation_plan(folder,hw,state,frozen)
    plan = out/'locked_test.json'
    b = lock(plan,test)
    ready = time.perf_counter()
    holdout = physical(out,city,lib,w,TEST,4,test,plan,b)
    table(out/'summary.csv',holdout)
    all_rows = rows+holdout
    unique = {r['request_sha256']:r['arrived'] for r in all_rows}
    require(len(unique)==6 and len(rows)==32 and len(holdout)==36
            and sum(r['gs'] for r in all_rows)==176 and digest(locked)==a and digest(plan)==b
            and before=={k:fingerprint(v[0]) for k,v in frozen.items()}
            and digest(S_FILE)==S_SHA and digest(PROJECT/source['dll'])==source['dll_sha256']
            and sha256(w).hexdigest()==source['scheduler']['s24'] and info==identity(source),
            'Unexpected run, policy or source change')
    record = dict(status='PHYSICS_VERIFIED',commit=info['commit'],train_gs=32,test_gs=144,
                  updates=dict(D=4,S=0,T=0),distinct=sum(unique.values()),
                  scored=sum(r['arrived'] for r in all_rows),
                  max_work_error=max(r['max_work_error'] for r in all_rows),
                  max_capacity_error=max(r['max_capacity_error'] for r in all_rows),
                  seconds=time.perf_counter()-start,holdout_seconds=time.perf_counter()-ready)
    dump(out/'receipt.json',dict(**record,hashes={p.relative_to(out).as_posix():digest(p)
         for p in sorted(out.rglob('*')) if p.is_file()}))
    print('RESULT',record,flush=True)


def run(out, *, preflight):
    require(out.parent==ROOT.resolve(),'Expected fresh V4 output under '+str(ROOT))
    out.mkdir(parents=True,exist_ok=False)
    try:
        experiment(out,preflight)
    except Exception:
        dump(out/'failure.json',dict(trace=traceback.format_exc()))
        raise
