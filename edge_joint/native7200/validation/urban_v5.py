"""Eight sequential D updates, with independent real rollouts and no checkpoint selection."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import time
import traceback

import numpy as np
import torch

from edge_d.bounded_density import BoundedDensityHead
from edge_d.graph_action import Proposal
from edge_d.paired_readout import PairedReadout, probes
from .environment_b import dump, table
from .environment_b_design import legal, resources
from .environment_b_pair import S_FILE, S_SHA, require
from .urban_graph_audit import fingerprint
from .urban_graph_history import RECEIPT_SHA, STUDY, _sealed
from .urban_score_physics import _runtime
from .urban_step_review import components
from .urban_value import (PROJECT, RESULTS, SEEDS, cold, city_profile, digest, execute,
                          metadata, provenance, run_group)
from .urban_value_step import assert_equal
from .urban_v3_step import candidate
from .urban_v4 import GAP, latent, lock
from .urban_v5_control import step as control

ROOT = RESULTS/'URBAN_D_VALUE_V5_20261213'
TRAIN = tuple(tuple((7+v+7*j,3*j,20271801+4*v+j) for j in range(4)) for v in range(8))
TEST = ((48,3,20271901),(53,6,20271902))
DRAWS = tuple(tuple(range(850000+8*v,850008+8*v)) for v in range(8))
SAVE = (1,4,8)


def identity(source):
    info = provenance(source)
    here = Path(__file__).parent
    files = [here/(k+'.py') for k in ('urban_v5','urban_v5_control','urban_v4','urban_v4_step',
                                      'urban_v3_step','urban_step_review')]
    files += [PROJECT/'edge_d'/f for f in ('row_policy.py','bounded_density.py','paired_readout.py')]
    files.append(PROJECT/'research'/ROOT.name/'PROTOCOL.md')
    info['source_sha256'].update({p.relative_to(PROJECT).as_posix():digest(p) for p in files})
    for key in ('lr','clip','optimizer'):
        del info[key]
    info.update(train=TRAIN,test=TEST,train_draws=DRAWS,test_draws=[],planned_gs=368,
                sigma='StartupScale.sigma, B matched total energy',head='bounded density',
                A='V4 low Adam 3e-4 clip 5',B='Gaussian readout mean, KL <= 0.5',
                versions=SAVE,relative_gap=GAP,limit_s=30,
                registration='eb4e0fda3b8519ebed9c97ae0b7d9596b1741f17')
    return info


def fresh(seed,p,state):
    model,opt,scale = candidate(seed,state)
    if p=='B':
        return PairedReadout(model,state,scale.sigma).eval(),None,scale
    require(p in 'AI','Unknown policy')
    return model,opt,scale


@torch.no_grad()
def draw(agent,state,p,v,i=None):
    model,_,scale = agent
    m = model.scores(state)-scale.offset
    if i is None:
        return m,m.clone(),None
    if p=='A':
        z,logp = latent(m,scale.sigma,DRAWS[v][i])
    else:
        u = probes(DRAWS[v])[i]
        z = model.scores(state,u)-scale.offset
        logp = -.5*(u.square()+math.log(2*math.pi)).sum()
    return m,z,logp


def assign(out,hw,state,agent,s,p,v,name,i=None):
    m,z,logp = draw(agent,state,p,v,i)
    head = BoundedDensityHead(*resources(hw),GAP)
    head.time_limit_s = 30.
    first = None
    for rep in range(2 if i is None else 1):
        try:
            sol = head.solve(z.numpy())
        finally:
            dump(out/'certs'/f'{name}_{rep}.json',dict(head.certificate,
                 latent=sha256(z.numpy()).hexdigest(),seed=s,policy=p,version=v,index=i))
        if first is None:
            first = sol
        require(legal(sol.matrix,hw) and np.array_equal(sol.matrix,first.matrix)
                and first.objective==sol.objective,'Invalid or unstable output')
    a = Proposal(first,m,z,logp)
    key = None if i is None else (DRAWS[v][i] if p=='A' else f'{v}:{i//2}:{i%2}')
    tag = metadata(agent,a,s,v,'mean' if i is None else 'train',key)
    tag.update(policy=p,index=i,sigma=agent[2].sigma,solver_upper_bound=first.upper_bound,
               solver_gap=max(0.,first.upper_bound-first.objective)/max(1,abs(first.objective)),
               action_sha256=sha256(first.matrix).hexdigest())
    return a,tag


def simulate(out,city,lib,w,cases,n,groups,label):
    path = out/(label+'.json')
    stamp = lock(path,groups)

    def group(case):
        actions = {k:a.solution.matrix for k,(a,t) in groups[case[2]].items()}
        tags = {k:t for k,(a,t) in groups[case[2]].items()}
        require(len(actions)==(8 if n==1 else 14) and digest(path)==stamp,'Plan drift')
        def run_one(case,n,actions):
            return run_group(out/str(case[2]),city,lib,w,*case,n,actions)
        return execute(run_one,case,n,actions,tags)

    # Solver calls stay on the main thread. Each tape has an independent physical engine.
    with ThreadPoolExecutor(max_workers=2) as pool:
        rows = [r for block in pool.map(group,cases) for r in block]
    require(digest(path)==stamp and len({r['request_sha256'] for r in rows})==len(cases)
            and all(r['matrix_sha256']==r['action_sha256'] for r in rows),'Physical identity')
    return rows


def advance(agent,state,p,v,actions,rewards):
    if p=='A':
        return control(agent,state,DRAWS[v],actions,rewards,v)
    model = agent[0]
    before = fingerprint(model)
    for i,a in enumerate(actions):
        m,z,ll = draw(agent,state,p,v,i)
        require(torch.equal(m,a.mean) and torch.equal(z,a.latent)
                and torch.equal(ll,a.log_density),'Old or mismatched readout sample')
    record = model.ascend(probes(DRAWS[v]),rewards)
    with torch.no_grad():
        shift = model.scores(state)-agent[2].offset-actions[0].mean
    record.update(shift=components(shift.numpy()),model_before=before,model_after=fingerprint(model),
                  rewards=rewards,draws=DRAWS[v],mode='paired')
    return record


def save_restore(out,agent,state,s,p,v,commit):
    model,opt,scale = agent
    path = out/f's{s}_{p}_v{v}.pt'
    with path.open('xb') as f:
        torch.save(dict(seed=s,policy=p,version=v,train_gs=8*v,commit=commit,scale=vars(scale),
                        model=model.state_dict(),optimizer=opt.state_dict() if opt else None,
                        torch_rng=torch.get_rng_state(),next_draws=DRAWS[v] if v<8 else None,
                        fingerprint=fingerprint(model)),f)
    raw = torch.load(path,weights_only=True,map_location='cpu')
    back = fresh(s,p,state)
    back[0].load_state_dict(raw['model'])
    if opt:
        back[1].load_state_dict(raw['optimizer'])
        assert_equal(opt.state_dict(),back[1].state_dict())
    torch.set_rng_state(raw['torch_rng'])
    require(fingerprint(model)==fingerprint(back[0])==raw['fingerprint']
            and raw['scale']==vars(back[2]) and raw['train_gs']==8*v
            and raw['commit']==commit and raw['next_draws']==(DRAWS[v] if v<8 else None),
            'Checkpoint drift')
    return back,digest(path)


def trial(out,preflight):
    torch.set_num_threads(1)
    start = time.perf_counter()
    city = city_profile()
    hw = city['hardware']
    state = cold(hw)
    lib,w,source = _runtime(json.loads(_sealed(STUDY/'receipt.json',RECEIPT_SHA)),city)
    info = identity(source)
    dump(out/'identity.json',info)
    (out/'certs').mkdir()
    agents = {(s,p):fresh(s,p,state) for s,p in product(SEEDS,'AB')}
    frozen = {(s,'I',0):fresh(s,'I',state) for s in SEEDS}
    initial = {}
    for s in SEEDS:
        x = draw(agents[s,'A'],state,'A',0)[0]
        y = draw(agents[s,'B'],state,'B',0)[0]
        require(torch.equal(x,y),'Different initialization')
        initial[s] = dict(mean=sha256(x.numpy()).hexdigest(),scale=vars(agents[s,'A'][2]),
                           basis=agents[s,'B'][0].basis.tolist())
    dump(out/'initial.json',initial)
    if preflight:
        for (s,p),agent in agents.items():
            assign(out,hw,state,agent,s,p,0,f's{s}_{p}_probe',0)
        print('PREFLIGHT_OK',info['commit'],'0 GS',flush=True)
        return

    train = []
    for v,cases in enumerate(TRAIN):
        groups = {}
        for j,(_,_,key) in enumerate(cases):
            group = groups[key] = {}
            for (s,p),agent in agents.items():
                for i in (2*j,2*j+1):
                    name = f's{s}_{p}_v{v}_d{i}'
                    group[name] = assign(out,hw,state,agent,s,p,v,name,i)
        rows = simulate(out,city,lib,w,cases,1,groups,f'train_lock{v}')
        train.extend(rows)
        table(out/f'batch{v}.csv',rows)
        updates = {}
        for (s,p),agent in agents.items():
            data = [r for r in rows if r['seed']==s and r['policy']==p]
            require(len(data)==8 and all((r['index'],r['version'],r['model'],r['demand'])==
                (i,v,fingerprint(agent[0]),cases[i//2][2]) for i,r in enumerate(data)),
                'Off-policy sample')
            actions = [groups[r['demand']][r['arm']][0] for r in data]
            rewards = [json.loads((out/str(r['demand'])/(r['arm']+'.jsonl')).read_bytes())
                       ['reward_raw'] for r in data]
            require(rewards==[r['reward'] for r in data],'Wrong reward')
            stats = advance(agent,state,p,v,actions,rewards)
            restored,h = save_restore(out,agent,state,s,p,v+1,info['commit'])
            updates[f's{s}_{p}'] = dict(**stats,checkpoint=h)
            if v+1 in SAVE:
                frozen[s,p,v+1] = agent
            agents[s,p] = restored
        dump(out/f'update{v+1}.json',updates)
        print('STEP',v+1,'gs',len(train),'seconds',time.perf_counter()-start,
              {k:round(sum(st['rewards'])/8,3) for k,st in updates.items()},flush=True)
    table(out/'train.csv',train)

    ready = {}
    for (s,p,v),agent in frozen.items():
        name = f's{s}_{p}_v{v}'
        ready[name] = assign(out,hw,state,agent,s,p,v,name)
    test = simulate(out,city,lib,w,TEST,4,{key:ready for _,_,key in TEST},'test_lock')
    table(out/'summary.csv',test)
    rows = train+test
    tapes = {r['request_sha256']:r['arrived'] for r in rows}
    require(len(tapes)==34 and len(train)==256 and len(test)==28
            and sum(r['gs'] for r in rows)==368 and digest(S_FILE)==S_SHA
            and digest(PROJECT/source['dll'])==source['dll_sha256']
            and sha256(w).hexdigest()==source['scheduler']['s24'] and info==identity(source),
            'Runtime, source or budget drift')
    record = dict(status='PHYSICS_VERIFIED',commit=info['commit'],train_gs=256,test_gs=112,
                  updates=dict(D=32,S=0,T=0),distinct=sum(tapes.values()),
                  scored=sum(r['arrived'] for r in rows),
                  max_work_error=max(r['max_work_error'] for r in rows),
                  max_capacity_error=max(r['max_capacity_error'] for r in rows),
                  seconds=time.perf_counter()-start)
    dump(out/'receipt.json',dict(**record,hashes={p.relative_to(out).as_posix():digest(p)
         for p in sorted(out.rglob('*')) if p.is_file()}))
    print('RESULT',record,flush=True)


def run(out,*,preflight):
    require(out.parent==ROOT.resolve(),'Use a fresh V5 output directory')
    out.mkdir(parents=True,exist_ok=False)
    try:
        trial(out,preflight)
    except Exception:
        dump(out/'failure.json',dict(trace=traceback.format_exc()))
        raise
