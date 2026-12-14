"""D06_IMPL01. Invoke via main.py physical --d06 check|run."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import numpy as np
import torch

from agents.deployment.actor import D02Actor
from agents.deployment.d06 import Actor, BLOCKS
from comparison.d06_physical import State, Tape, advance, connect
from comparison.env_acceptance import arrivals, plan, sanity, write
from comparison.env_mix import layouts
from comparison.physical import (H, PROJECT, build, initial, rate_forecast, stratified_pilot)
from simulation.demand_mix import MixDemand
from simulation.reward import legal
from training.d06 import Learner, Outcome, Sample

INITS = (13,14)
TRAIN = tuple(range(126601,126609))
HOLDOUT = tuple(range(126701,126705))
CHECKPOINTS = (0,2,4)


def keys(*args):
    return [int(np.random.SeedSequence((606,*args,j)).generate_state(1)[0]) for j in range(6)]


def model(seed,role):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed if not role else seed+6000)
        return Actor()


def fingerprint(actor):
    raw = sha256()
    for k,v in actor.state_dict().items():
        raw.update(k.encode())
        raw.update(v.detach().numpy().tobytes())
    return raw.hexdigest()


def check(lib,out):
    old = layouts()
    sanity(lib,dict(staged=old['A']),out)
    d = model(13,0)
    dec = d.decode
    if dec.width!=836:
        raise AssertionError('eligibility')
    random = torch.randn(128,28,32,generator=torch.Generator().manual_seed(600))
    actions = dec(random)
    if not all(legal(x.numpy()) for x in actions) or (actions & ~dec.fit).any():
        raise AssertionError('infeasible')
    targets = torch.cat((torch.tensor(np.stack(list(old.values())),dtype=torch.bool),actions))
    z = targets.double()*2-1
    z.scatter_(-1,targets.long().argmax(-1,keepdim=True),2.)
    if not torch.equal(dec(z),targets):
        raise AssertionError('incomplete support')
    if (actions & ~dec(random.double()+.5)).any():
        raise AssertionError('global monotonicity')
    for i in range(28):
        indicator = torch.zeros_like(random[0])
        indicator[i] = 1
        inc = dec.split(indicator)[1]
        if (actions[:,i] & ~dec(random.double()+inc)[:,i]).any():
            raise AssertionError('allocation monotonicity')
    state = State(lib)
    obs = state.observe(0,[])
    trial = d.propose(obs,keys(13,0))
    state.deploy(trial[0][0].numpy().astype('uint8'))
    altered = replace(obs,phase=-obs.phase)
    if not torch.equal(d.propose(altered),d.propose(obs)):
        raise AssertionError('phase leak')
    state.close()
    # Fork with a real request spanning the period boundary.
    state = State(lib)
    state.deploy(old['A'])
    rows = arrivals(MixDemand(126510).read(0,2),0)
    rows['t'] = H-.0001
    state.step(rows,H)
    path = out/'check.snap'
    identity = state.save(path)
    branch = state.fork(path)
    count = int(state.ages(1)[0,1])
    if count!=len(rows) or count==0:
        raise AssertionError('missing boundary cohort')
    for run in (state,branch):
        run.deploy(old['B'])
        run.step(rows[:0],H+20)
    if not np.array_equal(state.ages(1),branch.ages(1)) or state.ages(1)[0,1]:
        raise AssertionError('forked cohort differs or failed')
    for u,v in zip(state.stat(),branch.stat()):
        np.testing.assert_array_equal(u,v)
    if lib.review_hash(state.handle)!=lib.review_hash(branch.handle):
        raise AssertionError('fork dispatch differs')
    state.close()
    branch.close()
    return dict(legal=len(actions),certificates=len(z),row_checks=28*len(random),
                submitted_readback=True,masked_phase=True,boundary_live=count,
                fork_sha=identity,identical_continuation=True)


def rollout(lib,out,tag,tape,policy,init,pool,*,training=False,swapped=None,hold=False,draw=False):
    """One preselected physical path. Counterfactuals never feed the next action."""
    state = State(lib)
    trajectory,records,masks = [],[],[]
    arrays = {}
    try:
        for p in range(4):
            stem = f'{tag}-p{p+1}'
            obs = state.observe(p,tape.counts[:p])
            role = int(p>0)
            prior = state.ages(p)
            random_keys = None
            base = other = None
            with torch.no_grad():
                if isinstance(policy,np.ndarray):
                    moves = [policy]
                elif hold and p:
                    moves = [masks[0]]
                elif isinstance(policy,D02Actor):
                    moves = [policy.propose(obs).matrix.numpy().astype('uint8')]
                elif training or draw:
                    random_keys = keys(init,tape.seed,p,0 if training else 1)
                    acts,base,other = policy[role].propose(obs,random_keys)
                    moves = list(acts.numpy().astype('uint8'))
                    if draw:
                        moves = moves[:1]
                    arrays[stem+'-z'] = torch.stack((base,other)).numpy()
                else:
                    moves = [policy[role].propose(obs).numpy().astype('uint8')]
                    if swapped is not None and p:
                        wrong = replace(obs,counts=torch.tensor(np.stack(swapped.counts[:p]),
                                                                dtype=torch.float32))
                        moves += [policy[role].propose(wrong).numpy().astype('uint8'),masks[-1]]
            masks.append(moves[0])
            arrays[stem+'-x'] = np.stack(moves)
            snap = out/(stem+'.snap')
            identity = state.save(snap)
            # Fork all distinct alternatives BEFORE advancing the main path.
            unique = {}
            index = []
            for j,x in enumerate(moves):
                ident = x.tobytes()
                if ident not in unique:
                    unique[ident] = (j,state if j==0 else state.fork(snap))
                index.append(unique[ident][0])
            snap.unlink()
            tasks = {j:pool.submit(advance,arm,moves[j],tape,p,prior,out/f'{stem}-b{j}',j==0)
                     for j,arm in unique.values()}
            results = {j:t.result() for j,t in tasks.items()}
            branches = [results[j] for j in index]
            rec = dict(period=p+1,snapshot=identity,keys=random_keys,reuse=index,
                prior_pending=int(prior[:,1].sum()),branches=branches,
                seconds=sum(v['elapsed'] for v in results.values()),
                extra_tail=sum(v['tail_s'] for v in results.values()))
            if training:
                sample = Sample(obs,base,other,tuple(Outcome(v['elapsed'],v['score']) for v in branches))
                rec['weights'] = sample.weights()
                rec['flips'] = [int((x!=moves[0]).sum()) for x in moves[1:]]
                records.append(sample)
            trajectory.append(rec)
            if state.stopped:
                break
        summary = state.overall(masks)
        summary.update(seed=tape.seed,tag=tag,period_data=trajectory,tapes=tape.hashes,
                       seconds=sum(x['seconds'] for x in trajectory),
                       tail_s=sum(x['extra_tail'] for x in trajectory))
        np.savez_compressed(out/(tag+'.npz'),**arrays)
        write(out/(tag+'.json'),summary)
        return summary,records
    finally:
        state.close()


def train(lib,out,sha):
    policies = {i:[model(i,r) for r in (0,1)] for i in INITS}
    learners = {i:[Learner(a) for a in pair] for i,pair in policies.items()}
    progress = []
    pilots,rates = [],[]
    def save(epoch):
        for i in INITS:
            path = out/f'init{i}-round{epoch}.pt'
            torch.save(dict(sha=sha,weights=[a.state_dict() for a in policies[i]]),path)
            write(path.with_suffix('.json'),dict(sha=sha,epoch=epoch,init=i,
                     actors=[fingerprint(a) for a in policies[i]],sha256=sha256(path.read_bytes()).hexdigest()))
    save(0)
    with ThreadPoolExecutor(4) as paths, ThreadPoolExecutor(12) as physical:
        for step in range(4):
            tapes = list(paths.map(Tape,TRAIN[2*step:2*step+2]))
            for tape in tapes:
                for p in range(4):
                    rates.append(tape.counts[p].sum(0)/H)
                    pilots.append(stratified_pilot(tape.periods[p],np.random.default_rng(tape.seed*10+p)))
            jobs = {(i,t.seed):paths.submit(rollout,lib,out,f'train-{i}-{t.seed}',t,
                                   policies[i],i,physical,training=True) for i in INITS for t in tapes}
            batch = {k:j.result() for k,j in jobs.items()}
            for i in INITS:
                samples = [rec for t in tapes for rec in batch[i,t.seed][1]]
                updates = [learners[i][r].update(
                    [s for s in samples if bool(len(s.observation.counts))==bool(r)],2 if r==0 else 6)
                    for r in (0,1)]
                report = dict(init=i,round=step+1,roles=updates,states=len(samples),
                              settled=sum(not batch[i,t.seed][0]['severe'] for t in tapes))
                progress.append(report)
                print('training',i,step+1,len(samples),'states',report['settled'],'settled',flush=True)
            write(out/'updates.json',dict(sha=sha,updates=progress))
            if step+1 in CHECKPOINTS:
                save(step+1)
    # The static prior is fixed using only training arrivals. Preserve real
    # interarrival gaps within each planning stratum and concatenate in time.
    rng = np.random.default_rng(126600)
    chunks = [p[20*j:20*j+20] for p in pilots for j in range(20)]
    selected = [chunks[j].copy() for j in rng.choice(len(chunks),60,replace=False)]
    offset = 0.
    for a in selected:
        a['t'] += offset-a['t'][0]+.008
        offset = a['t'][-1]
    pilot = np.concatenate(selected)
    moments = rate_forecast(rates)
    starts = [initial(j) for j in (41,42,43)]
    def search(xs,whole):
        candidates = [plan(lib,x,pilot,moments,310+j,whole,4500) for j,x in enumerate(xs)]
        return min(candidates,key=lambda pair:pair[0])[1]
    strong = search([search(starts,True),*starts],False)
    np.savez_compressed(out/'static.npz',strong=strong,pilot=pilot,rates=rates)
    return strong


def evaluate(lib,out,sha,strong):
    controls = dict(strong=strong,**layouts())
    for i in INITS:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(i)
            controls[f'd02-{i}'] = D02Actor().eval()
        for epoch in CHECKPOINTS:
            path = out/f'init{i}-round{epoch}.pt'
            frozen = torch.load(path,map_location='cpu',weights_only=True)
            if frozen['sha']!=sha:
                raise ValueError('wrong frozen version')
            pair = [model(i,r).eval() for r in (0,1)]
            for a,w in zip(pair,frozen['weights']):
                a.load_state_dict(w)
            if [fingerprint(a) for a in pair]!=json.loads(path.with_suffix('.json').read_text())['actors']:
                raise ArithmeticError('changed policy')
            controls[f'd06-{i}-{epoch}'] = pair
            if epoch==4:
                controls[f'hold-{i}'] = pair
                controls[f'draw-{i}'] = pair
    result = {}
    with ThreadPoolExecutor(10) as paths, ThreadPoolExecutor(12) as physical:
        for pair in (HOLDOUT[:2],HOLDOUT[2:]):
            tapes = list(paths.map(Tape,pair))
            jobs = {}
            for name,policy in controls.items():
                for j,tape in enumerate(tapes):
                    tag = f'eval-{name}-{tape.seed}'
                    full = name.startswith('d06-') and name.endswith('-4')
                    i = int(name.split('-')[1]) if '-' in name else 0
                    jobs[tag] = paths.submit(rollout,lib,out,tag,tape,policy,i,physical,
                            swapped=tapes[1-j] if full else None,
                            hold=name.startswith('hold-'),draw=name.startswith('draw-'))
            for key,future in jobs.items():
                entry = future.result()[0]
                result[key] = {k:v for k,v in entry.items() if k not in ('period_data','tapes')}
            print('holdout',pair,'complete',flush=True)
    return result


def experiment(lib,out,sha):
    strong = train(lib,out,sha)
    result = evaluate(lib,out,sha,strong)
    write(out/'summary.json',dict(sha=sha,results=result))


def run(out,mode):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    sha = subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    lib,meta = build(out,acceptance=True)
    connect(lib)
    sources = ('agents/deployment/d06.py','training/d06.py','comparison/d06.py',
               'comparison/d06_physical.py','comparison/env_acceptance.cpp',
               'comparison/physical.py','simulation/demand_mix.py')
    write(out/'manifest.json',dict(sha=sha,mode=mode,initializations=INITS,train=TRAIN,
           holdout=HOLDOUT,checkpoints=CHECKPOINTS,torch=str(torch.__version__),numpy=np.__version__,
           code={k:sha256((PROJECT/k).read_bytes()).hexdigest() for k in sources},**meta))
    checks = check(lib,out)
    write(out/'checks.json',checks)
    print(checks,flush=True)
    if mode=='run':
        experiment(lib,out,sha)
