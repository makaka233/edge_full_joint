"""D06_IMPL01 retrospective audit. No policy updates, no simulation rollouts."""
from collections import defaultdict
from hashlib import sha256
import ctypes as C
import json
import os
import subprocess

import numpy as np
import torch

from agents.deployment.d06 import Matrix, BLOCKS
from comparison.d06_physical import connect
from comparison.env_acceptance import write
from comparison.environment_math import Envelope, tables, solve
from comparison.physical import E, H, S, validate, build
from simulation.demand_mix import MixDemand
from simulation.reward import holding_cost,system_reward
from training.d06 import Outcome,compare


def read(p):
    return json.loads(p.read_text(encoding='utf8'))


def require(ok,why):
    if not ok:
        raise ValueError(why)


def load_test(x,rates,table):
    """Demand-rate feasibility of a fixed placement, with no policy access."""
    bound = Envelope(x.astype(bool),table)
    rhs = np.zeros(bound.eq.shape[0])
    rhs[:320] = rates.ravel()
    joint,error = solve(bound.cost,bound.peak,np.zeros(168),bound.beq,rhs)
    stage = rates.sum(0)[np.repeat(np.arange(10),list(map(len,S['services'])))]*S['work']
    cpu = np.asarray(E['cpu'])
    limits = []
    for hosts in x.astype(bool):
        must = ~x[:,~hosts].any(1)
        limits.append(dict(stages=np.flatnonzero(must).tolist(),hosts=np.flatnonzero(hosts).tolist(),
            work=float(stage[must].sum()),capacity=float(cpu[hosts].sum()),
            ratio=float(stage[must].sum()/cpu[hosts].sum())))
    return dict(joint=joint,error=error,restricted=max(limits,key=lambda a:a['ratio']))


def scene(lib,path,x,when,live):
    engine = lib.fast_create(0)
    try:
        require(lib.fast_restore_state(engine,os.fsencode(path))==0,'restore')
        require(abs(lib.fast_now(engine)-when)<1e-6 and lib.fast_active(engine)==live,'time/count')
        mask = np.empty_like(x)
        lib.fast_read_layout(engine,mask.ctypes.data)
        np.testing.assert_array_equal(x,mask)
        c,f,w = np.empty(x.shape),np.empty(x.shape),np.empty(104)
        require(lib.fast_snapshot_state(engine,c.ctypes.data,f.ctypes.data,w.ctypes.data)==0,'state')
        return dict(largest_stage=int(c.sum(1).argmax()),largest_stage_work=float(c.sum(1).max()),
                    max_node_s=float((c.sum(0)/E['cpu']).max()),
                    max_link_s=float((w/E['directed_bandwidth_mbps']).max()))
    finally:
        lib.fast_destroy(engine)


def verify(folder,out):
    torch.set_num_threads(1)
    sha = subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    info = read(folder/'manifest.json')
    result = read(folder/'summary.json')
    require(info['sha']==result['sha'],'revision')
    dec,table = Matrix(),tables()
    lib,_ = build(out,acceptance=True)
    connect(lib)
    lib.fast_restore_state.argtypes = [C.c_void_p,C.c_char_p]
    lib.fast_active.argtypes = [C.c_void_p]
    counts,hashes = {},{}
    for seed in info['train']+info['holdout']:
        counts[seed],hashes[seed] = [],[]
        d = MixDemand(seed)
        for j in range(4):
            h = sha256()
            for t in range(j*H,(j+1)*H,600):
                h.update(d.read(t,t+600).tobytes())
            hashes[seed].append(h.hexdigest())
            counts[seed].append(d.counts.copy())
            d.advance()
    train = [read(p) for p in sorted(folder.glob('train-*.json'))]
    evaluation = [read(folder/(key+'.json')) for key in sorted(result['results'])]
    require(len(train)==16 and len(evaluation)==60,'trial counts')
    events,failures,loads,flips = [],{},{},{}
    static = np.load(folder/'static.npz')['strong']
    for trial in train+evaluation:
        tag = trial['tag']
        seed = trial['seed']
        require(trial['tapes']==hashes[seed],tag)
        if trial['severe']:
            require(trial['mean_ms'] is None and trial['original_return'] is None and
                    abs(trial['longest_over_s']-30)<1e-6,'early score')
        else:
            require(trial['completed']==trial['arrivals']==sum(c.sum() for c in counts[seed]),
                    'unmatched counts')
        with np.load(folder/(tag+'.npz')) as fields:
            for j,s in enumerate(trial['period_data']):
                stem = f'{tag}-p{j+1}'
                matrices = fields[stem+'-x']
                arms = s['branches']
                require(len(matrices)==len(arms),'action count')
                for b,(x,a) in enumerate(zip(matrices,arms)):
                    validate(x,False)
                    require(a['matrix_sha']==sha256(x.tobytes()).hexdigest(),'matrix')
                    if a['severe']:
                        require(a['score'] is None and a['mean_ms'] is None,'failed arm scored')
                        if s['reuse'][b]==b:
                            path = folder/f'{stem}-b{b}.chk'
                            if path.is_file():
                                require(a['failure_sha']==sha256(path.read_bytes()).hexdigest(),'checkpoint')
                                failures[path.stem] = scene(lib,path,x,j*H+a['elapsed'],a['live'])
                    else:
                        value = system_reward(a['mean_ms']/1000+a['carry_s'],holding_cost(x))
                        require(abs(value-a['score'])<1.e-7,'D score')
                if tag.startswith('train'):
                    base,other = torch.tensor(fields[stem+'-z'])
                    stack = base.repeat(4,1,1,1)
                    stack[1+torch.arange(3),torch.arange(3)] = other
                    np.testing.assert_array_equal(dec(stack.sum(1)).numpy(),matrices)
                    outc = [Outcome(v['elapsed'],v['score']) for v in arms]
                    w = [[compare(outc[0],y),outc[0].success-y.success] for y in outc[1:]]
                    np.testing.assert_allclose(w,s['weights'])
                    diff = (matrices[0]!=matrices[1:]).sum((1,2))
                    np.testing.assert_array_equal(diff,s['flips'])
                    # Maximum extras attainable at fixed position and allocation.
                    z = base.sum(0)
                    full = dec(z+1+z.abs().max())
                    events.append(dict(tag=tag,p=j+1,flips=diff.tolist(),weights=w,
                        replicas=int(matrices[0].sum()),remaining=int(full.sum()-matrices[0].sum().item()),
                        settled=[y.success for y in outc]))
                if tag.startswith('eval-strong'):
                    np.testing.assert_array_equal(static,matrices[0])
                if tag.startswith('eval-d06-') and '-4-' in tag:
                    loads[stem] = [load_test(x,counts[seed][j]/H,table) for x in matrices]
                    init = tag.split('-')[2]
                    with np.load(folder/f'eval-d06-{init}-0-{seed}.npz') as orig:
                        key = f'eval-d06-{init}-0-{seed}-p{j+1}-x'
                        if key in orig:
                            flips[stem] = int((orig[key][0]!=matrices[0]).sum())
    updates = read(folder/'updates.json')['updates']
    require(sum(r['states'] for r in updates)==len(events),'update count')
    credit = {}
    for j,name in enumerate(BLOCKS):
        steps = [r['blocks'][name] for u in updates for r in u['roles'] if r['states']]
        require(all(0<=v['kl']<=.02 for v in steps),'trust region')
        credit[name] = dict(accepted=sum(v['scale']>0 for v in steps),attempted=len(steps),
                 changed=sum(s['flips'][j]>0 for s in events),
                 avg_flips=float(np.mean([s['flips'][j] for s in events])),
                 distinguishable=sum(s['weights'][j][0]!=0 for s in events),
                 survival_pairs=sum(s['weights'][j][1]!=0 for s in events),
                 both_settled=sum(s['settled'][0]*s['settled'][j+1] for s in events))
    arms = defaultdict(list)
    for t in evaluation:
        arms[t['tag'][5:-7]].append(t)
    overview = {}
    for name,rows in arms.items():
        complete = sum(not x['severe'] for x in rows)
        require(sorted(t['seed'] for t in rows)==sorted(info['holdout']),'missing seed')
        overview[name] = dict(settled=complete,stop_periods=[r['periods'] for r in rows],
                 mean_ms=float(np.average([r['mean_ms'] for r in rows],
                    weights=[r['arrivals'] for r in rows])) if complete==len(rows) else None,
                 peak=max(r['peak'] for r in rows))
    def budget(trials):
        steps = [s for t in trials for s in t['period_data']]
        return dict(states=len(steps),proposed=sum(len(s['branches']) for s in steps),
                  executed=sum(len(set(s['reuse'])) for s in steps),
                  seconds=sum(t['seconds'] for t in trials),tail_s=sum(t['tail_s'] for t in trials))
    summary = dict(sha=sha,run_sha=info['sha'],verified_seeds=len(hashes),restored=len(failures),
                   training=budget(train),evaluation=budget(evaluation),held_out=overview,
                   training_settled=sum(not t['severe'] for t in train),feedback=credit,
                   epoch0_to_4=flips,at_max=sum(s['remaining']==0 for s in events))
    write(out/'review.json',summary)
    write(out/'details.json',dict(sha=sha,run_sha=info['sha'],events=events,failures=failures,
                                  retrospective_loads=loads))
    print(summary,flush=True)
