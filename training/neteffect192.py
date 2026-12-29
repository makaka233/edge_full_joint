"""Counterfactual net CPU response, original H7 sampler and physical world."""
import argparse
from copy import copy
import json
from pathlib import Path
import time

import numpy as np
import torch

from training import agent192 as agent, admission192 as h7, stagebalance192 as h8
from training import category192 as cat, bracket192 as bracket
from training.run192 import start, write
from research.REBUILD192.paired_runs import read, require
from simulation.world192 import OUT, STEP
from simulation.catalog192 import draw, provision, M, key

SOURCE=OUT/"h7_login"
PRESSURE=OUT/"after_entry_b"
CHECK="714716cdd07174412e972fe1e515132875dfb4dee1930b70b1776e9e0c0f054d"
FROZEN="0c68776163f686e162dfdb4894e093dba76c2e7fdd78e212168ea639c6640a47"
ARMS=("original","compress","net")


def response(resp):
    """No changes to learned parameters or wire data."""
    new=copy(resp)
    new.table=resp.table.copy()
    grid=np.arange(513,dtype=float)/512
    y=np.maximum(0.,grid[:,None]-np.arange(32)/32.)@resp.coef[0]
    new.table[0]=np.expm1(np.maximum(y,0.))
    require(np.isfinite(new.table).all() and new.table[0,0]==0.,'invalid readout')
    return new


def original(w, actor, resp, rates, rng, market=None):
    if market is None:
        return agent.sample(w,actor,resp,rates,rng)
    return bracket.policy(w,actor,resp,rates,rng,market)[0]


def convert(raw):
    """The existing ABI returns asinh(40 delta); preserve its reversible encoding."""
    raw[:-1,3]=np.arcsinh(40*np.arcsinh(np.sinh(raw[:-1,3])/40))


@torch.no_grad()
def draw_trace(w, actor, response, rates, rng, market=None):
    """Same native Flow, legal extension and extended Gumbel race as H8."""
    s = w.s
    n, size = s.n, M*s.n
    z = agent.features(w, rates)
    b, c = (y.numpy() for y in actor(z))
    rates = np.ascontiguousarray(rates, dtype="d")
    mix = None
    if market is not None:
        require(not w.t, "unexpected opening")
        np.testing.assert_allclose(market.mean(0), rates.sum(0), rtol=1.e-12, atol=1.e-13)
        mix = h8.Mixture(s.work, w.caps[w.t, :n], response.table[0], market)
    lib = agent._flow()
    flow = lib.e192_flow(n, s.edges, *map(agent.ptr, (s.route, s.dst, s.entry, s.work, s.mb,
                                                      w.caps[w.t], rates, response.table)))
    if not flow:
        raise agent.native_error()
    prev = -1
    ids, lp, masks, dyn = [], [], [], []
    x = np.zeros((M, n), np.uint8)
    load = np.zeros(n+s.edges)
    lost, span = 0, 0.
    try:
        with agent.Prefix(s, w.pins) as prefix:
            for _ in range(size+1):
                mask = prefix.choices(prev).astype(bool)
                raw = np.zeros((size+1, 5), dtype="d")
                if lib.e192_next(flow, prev, agent.ptr(mask), agent.ptr(raw), agent.ptr(load)):
                    raise agent.native_error()
                if mix is not None and mask[:-1].any():
                    use = mask[:-1]
                    cpu = mix.delta().ravel()[use]
                    if len(market) == 1:
                        np.testing.assert_allclose(cpu, np.sinh(raw[:-1, 3][use])/40,
                                                   rtol=2.e-11, atol=2.e-12)
                    else:
                        raw[:-1, 3][use] = np.arcsinh(40*cpu)
                convert(raw)
                d = agent.contextual(raw, mask, n)
                scores = b+np.einsum("ij,ij->i",d,c)
                scores[~mask] = -np.inf
                shifted = scores-scores.max()
                valid = shifted[mask]
                require(len(valid) and np.isfinite(valid).all(), "nonfinite scores")
                span = max(span, -float(valid.min()))
                vanish = int((np.exp(valid) == 0).sum())
                lost += vanish
                normal = np.logaddexp.reduce(valid) if vanish else np.log(np.exp(shifted).sum())
                j = int(np.argmax(scores+agent.race(rng, len(scores))))
                require(mask[j], "illegal selection")
                ids.append(j)
                masks.append(mask)
                dyn.append(d)
                lp.append(shifted[j]-normal)
                if j == size:
                    break
                x.flat[j] = 1
                if mix is not None:
                    mix.add(*divmod(j, n))
                prev = j
    finally:
        lib.e192_finish(flow)
    require(ids[-1] == size, "missing STOP")
    w.check(x)
    if mix is not None:
        np.testing.assert_allclose(mix.load.mean(0), load[:n], rtol=1.e-12, atol=1.e-13)
    return agent.Trace(z, np.stack(masks), np.stack(dyn), np.asarray(ids), np.asarray(lp),
                         x, load, False, lost, span)



def sources():
    require(cat.sha(PRESSURE/'summary.json')==CHECK,"pressure")
    cases=read(PRESSURE/'summary.json')
    require(cat.sha(PRESSURE/'incidents.jsonl')==cases['files']['incidents.jsonl'],'case list')
    risk=[json.loads(x) for x in (PRESSURE/'incidents.jsonl').read_bytes().splitlines()]
    logs=cat.audit.field.prefix(SOURCE,1280)['episodes'][4*896:]
    sub=[r for r in logs if r['backlog']>1.e4]
    require(len(sub)==len(risk)==19,"count")
    rows=[]
    for row,mark in zip(sub,risk,strict=True):
        require((row['update'],row['arm'],row['index'])==(mark['update'],mark['arm'],mark['system']),'case')
        rows.append(dict(kind='hot' if mark['t'] else 'cold',row=row,stage=mark['stage'],step=mark['t']))
    for i in range(19293120,19293144):
        rows.append(dict(kind='audit',row=dict(index=i,arm=0,seed=key('audit',i,'eval'),split='audit',update=None)))
    return rows


@torch.no_grad()
def run(spec,out):
    row=spec['row']
    u,arm,i=row['update'],row['arm'],row['index']
    name=f"{row['split']}_{u}_{i}_{arm}"
    model,sha=h7.frozen(SOURCE.name,1280 if u is None else u-1)
    if u is None:
        require(sha==FROZEN,'wrong weights')
    s=provision(draw(row['split'],i))
    tape=s.exogenous(STEP*12)
    evidence=dict(index=i,label=name,kind=spec['kind'],sha=sha)
    for mode in ARMS:
        m=list(model)
        if mode=='net':
            m[2]=response(m[2])
        r,archive,errors=cat.episode(s,tape,m,row,original if mode=='original' else draw_trace)
        if mode=='original':
            baseline=r
            a=archive
            if u is not None:
                path=SOURCE/f"e{u:05d}_{i}_{arm}.npz"
                v=json.loads(json.dumps(r,allow_nan=False,default=lambda x:x.tolist()))
                require(cat.compat.row_bytes(v)==cat.compat.row_bytes(row),'reference row')
                with np.load(path,allow_pickle=False) as f:
                    cat.laterow192.check_tape(archive,dict(f))
                evidence['reference']=cat.sha(path)
        else:
            require(cat.audit.history.identity(baseline,a)==cat.audit.history.identity(r,archive),'external mismatch')
            for k in ('rates','market','opening','indices','history'):
                np.testing.assert_array_equal(a[k],archive[k])
        path=out/f"{name}_{mode}.npz"
        with path.open('xb') as f:
            np.savez_compressed(f,**archive)
        stored=cat.audit.prior.tape(path,cat.audit.H7,r)
        cat.laterow192.check_tape(archive,stored)
        cat.audit.history.market_check(stored,r,model[3])
        evidence[mode]=dict(**cat.describe(r,archive,errors,spec),file=path.name,archive=cat.sha(path))
    write(out/(name+'.json'),evidence)
    return evidence


def compare(docs, left, right):
    mapped=[dict(h8=d[left],category=d[right],kind=d['kind'],index=d['index'],label=d['label'],
                 delay_change_s=d[right]['delay']-d[left]['delay']) for d in docs]
    if not mapped:
        return {}
    d=cat.compare(mapped)
    d['base'],d['probe']=d.pop('h8'),d.pop('category')
    return dict(left=left,right=right,**d)


def report(rows):
    fresh=[r for r in rows if r['kind']=='audit']
    past=[r for r in rows if r['kind']!='audit']
    require(len(rows)==43 and len(past)==19 and len(fresh)==24,'inventory')
    result={}
    for a,b in (('original','compress'),('original','net'),('compress','net')):
        groups=dict(audit=fresh,stable=[r for r in fresh if r[a]['stable'] and r[b]['stable']],
                    past=past,cold=[r for r in past if r['kind']=='cold'],hot=[r for r in past if r['kind']=='hot'])
        result[b+'_vs_'+a]={k:compare(d,a,b) for k,d in groups.items()}
    gates={}
    for b in ('compress','net'):
        g=result[b+'_vs_original']
        v=g['past']['probe']
        gates[b]=bool(all(v[k]<result[q+'_vs_original']['past'][ref][k]
                          for q,ref in ((b,'base'),('net' if b=='compress' else 'compress','probe'))
                          for k in ('severe','unstable','weighted_s'))
                       and not g['audit']['new_unstable'] and g['audit']['relative']<=.02
                       and g['stable'] and g['stable']['relative']<=.02)
    return dict(groups=result, passed=gates, deployments=3*12*len(rows),
                error=max(max(r[a]['errors']) for r in rows for a in ARMS))


def main(argv=None):
    p=argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument('--run',required=True)
    p.add_argument('--workers',required=True,type=int,choices=[1])
    args=p.parse_args(argv)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    t=time.perf_counter()
    specs=sources()
    out=start(args)
    now=read(out/'run.json')
    before=read(SOURCE/'run.json')
    require(now['argv'][1:3]==['study192','neteffect'] and before['dll']==now['dll']
            and all(now['hashes'].get(k)==v for k,v in before['hashes'].items()),'version')
    write(out/'inputs.json',dict(case_sha=CHECK,policy_sha=FROZEN,specs=specs,
          protocol_sha=cat.sha(Path('research/REBUILD192/NET_EFFECT.md'))))
    results=[]
    try:
        for spec in specs:
            results.append(run(spec,out))
            print(len(results),results[-1]['label'],round(time.perf_counter()-t,1),flush=True)
        document=report(results)
        document.update(seconds=time.perf_counter()-t,inputs=cat.sha(out/'inputs.json'),
                        cases={r['label']:cat.sha(out/(r['label']+'.json')) for r in results})
        write(out/'summary.json',document)
    except Exception as exc:
        write(out/'error.json',dict(completed=len(results),error=repr(exc)))
        raise
