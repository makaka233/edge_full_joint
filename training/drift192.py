"""Factorial diagnostic of frozen decision components at reproduced physical states."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
import time
import numpy as np
import torch
from simulation.catalog192 import draw, provision, key
from simulation.world192 import World, OUT, STEP
from training.agent192 import sample, estimate
from training.management192 import config
from training.fork192 import CASES, probability
from training.run192 import start, write
from training.validate192 import get

CONDITIONS=list(product((512,640),repeat=3))+[(768,)*3]
PATHS=[(i,t,s,512,36,336) for i,t,s,_ in CASES]+[
    (7,0,12,640,0,12),(7,2,12,640,0,12),(11,11,6,640,0,12),
    (28,0,21,640,24,12),(29,0,12,640,24,12)]


def contrasts(obs,metric):
    estimates={k:np.mean([r[metric] for r in v]) for k,v in obs.items()}
    changes={}
    for j,name in enumerate('AFR'):
        diffs=[]
        for k in CONDITIONS[:-1]:
            if k[j]!=512:continue
            other=(*k[:j],640,*k[j+1:])
            diffs.append(estimates[other]-estimates[k])
        changes[name]=[min(diffs),np.mean(diffs),max(diffs)]
    return dict(full=[estimates[(k,)*3] for k in (512,640,768)],effects=changes)


@torch.no_grad()
def run_one(path,models,out):
    ix,t,stage,u,first,length=path
    label=f'h3_duration-{u}-base'
    folder=OUT/f'h3_dev_{first}_{u}'
    s=provision(draw('dev',ix))
    id=f'{ix}_{t}'
    if models[u][-1]!=json.loads((folder/'sources.json').read_bytes())[label]:
        raise ValueError('weights')
    if json.loads((folder/'run.json').read_bytes())['dll']!=json.loads((out/'run.json').read_bytes())['dll']:
        raise ValueError('kernel')
    with np.load(folder/f'{ix}_{label}_0.npz', allow_pickle=False) as r, World(
            s, length*STEP, management=config(s,100.)) as w:
        x=r['x']
        for action in x[:t]:w.advance(action)
        begin=t*STEP
        end=begin+STEP
        frames=r['frames']
        np.testing.assert_array_equal(w.out[:begin],frames[:begin])
        np.testing.assert_array_equal(w.history[:begin],r['history'][:begin])
        rate={k:estimate(v[1],w.history[:begin]).double().numpy() for k,v in models.items()}
        np.testing.assert_array_equal(rate[u],r['rates'][t])
        org=key('dev',ix,'eval')
        ref=sample(w,models[u][0],models[u][2],rate[u],
                   np.random.default_rng(key('dev',ix,('actor',org,0,t))))
        sl=slice(r['count'][:t].sum(),r['count'][:t+1].sum())
        np.testing.assert_array_equal(ref.ids,r['paths'][sl])
        np.testing.assert_array_equal(ref.logp,r['logp'][sl])
        np.testing.assert_array_equal(ref.x,x[t])
        with w.branch() as orig:
            orig.advance(ref.x)
            np.testing.assert_array_equal(orig.out[:end],frames[:end])
        info,probs=probability(ref,models[u][0],stage)
        past_cost=sum(a.sum() for a in w.exposure)
        ref_hist=r['history'][begin:end]
        np.savez_compressed(out/f'{id}_ref.npz',x=ref.x,load=ref.load,paths=ref.ids,logp=ref.logp,
                            history=ref_hist,forecast=np.stack([rate[k] for k in sorted(models)]),**probs)
        observed,ledgers={},[]
        keys=[key('audit',ix,('drift',t,arm)) for arm in range(16)]
        for a,f,m in CONDITIONS:
            rows=[]
            for arm,seed in enumerate(keys):
                tr=sample(w,models[a][0],models[m][2],rate[f],np.random.default_rng(seed))
                with w.branch(end) as c:
                    c.advance(tr.x)
                    np.testing.assert_array_equal(c.history[begin:end],ref_hist)
                    v=c.exposure[-1]
                    np.testing.assert_allclose(past_cost+v.sum(),c.out[end-1,20],rtol=1e-8)
                    stops=np.flatnonzero(tr.ids//s.n==stage)
                    k=int(stops[0])
                    q=len(tr.ids)-1
                    tail=c.out[begin:end]
                    back=int(tail[:,4].max())
                    row=dict(arm=arm,seed=seed,stage_count=len(stops),first=k,placements=q,
                             at_end=int(k==q-1),stop_p=np.exp(tr.logp[-1]),hash=int(c.digest[0]),
                             options=int(tr.mask[-1,stage*s.n:(stage+1)*s.n].sum()),
                             backlog=back,severe=int(back>10000),n=int(ref_hist.sum()),area=v.sum(),
                             cost=v.sum()/ref_hist.sum(),cpu=v[:s.n].sum(),load=tr.load[:s.n].max(),
                             drain_s=c.out[end-1,19]-900*end,sequence=tr.ids,logp=tr.logp)
                    rows.append(row)
                    ledgers.append((tail.copy(),v,tr.x,tr.load))
            observed[(a,f,m)]=rows
        if len({r['hash'] for v in observed.values() for r in v})!=1:raise ValueError('exogenous')
        effects={k:contrasts(observed,k) for k in ('cost','severe','stage_count','at_end','first','placements','stop_p')}
        np.savez_compressed(out/f'{id}.npz',**{k:np.stack(v) for k,v in
                zip(('frames','exposure','x','load'),zip(*ledgers))})
        write(out/f'{id}.json',dict(path=path,reference=info,prior_area=past_cost,effects=effects,
               conditions=[dict(afr=k,rows=v) for k,v in observed.items()]))
        print(id, effects['severe']['full'],effects['cost']['full'],flush=True)
        return dict(path=path,effects=effects)


def main(argv):
    p=argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument('--run',required=True)
    p.add_argument('--workers',type=int,default=3)
    args=p.parse_args(argv)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    models={k:get('h3_duration',k,'base',snapshot=True) for k in (512,640,768)}
    folder=start(args)
    write(folder/'sources.json',{k:v[-1] for k,v in models.items()})
    t0=time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows=list(pool.map(lambda x:run_one(x,models,folder),PATHS))
    write(folder/'summary.json',dict(results=rows,conditions=CONDITIONS,wall=time.perf_counter()-t0))
