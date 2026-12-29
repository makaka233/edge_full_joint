"""A control-plane observation pilot. Only the simulator adapter has physical RNG."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from scipy.special import ndtr, ndtri

from simulation.catalog192 import draw, provision, key, DUTY, AP, B
from simulation.world192 import World, STEP, OUT
from training import ensemble192 as ens
from training.run192 import start, write
from training.management192 import config

MODES=('base','roster','roster_resid','login','login_resid','unlocated')
SOURCE='h6_joint'


def sensor(s):
    """Replay exactly the control-plane initialization. Never generate requests.

    Only the physical adapter visits these random domains. No keys, refresh
    parameters, probability, event hazard or future counts leave this method.
    """
    if not s.sessions:
        raise ValueError('requires session-enabled system')
    def rng(label):
        return np.random.default_rng(key(s.split,s.index,label))
    day=np.arange(1)/4
    day=(day+rng('start').uniform(0,168))/24
    centers=rng('geo').random((6,2))
    x=np.exp(-np.sum((s.aps[:,None]-centers[None])**2,axis=2)/.067)
    x/=np.maximum(1.e-12,np.sqrt((x*x).sum(1,keepdims=True)))
    geo=np.einsum('wcb,ac->wab',rng('area').standard_normal((1,6,B)),x)
    z=.82*geo+.78*rng('trend').standard_normal((1,B))[:,None]
    z+=.40*rng('burst').standard_normal((1,AP,B))
    a,b=rng('periodic').normal(size=(2,2,B))
    def circ(ab,t):
        return ab[0]*np.cos(t)+ab[1]*np.sin(t)
    t=day[:,None]*2*np.pi
    z+=(.60*circ(a,t)+.30*circ(b,t/7))[:,None]
    var=.82**2+.78**2+.4**2+.60**2+.30**2
    p=ndtr(z+np.sqrt(1+var)*ndtri(DUTY))
    active=rng('sessions').binomial(s.sources,p[0])
    return np.stack((s.sources-active,active),-1)


def calibrate(pop,y):
    """Per-business empirical counts per terminal, using past systems only."""
    pop=np.asarray(pop,dtype='d')
    y=np.asarray(y,dtype='d')
    if (pop.shape!=(len(y),B,2) or y.shape!=(len(y),B) or not len(y)
            or np.any(pop<0) or np.any(y<0) or not np.isfinite(pop).all() or not np.isfinite(y).all()):
        raise ValueError('training rows')
    x=pop.sum(-1)
    beta=np.stack([np.linalg.lstsq(pop[:,i],y[:,i],rcond=None)[0] for i in range(B)])
    plain=np.stack([np.linalg.lstsq(x[:,i,None],y[:,i],rcond=None)[0][0] for i in range(B)])
    return np.stack((np.stack([plain,plain],-1),beta))


def ratio_bank(pop,y,w):
    pred=np.maximum(0,(pop*w).sum(-1))
    return np.divide(y,pred,out=np.ones_like(pred),where=pred>0)


def rates(observation,w):
    z=np.maximum(0,(observation*w).sum(-1))
    return z/(900*STEP)


def historical(counts):
    rows=[]
    for j in range(len(counts)):
        ix=key('fit',192941,('estate',1+j//2,j%2))
        rows.append(sensor(provision(draw('fit',ix))).sum(0))
    return np.stack(rows)


@torch.no_grad()
def execute(index,models,coefs,banks,out):
    actor,net,response,counts=models
    s=provision(draw('audit',index))
    sensor_data=sensor(s)
    seed=key('audit',index,('actor',key('audit',index,'eval'),0,0))
    with World(s,STEP,management=config(s,100.)) as w:
        cold=ens.estimate(net,w.history[:0]).double().numpy()
        info={'observation':sensor_data}
        results={}
        for mode in MODES:
            j=int(mode.startswith('login') or mode=='unlocated')
            rate=cold if mode=='base' else rates(sensor_data,coefs[j])
            if mode=='unlocated':
                rate=np.broadcast_to(rate.mean(0),rate.shape).copy()
            bank=banks[j] if mode.endswith('resid') or mode=='unlocated' else counts
            q,ids=ens.integrate('audit',index,bank,rate.sum(0))
            tr,err=ens.policy(w,actor,response,rate,np.random.default_rng(seed),q)
            with w.branch() as c:
                c.advance(tr.x)
                row=c.summary()
                np.testing.assert_array_equal(tr.x,c.previous)
                if 'history' not in info:
                    info['history']=c.history.copy()
                    info['ids']=ids
                np.testing.assert_array_equal(ids,info['ids'])
                np.testing.assert_array_equal(c.history,info['history'])
                gap=c.history.sum(0)-rate*7200
                row.update(copy_count=int(tr.x.sum()),abs_business=np.abs(gap.sum(0)).sum(),
                           abs_local=np.abs(gap).sum(),max_replay=err)
                results[mode]=row
                for label,data in (('x',tr.x),('path',tr.ids),('lp',tr.logp),('frames',c.out),
                       ('usage',c.resources_sum),('market',q),('rate',rate)):
                    info[mode+'_'+label]=data
        if len(set((x['requests'],x['hash']) for x in results.values()))!=1:
            raise ArithmeticError('external tape')
    np.savez_compressed(out/f'{index}.npz',**info)
    write(out/f'{index}.json',results)
    if index%8==7:
        print('finished',index,flush=True)
    return results


def summary(cases):
    names=MODES
    def col(field):
        return np.array([[z[name][field] for name in names] for z in cases])
    n=col('requests')[:,0]
    area=col('total')
    delay=col('delay')
    over=col('backlog')>10000
    long=col('elapsed_physical')>8100
    losses=col('abs_business')
    out={}
    for label,j in [('base',0),('roster_resid',2),('login',3),('unlocated',5)]:
        savings=area[:,j]-area[:,4]
        ix=np.random.default_rng(19288067).integers(0,len(n),(4000,len(n)))
        ci=np.quantile(savings[ix].sum(1)/n[ix].sum(1),[.025,.975])
        part=[]
        for group in np.array_split(np.arange(len(n)),2):
            v=savings[group]
            win=int(np.sum(v>0))
            dm=np.median(delay[group],0)
            o=over[group].sum(0)
            l=long[group].sum(0)
            ok=bool(2*win>len(v) and dm[4]<dm[j] and o[4]<=o[j] and l[4]<=l[j] and v.sum()>0)
            part.append(dict(wins=win,means=area[group].sum(0)/n[group].sum(),medians=dm,
                             over=o,drains=l,passed=ok))
        out[label]=dict(halves=part,ci=ci,wins=int(np.sum(savings>0)),
                        passed=bool(ci[0]>0 and all(z['passed'] for z in part)))
    return dict(requests=n.sum(),modes=MODES,means=area.sum(0)/n.sum(),medians=np.median(delay,0),
        over=over.sum(0),drains=long.sum(0),abs_business=losses.sum(0)/n.sum(),
        abs_local=col('abs_local').sum(0)/n.sum(),max_replay=col('max_replay').max(),comparison=out,
        passed=out['base']['passed'] and out['roster_resid']['passed'])


def main(argv):
    p=argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument('--run',required=True)
    p.add_argument('--workers',type=int,choices=(1,2),default=2)
    args=p.parse_args(argv)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    models,checkpoint=ens.frozen(SOURCE,512)
    out=start(args)
    meta=json.loads((OUT/SOURCE/'run.json').read_bytes())
    info=json.loads((out/'run.json').read_bytes())
    if meta['dll']!=info['dll'] or any(info['hashes'].get(k)!=v for k,v in meta['hashes'].items()):
        raise ValueError('source')
    design=Path('research/REBUILD192/SESSION.md')
    cases=range(19288000,19288096)
    write(out/'design.json',dict(checkpoint=checkpoint,protocol=sha256(design.read_bytes()).hexdigest(),
        samples=list(cases),modes=MODES))
    t=time.perf_counter()
    y=models[-1]
    pop=historical(y)
    coefs=calibrate(pop,y)
    banks=np.stack([ratio_bank(pop,y,w) for w in coefs])
    np.savez_compressed(out/'fit.npz',y=y,pop=pop,coefs=coefs,banks=banks)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        fs=[pool.submit(execute,i,models,coefs,banks,out) for i in cases]
        records=[f.result() for f in fs]
    write(out/'summary.json',dict(seconds=time.perf_counter()-t,**summary(records)))
