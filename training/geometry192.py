"""Paired, fixed-checkpoint physical test of realised path changes. GEOMETRY.md."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import time
import numpy as np
import torch
from training.ensemble192 import frozen
from training.impact192 import worlds
from training.learn192 import vector
from training.run192 import start,write
from training.transfer192 import archive,moved,successor,SOURCE

BLOCKS=(385,769,1025,1281)
OFFSETS=(9,41,73,105)
ARMS=('before','mid','actual')


def split(logp,logq,n):
    """The final singleton is STOP. Rows can have empty support."""
    if logp.shape!=logq.shape or logp.ndim!=2 or (logp.shape[1]-1)%n:
        raise ValueError('action shape')
    ok=torch.isfinite(logp)
    if not torch.equal(ok,torch.isfinite(logq)) or not ok.any(-1).all():
        raise ValueError('support')
    def row(l):
        cell=l[:,:-1].reshape(len(l),-1,n)
        return torch.cat((cell.logsumexp(-1),l[:,-1:]),dim=1)
    def terms(p,q):
        valid=torch.isfinite(p)
        a=torch.where(valid,p,0.)
        b=torch.where(valid,q,0.)
        return torch.stack(((p.exp()*(a-b)).sum(1),-(p.exp()*a).sum(1)),1)
    both=terms(logp,logq)
    marginal=terms(row(logp),row(logq))
    cond=both-marginal
    stats=torch.cat((both,marginal,cond),1)
    if not torch.isfinite(stats).all() or float(stats.min()) < -1e-8:
        raise ArithmeticError('chain rule or support failure')
    return dict(zip(('kl','entropy','row_kl','row_entropy','node_kl','node_entropy'),
                    stats.sum(0).tolist()),free=int((ok.sum(1)>1).sum()),
                dominant=int(((ok.sum(1)>1)&(logp.max(1).values>np.log(.99))).sum()))


@torch.no_grad()
def measure(ep,old,new):
    result=[]
    for t in ep.traces:
        a,p=t.replay(old)
        np.testing.assert_allclose(a.numpy(),t.logp,rtol=0,atol=1.e-7)
        _,q=t.replay(new)
        result.append(split(p,q,t.x.shape[1]))
    return result


def compare(items):
    base=[x for r in items for x in r['data']]
    samples=sum(b['requests'] for b in base)
    nfree=sum(b['free'] for b in base)
    out=dict(updates=len(items),source_requests=samples,
             mean_step=np.mean([r['step'] for r in items]),
             dominant_fraction=sum(b['dominant'] for b in base)/nfree)
    for k in ('kl','entropy','row_kl','row_entropy','node_kl','node_entropy'):
        a=np.array([b[k] for b in base])
        out[k]=dict(mean=a.mean(),median=np.median(a),q95=np.quantile(a,.95),maximum=a.max())
    for name in ARMS:
        diff=np.array([sum(x[name]['total']-x['actual']['total'] for x in r['trials']) for r in items])
        req=np.array([sum(x[name]['requests'] for x in r['trials']) for r in items])
        j=int(np.abs(diff).argmax())
        arms=[x[name] for r in items for x in r['trials']]
        out[name]=dict(requests=req.sum(),delay=sum(x['total'] for x in arms)/req.sum(),
            over=sum(x['backlog']>10000 for x in arms),wins=int((diff<0).sum()),
            ties=int((diff==0).sum()),delta=diff.sum()/req.sum(),
            dropped=items[j]['u'],sensitivity=(diff.sum()-diff[j])/(req.sum()-req[j]),
            altered=sum(np.count_nonzero(x['changed']) for x in arms),trials=len(arms),
            successor_kl=np.mean([x['kl'] for x in arms]))
    return out


def main(argv):
    cli=argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument('--run',required=True)
    cli.add_argument('--workers',type=int,choices=(1,2),default=1)
    args=cli.parse_args(argv)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    from research.REBUILD192.ensemble_audit import training_sources
    meta=training_sources()[0][SOURCE]
    out=start(args)
    current=json.loads((out/'run.json').read_bytes())
    if current['dll']!=meta['dll'] or any(current['hashes'].get(k)!=v for k,v in meta['hashes'].items()):
        raise ArithmeticError('source change')
    start_time=time.perf_counter()
    cases=[]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for group in BLOCKS:
            for offset in OFFSETS:
                u=group+offset
                old,old_id=frozen(SOURCE,u-1)
                new,new_id=frozen(SOURCE,u)
                delta=vector(old[0])-vector(new[0])
                models=dict(actual=new,before=(old[0],*new[1:]),mid=(moved(old[0],.5*delta),*new[1:]))
                def source(case):
                    e=archive(case,old,u)
                    metrics=measure(e,old[0],new[0])
                    for t,item in enumerate(metrics):
                        item.update(i=e.row['index'],arm=e.row['arm'],t=t,
                                    requests=e.tape['history'][t*8:t*8+8].sum())
                    return metrics
                data=[m for rows in pool.map(source,worlds(u)) for m in rows]
                if len(data)!=48:
                    raise ValueError('missing physical source')
                trials=list(pool.map(lambda c:successor(c,models,u,out),worlds(u+1)))
                result=dict(u=u,group=group,step=float(delta.norm()),old=old_id,new=new_id,data=data,trials=trials)
                write(out/f'{u}.json',result)
                cases.append(result)
                print('completed',u,round(time.perf_counter()-start_time,1),flush=True)
            write(out/f'block_{group}.json',compare([r for r in cases if r['group']==group]))
    write(out/'summary.json',dict(seconds=time.perf_counter()-start_time,
          early=compare(cases[:8]),late=compare(cases[8:])))
