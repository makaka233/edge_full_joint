"""Frozen update-direction assay. See TRANSFER.md. No learned state is saved."""
import argparse
import copy
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn.utils import vector_to_parameters

from research.REBUILD192 import cost_direction as costs
from training.ensemble192 import frozen, run
from training.impact192 import ARGS, worlds
from training.learn192 import vector, unit
from training.run192 import start, write
from simulation.catalog192 import key
from simulation.world192 import OUT

SOURCE='h6_joint'
NAMES=('actual','before','other','joint')
FIRST,LAST=385,511


def plan(lines):
    if len(lines)!=LAST+1 or any(json.loads(x)['update']!=k or not x.endswith(b'\n')
                              for k,x in enumerate(lines,1)):
        raise ValueError('expected committed successor')
    ids=range(FIRST,LAST+1)
    severe=[i for i in ids if any(any(p['severe']) for p in json.loads(lines[i-1])['pair'])]
    ctl=sorted((i for i in ids if i not in severe),key=lambda i:key('audit',i,'transfer_0512'))[:12]
    return severe,sorted(ctl)


def archive(case,model,u):
    s,stream,arm=case
    e=run(s,stream,*model,u,arm,ARGS)
    path=OUT/SOURCE/f'e{u:05d}_{s.index}_{arm}.npz'
    with np.load(path,allow_pickle=False) as data:
        if set(data.files)!=set(e.tape):
            raise ArithmeticError('incomplete archive')
        for k,v in e.tape.items():
            np.testing.assert_array_equal(v,data[k],err_msg=str(path)+'/'+k)
    return e


class PrefixKL:
    """Full categorical prefix KL, averaged over deployments (not choices)."""
    @torch.no_grad()
    def __init__(self,traces,net):
        self.data=[]
        for tr in traces:
            lp,log=tr.replay(net)
            np.testing.assert_allclose(lp.numpy(),tr.logp,rtol=0,atol=1.e-7)
            # Center over allowed cells for numerical accuracy. Store only
            # the changing conditional distribution and the fixed features.
            mask=torch.from_numpy(tr.mask)
            self.data.append((tr,mask,log[mask],log[mask].exp()))

    @torch.no_grad()
    def terms(self,net):
        out=[]
        for trace,mask,log,prob in self.data:
            _,other=trace.replay(net)
            k=(prob*(log-other[mask])).sum().item()
            if not np.isfinite(k) or k < -1.e-8:
                raise ArithmeticError('negative or invalid divergence')
            out.append(k)
        return np.array(out)

    def mean(self,net):
        return self.terms(net).mean()


def moved(net,change):
    alternate=copy.deepcopy(net)
    vector_to_parameters(vector(net)-change,alternate.parameters())
    return alternate


def match(old,new,raw,measure):
    target=measure.mean(new)
    if not 0<target<np.inf or not 0<float(raw.norm())<np.inf:
        raise ArithmeticError('degenerate source direction')
    length=(vector(old)-vector(new)).norm().item()
    def seek(s):
        model=moved(old,unit(raw)*s)
        return model,measure.mean(model)
    lo,hi=0.,length
    for _ in range(24):
        if seek(hi)[1]>=target:
            break
        lo,hi=hi,2*hi
    else:
        raise ArithmeticError('unbracketed divergence')
    for _ in range(55):
        step=(lo+hi)/2
        net,kl=seek(step)
        if abs(kl-target)<=max(1.e-11,1.e-5*target):
            return net,dict(norm=step,old_norm=length,achieved=kl,target=target)
        if kl<target:lo=step
        else:hi=step
    raise ArithmeticError('unmatched divergence')


def directions(u,pool,out,flagged):
    old,prev_sha=frozen(SOURCE,u-1)
    new,next_sha=frozen(SOURCE,u)
    a=old[0]
    samples=list(pool.map(lambda c:archive(c,old,u),worlds(u)))
    results=[costs._pair(a,e,f) for e,f in zip(samples[::2],samples[1::2])]
    raw=sum(v['actual'] for v,r in results)
    actual=sum(unit(v['actual']) for v,r in results)/2
    other=sum(unit(v['other']) for v,r in results)/2
    if bool(any(any(r['severe']) for _,r in results))!=flagged:
        raise ArithmeticError('stratum mismatch')
    torch.testing.assert_close(vector(a)-vector(new[0]),actual*.04,atol=1.e-13,rtol=1.e-9)
    np.testing.assert_array_equal(new[3][:-2],old[3])
    np.testing.assert_array_equal(new[3][-2:],np.stack([e.tape['history'][:8].sum((0,1)) for e in samples[::2]]))
    ref=PrefixKL([t for e in samples for t in e.traces],a)
    joint,scale=match(a,new[0],raw,ref)
    arm=dict(actual=new[0],before=a,other=moved(a,.04*other) if flagged else new[0],joint=joint)
    np.savez_compressed(out/f'directions_{u}.npz',raw=raw.numpy(),actual=actual.numpy(),
            other=other.numpy(),joint=(vector(a)-vector(joint)).numpy(),pair0=results[0][0]['actual'].numpy(),
            pair1=results[1][0]['actual'].numpy())
    doc=dict(update=u,severe=flagged,old=prev_sha,new=next_sha,match=scale,
        raw_unit_cos=float(unit(raw)@unit(actual)),reports=[r for v,r in results],
        kl={k:ref.terms(net) for k,net in arm.items()})
    return doc,{k:(net,*new[1:]) for k,net in arm.items()}


@torch.no_grad()
def successor(case,models,u,out):
    s,stream,arm=case
    e=archive(case,models['actual'],u+1)
    measure=PrefixKL(e.traces,models['actual'][0])
    result,arrays={},{}
    for name,m in models.items():
        r=e if m[0] is models['actual'][0] else run(s,stream,*m,None,arm,ARGS)
        if (r.row['requests'],r.row['hash'])!=(e.row['requests'],e.row['hash']):
            raise ArithmeticError('request drift')
        np.testing.assert_array_equal(r.tape['history'],e.tape['history'])
        np.testing.assert_array_equal(r.tape['rates'],e.tape['rates'])
        diff=(r.tape['x']!=e.tape['x']).sum((1,2))
        result[name]=dict(**r.row,kl=measure.terms(m[0]),changed=diff)
        for k,v in r.tape.items():
            arrays[name+'_'+k]=v
    np.savez_compressed(out/f'{u}_{s.index}_{arm}.npz',**arrays)
    return result

def compare(rows):
    stats={}
    if not rows:return {}
    pairs=[r for d in rows for r in d['trials']]
    n=sum(x['actual']['requests'] for x in pairs)
    for k in NAMES:
        gaps=np.array([sum(x['actual']['total']-x[k]['total'] for x in d['trials']) for d in rows])
        z=[x[k] for x in pairs]
        worst=int(np.abs(gaps).argmax())
        left=n-sum(x[k]['requests'] for x in rows[worst]['trials'])
        stats[k]=dict(delay=sum(x['total'] for x in z)/n,over=sum(x['backlog']>10000 for x in z),
            signed_gap_for_actual=gaps.sum()/n,actual_wins=int((gaps<0).sum()),ties=int((gaps==0).sum()),
            source_kl=np.mean([d['kl'][k] for d in rows]),successor_kl=np.mean([x['kl'] for x in z]),
            first_changed=sum(int(x['changed'][0]>0) for x in z),
            later_changed=sum(int(np.count_nonzero(x['changed'][1:])) for x in z),
            largest_update=rows[worst]['update'],omitting_largest_s=np.delete(gaps,worst).sum()/left if left else None)
    return dict(updates=len(rows),requests=n,arms=stats)


def all_other(rows):
    # The two directions coincide whenever there is no severe period in the source.
    with (OUT/SOURCE/'episodes.jsonl').open('rb') as f:
        external=[json.loads(f.readline()) for _ in range(4*(LAST+1))]
    affected={r['update']:r['trials'] for r in rows if r['severe']}
    n=over=alt_over=0
    actual=alternative=0.
    for u in range(FIRST,LAST+1):
        for i in range(4):
            ref=external[u*4+i]
            if ref['update']!=u+1:
                raise ArithmeticError('row index')
            alt=ref
            if u in affected:
                record=affected[u][i]
                if any(ref[k]!=record['actual'][k] for k in ('total','requests','arm','index','hash','backlog')):
                    raise ArithmeticError('source mismatch')
                alt=record['other']
            actual+=ref['total']
            alternative+=alt['total']
            n+=ref['requests']
            over+=int(ref['backlog']>10000)
            alt_over+=int(alt['backlog']>10000)
    return dict(updates=LAST-FIRST+1,requests=n,affected=len(affected),
             actual=actual/n,other=alternative/n,over=over,other_over=alt_over)


def main(argv):
    cli=argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument('--run',required=True)
    cli.add_argument('--workers',type=int,choices=(1,2),default=2)
    args=cli.parse_args(argv)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    from research.REBUILD192.ensemble_audit import training_sources
    meta=training_sources()[0][SOURCE]
    with (OUT/SOURCE/'updates.jsonl').open('rb') as f:
        lines=[f.readline() for _ in range(LAST+1)]
    flagged,controls=plan(lines)
    out=start(args)
    cfg=json.loads((out/'run.json').read_bytes())
    if meta['dll']!=cfg['dll'] or any(cfg['hashes'].get(k)!=v for k,v in meta['hashes'].items()):
        raise ArithmeticError('source change')
    write(out/'inputs.json',dict(sha=sha256(b''.join(lines)).hexdigest(),severe=flagged,
        controls=controls,cost_sha=sha256(Path(costs.__file__).read_bytes()).hexdigest()))
    before=time.perf_counter()
    rows=[]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for u in sorted(flagged+controls):
            doc,models=directions(u,pool,out,u in flagged)
            doc['trials']=list(pool.map(lambda c:successor(c,models,u,out),worlds(u+1)))
            write(out/f'{u}.json',doc)
            rows.append(doc)
            print('successor',u+1,'completed',len(rows),'elapsed',round(time.perf_counter()-before,1),flush=True)
    write(out/'summary.json',dict(seconds=time.perf_counter()-before,
        affected=compare([r for r in rows if r['severe']]),
        controls=compare([r for r in rows if not r['severe']]),full_other=all_other(rows)))
