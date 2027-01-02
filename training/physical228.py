"""Physical-only run ledger. Each row is one system with paired external randomness."""
from pathlib import Path
import os, json, time, argparse, traceback
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from simulation.world228 import generate
from simulation.env228 import check,simulate
from comparison.placements228 import direct,witness,expand

ROOT=Path('runs/results/REBUILD228')


def save(p,d):
    with p.open('x',encoding='utf8') as f:json.dump(d,f,allow_nan=False)


def describe(w):
    total=np.add.reduceat(w.size,w.off[:-1])
    fits=(total[:,None,:]<=w.capacity).all(2)
    partial=(w.size[:,None,:]<=w.capacity).all(2)
    pairs=total[:,None,:]+total[None,:,:]
    joint=(pairs[:,:,None,:]<=w.capacity).all(3)
    conflict=fits[:,None,:]&fits[None,:,:]&~joint&~np.eye(w.s,dtype=bool)[:,:,None]
    from comparison.placements228 import witness
    mat,flow=witness(w)
    traffic=(w.ap_calls.sum(2)*w.blocks[w.ag]*768*8e-9)@flow
    hops=w.paths[w.n*w.n:]
    work=np.bincount(np.concatenate(hops).astype(int),weights=np.repeat(traffic.ravel(),list(map(len,hops))),
                      minlength=len(w.edges))
    cpu=(flow*w.service_cost).sum(0)/(.90*w.rated)
    edges=work/(w.edges[:,2]*.94*.93)
    if max(cpu.max(),edges.max())>=1:raise ArithmeticError(('local overload',cpu.max(),edges.max()))
    return dict(whole_cpu=cpu.tolist(),whole_link=edges.tolist(),flow=flow.tolist(),
                gb_s=w.gb_s.tolist(),model_gb=w.model_gb.tolist(),n=w.n,s=w.s,k=w.k,m=w.m,rps=float(w.calls.sum()),rho=float(w.demand.sum()/w.rated.sum()),
                fit=float(fits.mean()),no_full=int((~fits.any(0)).sum()),
                partial=float((np.logical_and.reduceat(partial,w.off[:-1])&~fits).mean()),
                conflict=float(conflict.mean()),copies=(w.capacity.sum(0)/w.size.sum(0)).tolist(),
                calls=w.calls.tolist(),work=w.work.tolist(),capacity=w.capacity.tolist(),
                size=total.tolist(),off=w.off.tolist(),rated=w.rated.tolist(),kind=w.kind.tolist(),
                mb=(w.base*.000768).tolist(),out_mb=w.out_mb.tolist())


def run(args):
    a,i=args
    seed=a.seed+i
    p=ROOT/a.tag/str(seed)
    p.mkdir()
    try:
        start=time.perf_counter()
        w=generate(seed,20+i//13,8+i%13,installed=a.installed) if a.grid else generate(seed,installed=a.installed)
        noise=seed*101+71
        d=dict(seed=seed,noise=noise,revision=a.rev,init=time.perf_counter()-start,**describe(w))
        save(p/'system.json',d)
        results={}
        keys=set()
        if a.model:
            from comparison.ranking228 import optimize
            model=json.loads((ROOT/a.model).read_text())
            if a.transfer:
                if not (a.installed=='coverage' and not model['manifest'].get('installed',False)):
                    raise ValueError('unregistered transfer')
            elif model['manifest'].get('installed',False)!=a.installed:
                raise ValueError('distribution mismatch')
        outputs={}
        for method in a.methods:
            before=time.process_time()
            name,_,sched=method.partition('-')
            if name in ('jointsearch','portfolio','summary','entire'):
                arm='joint' if name=='jointsearch' else name
                whole=name=='entire'
                x,sched,log,untried=optimize(w,model,whole,arm,a.budget,a.trials,a.duration,p,a.risk)
                save(p/(method+'-budget.json'),log)
                outputs[name+'zero']=(untried,sched,whole)
                f=None
            elif name in outputs:
                x,sched,whole=outputs[name]
                f=None
            else:
                x,whole,f=direct(w,'fillbalance' if name=='changing' else name)
                if a.model and not sched:sched=model[('single' if whole else 'parts')+'scheduler']
            elapsed=time.process_time()-before
            np.save(p/(method+'.npy'),x)
            if a.separate:
                if f is not None or name=='changing':raise ValueError('nonstatic')
                results[method]=dict(whole=whole,scheduler=int(sched or a.scheduler),cpu=elapsed)
                continue
            actions=[]
            def change(t,step,current,pins,state):
                assert np.allclose(state['content'].sum((0,2)),state['calls'])
                record=dict(step=step,t=t,q=state['calls'].sum(),pins=int(pins.sum()))
                actions.append(record)
                if step%2==0:return None
                # External trigger for the continuity test only. Re-evaluate which
                # additional replicas fit, accounting for every old commitment.
                pressure=(state['calls']+1)/(10800*w.calls+1)
                base=witness(w)[0]
                active=current.astype(np.int8)
                if np.any(base>active):raise AssertionError('continuity control')
                nxt=expand(w,base,False,'joint',pinned=pins,weights=pressure[w.stage])
                check(w,nxt,False,pins)
                record['changed']=int((nxt!=active).sum())
                np.savez(p/(method+str(step)+'.npz'),new=nxt,old=active,pins=pins,
                         calls=state['calls'],counts=state['counts'],content=state['content'])
                return nxt
            z=simulate(w,x,a.seconds,seed=noise,whole=whole,scheduler=int(sched or a.scheduler) if f is None else 0,
                       share=f,control=change if name=='changing' else None,raw=p/(method+'.bin') if a.raw else None)
            z.update(actions=actions,cpu_decision=elapsed,whole=whole,resources=(1-check(w,x).sum(0)/w.capacity.sum(0)).tolist(),
                     copies=x.sum(1).tolist())
            save(p/(method+'.json'),z)
            keys.add(tuple(z[j] for j in ('hash_hi','hash_lo','q')))
            results[method]=round(z['ms'],2)
        if a.separate:
            save(p/'plans.json',results)
            return seed,w.n,w.s,'plans locked'
        if len(keys)!=1:raise ArithmeticError('exogenous mismatch')
        save(p/'complete.json',results)
        return seed,w.n,w.s,results
    except Exception:
        msg=traceback.format_exc()
        (p/'failure.txt').write_text(msg,encoding='utf8')
        return seed,'failure',msg[:400]


def independent(arg):
    a,i,method=arg
    p=ROOT/a.tag/str(a.seed+i)
    m=json.loads((p/'plans.json').read_text())[method]
    w=generate(a.seed+i,installed=a.installed)
    x=np.load(p/(method+'.npy'))
    before=time.process_time()
    z=simulate(w,x,a.seconds,seed=w.seed*101+71,whole=m['whole'],
               scheduler=m['scheduler'],raw=p/(method+'.bin'))
    z.update(cpu_replay=time.process_time()-before,actions=[],cpu_decision=m['cpu'],
             scheduler=m['scheduler'],whole=m['whole'],copies=x.sum(1).tolist(),
             resources=(1-check(w,x).sum(0)/w.capacity.sum(0)).tolist())
    save(p/(method+'.json'),z)
    return i,method,z['ms'],(z['hash_hi'],z['hash_lo'],z['q'])


def replay_batch(a,pool):
    items=[(a,i,m) for m in a.methods for i in range(a.count)]
    groups=[{} for _ in range(a.count)]
    keys=[set() for _ in groups]
    failures=[]
    from concurrent.futures import as_completed
    pending={pool.submit(independent,job):job[1:] for job in items}
    for job in as_completed(pending):
        i,method=pending[job]
        p=ROOT/a.tag/str(a.seed+i)
        try:
            _,_,t,key=job.result()
            keys[i].add(key)
            groups[i][method]=t
            print(a.seed+i,method,round(t,4),flush=True)
            if len(groups[i])==len(a.methods):
                if len(keys[i])!=1:raise ValueError('different exogenous draw')
                save(p/'complete.json',groups[i])
        except Exception:
            failures.append((i,method))
            (p/(method+'-failure.txt')).write_text(traceback.format_exc(),encoding='utf8')
    if failures:raise RuntimeError(failures)


def main(argv):
    parser=argparse.ArgumentParser()
    parser.add_argument('--tag',required=True)
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--count',type=int,default=1)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--seconds',type=float,default=10800)
    parser.add_argument('--scheduler',type=int,default=8)
    parser.add_argument('--grid',action='store_true')
    parser.add_argument('--raw',action='store_true')
    parser.add_argument('--methods',nargs='+',default=['wholebalance','fillbalance','balance','joint'])
    parser.add_argument('--fit',help='fit on prior supervised records only')
    parser.add_argument('--model')
    parser.add_argument('--budget',type=float,default=1.5)
    parser.add_argument('--trials',type=int,default=3)
    parser.add_argument('--duration',type=float,default=180.)
    parser.add_argument('--audit',action='store_true')
    parser.add_argument('--inventory',action='store_true')
    parser.add_argument('--separate',action='store_true')
    parser.add_argument('--installed',action='store_true')
    parser.add_argument('--coverage',action='store_true')
    parser.add_argument('--transfer',action='store_true')
    parser.add_argument('--risk',action='store_true')
    a=parser.parse_args(argv)
    if a.coverage:a.installed='coverage'
    if a.audit or a.inventory:
        from comparison.report228 import report
        report(a.tag,a.audit)
        return
    if not a.tag.isidentifier():parser.error('invalid name')
    a.rev=os.environ.get('EDGE_REV','working tree')
    if a.grid:a.count=403
    if a.separate:
        if a.grid or not a.raw or not a.model:raise ValueError('fixed cohort')
        model=json.loads((ROOT/a.model).read_text())
        a.methods=list(dict.fromkeys([*a.methods,model['best_direct'],model['best_whole']]))
    p=ROOT/a.tag
    p.mkdir(parents=True)
    save(p/'manifest.json',vars(a))
    if a.fit:
        from comparison.ranking228 import fit
        return fit(ROOT/a.fit,p/'model.json',a.workers,a.count)
    errors=[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for row in pool.map(run,((a,i) for i in range(a.count))):
            print(row,flush=True)
            if row[1]=='failure':errors.append(row[0])
        if a.separate and not errors:replay_batch(a,pool)
    if errors:raise RuntimeError(errors)
