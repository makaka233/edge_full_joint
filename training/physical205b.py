"""Standalone physical mode following the training.physical203 CLI. No learner."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import argparse,json,subprocess,hashlib,time,traceback
import numpy as np
from simulation.build205 import ROOT, LIB
from simulation.world205b import generate
from simulation.physical205 import Engine,summary
from simulation.compare205 import observe,plan
from simulation.replay205b import proposals

ARMS=('protect','balance','alternate','cut','cutbalance','portfolio','joint','guided')
from training.physical203 import save,revision

def run(args):
    seed,arm,dest,sha,hours=args
    name=dest/f'{seed}_{arm}'
    started=time.perf_counter()
    try:
        w=generate(seed,(hours+23)//24)
        e=Engine(w,seed+500000,whole=(arm in ('whole','protect')))
        prev=counts=None
        hist=[]
        plans=[]
        clock=0
        try:
            for t in range(0,hours*3600,7200):
                obs=observe(w,t//300,prev,counts,e.rec['refs'])
                p=time.perf_counter()
                if arm=='guided':
                    bank=proposals(obs,seed*100+t//7200,'move')
                    x=min(bank,key=lambda item:item[2])[1]
                    log=[[tag,v] for tag,_,v,_ in bank]
                elif arm=='protect':
                    from simulation.compare205 import layout
                    x=layout(obs,'whole',seed*100+t//7200,protect=True)
                    log=[]
                    if x is None:
                        if prev is None:raise ValueError('no opening cover')
                        x=prev
                        log=['hold']
                else:
                    x,log=plan(obs,arm,seed*100+t//7200)
                elapsed=time.perf_counter()-p
                plans.append(dict(seconds=elapsed,probes=log,flip=int(x.sum() if prev is None else (x!=prev).sum()),
                               pinned=int(obs['pinned'].sum())))
                begin=e.rec['seen'].copy()
                prev=x.copy()
                for end in range(t+900,t+7201,900):
                    p=time.perf_counter()
                    rec=e.run(x if end==t+900 else None,end,False)
                    clock+=time.perf_counter()-p
                    hist.append({k:a.copy() for k,a in rec.items()})
                    save(name.with_suffix('.progress'),dict(end=end,open=int(rec['meta'][1]),
                         seconds=clock,requests=int(rec['seen'].sum())))
                counts=(e.rec['seen']-begin)/7200.
            p=time.perf_counter()
            final=e.run(None,hours*3600,True)
            clock+=time.perf_counter()-p
            info=summary(final,hours*3600,w)
            hist.append({k:a.copy() for k,a in final.items()})
        finally:e.close()
        info.update(seed=seed,arm=arm,sha=sha,hours=hours,plans=plans,sim_s=clock,elapsed_s=time.perf_counter()-started)
        np.savez_compressed(name.with_suffix('.npz'),**{k:np.stack([z[k] for z in hist]) for k in final})
        save(name.with_suffix('.json'),info)
        print(seed,arm,round(info['delay_ms'],2),round(info['ms']['middle'],2),
              info['stable'],round(clock,2),flush=True)
    except Exception:
        name.with_suffix('.failure').write_text(traceback.format_exc())
        raise

def main(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument('--label',required=True)
    p.add_argument('--jobs',type=int,default=5)
    p.add_argument('--hours',type=int,default=4)
    p.add_argument('--seeds',nargs='+',type=int,default=[*range(205101,205109),*range(205201,205205)])
    p.add_argument('--arms',nargs='+',choices=ARMS,default=list(ARMS))
    a=p.parse_args(argv)
    if not a.label.isidentifier() or a.hours<2 or a.hours%2 or len(set(a.arms))!=len(a.arms) or len(set(a.seeds))!=len(a.seeds):
        p.error('unique labels/arms/seeds and complete 2h intervals required')
    dest=ROOT/a.label
    dest.mkdir(exist_ok=False)
    start=time.time()
    sha=revision()
    meta=dict(config=vars(a),sha=sha,start=start,dll=hashlib.sha256(LIB.read_bytes()).hexdigest())
    save(dest/'run.json',meta)
    for seed in a.seeds:
        np.savez_compressed(dest/f'{seed}_world.npz',**generate(seed,(a.hours+23)//24))
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        futures=[pool.submit(run,(s,k,dest,sha,a.hours)) for s in a.seeds for k in a.arms]
        failures=[str(f.exception()) for f in as_completed(futures) if f.exception()]
    meta.update(seconds=time.time()-start,failures=failures)
    save(dest/'run.json',meta)
    if failures:raise RuntimeError(failures)

if __name__=='__main__':main()
