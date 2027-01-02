"""REBUILD206 physical-only gate. No learner, parameters, resume or model."""
import argparse,hashlib,json,time,traceback
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from simulation.build206 import ROOT,LIB
from simulation.control206 import ARMS,choose,observe
from simulation.physical205 import Engine,summary
from simulation.world206 import generate
from training.physical203 import revision,save

DEV=list(range(206101,206109))
HOLD=list(range(206201,206205))

def simulate(job):
    dest,s,k,end,sha=job
    name=dest/f'{s}_{k}'
    t0=time.perf_counter()
    try:
        with np.load(dest/f'{s}_world.npz') as raw:w=dict(raw)
        history=[]
        decisions=[]
        prev=counts=None
        e=Engine(w,s+500000,LIB,whole=k=='whole')
        try:
            for t in range(0,end,7200):
                o=observe(w,t//300,prev,counts,e.rec['refs'])
                start=time.perf_counter()
                x,scores=choose(o,k,s*100+t//7200)
                decisions.append(dict(seconds=time.perf_counter()-start,probes=scores,
                        open=int(e.rec['meta'][1]),copies=int(x.sum()),
                        ram=float(w['r']@x.sum(1)/w['ram'].sum()),ssd=float(w['s']@x.sum(1)/w['ssd'].sum())))
                old=e.rec['seen'].copy()
                until=min(t+7200,end)
                for tick in range(t,until,900):
                    finish=min(tick+900,until)
                    a=e.run(x if tick==t else None,finish)
                    history.append({key:v.copy() for key,v in a.items()})
                    if end>=7200:
                        save(name.with_suffix('.progress'),dict(time=finish,open=int(a['meta'][1])))
                counts=(a['seen']-old)/(until-t)
                prev=x
            rec=e.run(None,end,True)
            history.append(rec)
            report=summary(rec,end,w)
            if not report['meta']['numeric_pass']:raise ArithmeticError('numerical gap')
            if k=='whole' and report['ms']['middle']!=0:raise AssertionError('split whole')
            report.update(seed=s,arm=k,sha=sha,decisions=decisions,seconds=time.perf_counter()-t0,
                         horizon=end,work=float(rec['offered'].sum()),supply=float(w['cpu'][:(end+299)//300].sum()*min(300,end)))
            np.savez_compressed(name.with_suffix('.npz'),**{key:np.stack([a[key] for a in history]) for key in rec})
        finally:e.close()
        save(name.with_suffix('.json'),report)
        return report
    except Exception:
        name.with_suffix('.failure').write_text(traceback.format_exc())
        raise

def score(reports):
    q=sum(r['all_requests'] for r in reports)
    def avg(fn):return sum(r['all_requests']*fn(r) for r in reports)/q
    x={k:avg(lambda r:r['ms'][k]) for k in reports[0]['ms']}
    x['J']=avg(lambda r:r['delay_ms'])
    x['wire_frac']=x['wire']/x['J']
    x['q']=q
    x['stable']=sum(int(r['stable']) for r in reports)
    x['util']=sum(r['work'] for r in reports)/sum(r['supply'] for r in reports)
    x['max_gap']=max(r['meta']['max_gap'] for r in reports)
    x['error']=max(max(r['checks'].values()) for r in reports)
    x['peak']=max(r['meta']['peak'] for r in reports)
    x['worst_s']=max(r['longest_s'] for r in reports)
    x['remote_mib']=sum(b['remote_mib'] for r in reports for b in r['businesses'])/q
    x['logical_mib']=sum(b['logical_mib'] for r in reports for b in r['businesses'])/q
    return x

def assess(arms,n):
    j=arms['joint']
    cost=j['J']
    gate=dict(mean=200<=cost<=400,wire=.15<=j['wire_frac']<=.40,stable=j['stable']==n)
    for k,x in arms.items():
        if k=='joint':continue
        x['gain_ms']=x['J']-cost
        x['gain_rel']=1-cost/x['J']
        gate[k]=x['gain_rel']>=.20 if k=='whole' else x['gain_rel']>=.15 and x['gain_ms']>=30
        if k in ('whole','cutbalance','portfolio','rank'):
            gate[k+'_stable']=x['stable']==n
    return gate

def execute(label,kind,jobs):
    path=ROOT/label
    path.mkdir(exist_ok=False)
    sha=revision()
    seeds=HOLD if kind=='hold' else DEV
    horizon=120 if kind=='screen' else 14400
    started=time.perf_counter()
    record=dict(label=label,kind=kind,seeds=seeds,sha=sha,jobs=jobs,arms=list(ARMS),
        horizon=horizon,dll=hashlib.sha256(LIB.read_bytes()).hexdigest(),state='running')
    save(path/'run.json',record)
    for s in seeds:np.savez_compressed(path/f'{s}_world.npz',**generate(s))
    report={}
    seen={}
    with ProcessPoolExecutor(jobs) as pool:
        # Essential comparisons first. No further group after rejection.
        batches=[('joint','portfolio','cutbalance','whole'),('rank','balance'),('alternate','cut')]
        for group in (batches if kind=='screen' else [(k,) for k in ARMS]):
            rows=list(pool.map(simulate,[(path,s,k,horizon,sha) for s in seeds for k in group]))
            for r in rows:
                key=r['seed']
                stamp=[r['all_requests'],r['meta']['hash_hi'],r['meta']['hash_lo'],r['ms']['upload']]
                if seen.setdefault(key,stamp)!=stamp:raise ValueError('external tape mismatch')
            for k in group:
                report[k]=score([r for r in rows if r['arm']==k])
                print(k,*(round(report[k][i],4) for i in ['J','wire_frac','middle','cpu','util','stable']),flush=True)
            gate=assess(report,len(seeds))
            if not all(gate.values()):break
    ok=all(gate.values()) and len(report)==len(ARMS)
    record.update(seconds=time.perf_counter()-started,state='passed' if ok else 'rejected',metrics=report,gate=gate)
    save(path/'run.json',record)
    print(record['state'],gate,flush=True)
    return ok

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('label')
    p.add_argument('--jobs',type=int,default=5)
    a=p.parse_args()
    if not a.label.isidentifier():p.error('new run name required')
    for k in ['screen','development','hold']:
        if not execute(a.label+'_'+k,k,a.jobs):break
