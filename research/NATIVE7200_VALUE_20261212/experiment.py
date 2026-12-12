"""Frozen matched placements on the production Windows DLL, no training."""
import argparse
import ctypes as C
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import time

import numpy as np
import torch
from edge_joint.native7200 import run_formal as sim
from edge_joint.native7200.native_bridge import Arrival,LIB
from edge_joint.native7200.deployment_resources import holding_cost,switch_cost,legal
from edge_joint.native7200.training_records import settled_record
from edge_joint.native7200.preflight_official import windows_memory
from .design import Estimate,dp,ARMS,STATIC

ROOT=sim.RESULTS/Path(__file__).parent.name
FORMAL=sim.RESULTS/'NATIVE7200_FORMAL_20261212'
KEY={13:921,14:922}
H=sim.H
N=168


def digest(buf):
    return hashlib.sha256(buf).hexdigest()


def mask(x):
    return np.packbits(x).tobytes().hex()


def write(path,obj):
    with path.open('x',encoding='utf8') as f:
        json.dump(obj,f,indent=2,allow_nan=False)


def network(seed):
    folder=FORMAL/str(seed)/'formal336_seed13_14'
    cp=folder/f'seed{seed}_checkpoints/gs00336'
    st,engine=sim.load_cp(cp,seed,336,'variable','source-thinning',300)
    engine.close()
    receipt=json.loads((FORMAL/'audit_local.json').read_text())['runs'][f'{seed}_336']
    archive=folder/f'seed{seed}_evaluation.pt'
    assert sim.digest(archive)==receipt['evaluation_sha256']
    payload=torch.load(archive,map_location='cpu',weights_only=False)
    for net,label in [(st['d'].d,'late_D'),(st['s'].online,'late_S')]:
        assert all(torch.equal(v,payload[label][k]) for k,v in net.state_dict().items())
    assert np.array_equal(st['layout'],payload['late_layout'])
    early=sim.StrictP8(seed).d
    early.load_state_dict(payload['early_D'])
    return early.eval(),st['d'].d.eval(),st['d'].t.eval(),st['s'].online.eval(),st['layout'],sim.digest(cp/'manifest.json')


def tape(dem,rng,gs,start):
    end=(gs+1)*H if gs<N else gs*H+1.50001
    incoming=dem.arrivals(gs*H,end,rng)
    entries=(Arrival*len(incoming))()
    for i,a in enumerate(incoming):
        entries[i]=Arrival(a.time,start+i,int(a.user),a.access,a.service)
    # Hash the actual ABI bytes shared read-only by all runners, including UID.
    return entries,digest(entries),start


def inject(r,entries):
    if LIB.fast_add_arrivals(r.handle,entries,len(entries)):
        raise RuntimeError('Native input rejected')
    r.allocated_arrivals+=len(entries)


def frame(r):
    return r.counters().tolist()


def advance(r,p,batch):
    entries,signature,cursor,node=batch
    assert r.time==p*H and r.allocated_arrivals==cursor
    assert digest(entries)==signature
    r.set_stage_work_rates(node.sum(0)[sim.STAGE_SERVICE]*sim.WORK)
    inject(r,entries)
    if p==N:
        r.advance(p*H+1.50001)
    else:
        snapshots=[]
        for i in range(1,25):
            r.advance(p*H+i*300)
            snapshots.append(frame(r))
    v=r.verify()
    assert v['code']==0 and max(v['capacity_error'],v['conservation_error'])<1e-5
    entry=dict(active=r.active(),physics=v,events=r.statistics()['events'],clock=r.time,
               arrivals=len(entries),sha=signature)
    if p<N:
        entry['queues_300s']=snapshots
    return entry


class Trial:
    def __init__(self,name,s,key,folder):
        self.name=name
        self.r=sim.Runner('A')
        self.s=s
        self.key=key
        self.x=None
        self.results=[]
        self.log=(folder/(name+'.jsonl')).open('x',encoding='utf8')

    def close(self):
        self.log.close()
        self.r.close()

    def execute(self,p,data,x,command,info):
        old=x if p==0 else self.x
        assert legal(x)
        if p==0 or not np.array_equal(old,x):
            self.r.set_layout(x)
        if p==0:
            self.r.set_native_s24(self.s,epsilon=0.,seed=self.key+711,resource_q_prior=True)
            self.r.set_stage_collection(False)
        start=self.r.active()
        record=advance(self.r,p,data)
        self.settle(p-1)
        self.pending=(p,old,x,command,dict(record,info=info,active_start=start))
        self.x=x

    def settle(self,p):
        if p<0:
            return
        j,old,x,act,row=self.pending
        assert j==p==len(self.results)
        q=self.r.macro(p)
        arrived,pending,delay=self.r.macro_detail(p)
        assert arrived==row['arrivals']==q['arrived']==q['completed']+q['timed_out']
        assert pending==q['pending']==0
        assert abs((delay+q['timed_out']*11.5)/arrived-q['mean_penalized_s'])<1.e-8
        ledger=settled_record(p,dict(action=act,old=old,layout=x),q)
        add=(x&~old).sum(1)
        drop=(old&~x).sum(1)
        row.update(ledger,layout=mask(x),added=int(add.sum()),removed=int(drop.sum()),
                   moved=int(np.minimum(add,drop).sum()),holding=float(holding_cost(x)),
                   switching=float(switch_cost(old,x)),completed_sum_s=delay)
        self.results.append(row)
        print(json.dumps(row,allow_nan=False),file=self.log,flush=True)

    def finish(self,data):
        tail=advance(self.r,N,data)
        self.settle(N-1)
        return tail


def choose(models,case,p,dem,node,previous,anchor,changed,executed):
    _,d,t,_,_,_=models
    old=case.x
    features=sim.placement_features(np.zeros((28,32),bool) if p==0 else old,dem)
    candidate=sim.decode_scores_original(d(features).numpy())
    if p==0:
        return candidate,'BOOTSTRAP',dict(candidate=mask(candidate))
    obs=sim.timing_observation(case.r,old,candidate,dem,previous,anchor,changed,executed)
    q=t(torch.as_tensor(obs,dtype=torch.float32))
    accept=bool(q.argmax().item())
    return (candidate if accept else old),('REDEPLOY' if accept else 'KEEP'),dict(candidate=mask(candidate),q=q.tolist())


def current(case,node):
    obj=Estimate(node)
    candidate=obj.grow('current')
    if case.x is None:
        return candidate,'BOOTSTRAP',{}
    stay=obj.price(case.x)
    install=obj.price(candidate)+switch_cost(case.x,candidate)
    return (candidate if install<stay else case.x),('REDEPLOY' if install<stay else 'KEEP'),dict(
        candidate=mask(candidate),stay=stay,install=install)


def offline(p,arms,layouts,cache,plans):
    target=arms['offline']
    if p%12==0:
        assert all(len(arms[k].results)>=p+12 for k in STATIC)
        gain=[[arms[k].results[i]['reward_raw'] for k in STATIC] for i in range(p,p+12)]
        prev=None if not plans else plans[-1]['path'][-1]
        path,total=dp(gain,layouts,prev)
        plans.append(dict(start=p,path=path,estimate=total))
    j=plans[-1]['path'][p%12]
    x=layouts[j]
    act='BOOTSTRAP' if p==0 else ('KEEP' if np.array_equal(target.x,x) else 'REDEPLOY')
    target.execute(p,cache.pop(p),x,act,dict(reference=STATIC[j]))


@torch.no_grad()
def run(seed,out):
    start=time.perf_counter()
    out.mkdir(exist_ok=False,parents=True)
    key=KEY[seed]
    torch.set_num_threads(1)
    models=network(seed)
    early,_,_,s,last,receipt=models
    dem=sim.FormalDemand(sim.make_plan(key,'variable',training_steps=N),key)
    forecast=sim.FormalDemand(dem.plan,key)
    nodes=[]
    for p in range(N):
        nodes.append(forecast.node_demand(p*H,(p+1)*H))
        forecast.advance()
    obj=Estimate(np.mean(nodes,axis=0))
    x0=sim.decode_scores_original(early(sim.placement_features(np.zeros((28,32),bool),dem)).numpy())
    static=dict(initial=x0,final=last,cpu12=obj.grow('cpu'),**obj.grow('grid'))
    layouts=[static[k] for k in STATIC]
    assert all(legal(x) for x in layouts)
    write(out/'identity.json',dict(head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        code=sim.code_identity(),model=seed,key=key,arrival_seed=key+9202,scheduler_seed=key+711,
        checkpoint_manifest=receipt,plan=dem.plan.identity,static={k:mask(x) for k,x in static.items()}))
    rng=np.random.default_rng(key+9202)
    cursor=0
    arms={name:Trial(name,s,key,out) for name in ARMS}
    previous=anchor=None
    changed=executed=1
    plans=[]
    cache={}
    try:
        with ThreadPoolExecutor(max_workers=9) as pool,(out/'input.jsonl').open('x') as journal:
            for p in range(N):
                node=dem.node_demand(p*H,(p+1)*H)
                assert np.array_equal(node,nodes[p])
                inputs=(*tape(dem,rng,p,cursor),node)
                cursor+=len(inputs[0])
                cache[p]=inputs
                print(json.dumps(dict(gs=p,sha=inputs[1],arrivals=len(inputs[0]),expected=float(node.sum()*H),
                    users=len(dem.ids),regime=dem.regime_id,region=dem.hot_region,service=dem.hot_service)),file=journal,flush=True)
                futures=[pool.submit(arms[k].execute,p,inputs,x,'KEEP' if p else 'BOOTSTRAP',{}) for k,x in static.items()]
                if p>=13:
                    futures.append(pool.submit(offline,p-13,arms,layouts,cache,plans))
                c=arms['learned']
                x,act,info=choose(models,c,p,dem,node,previous,anchor,changed,executed)
                if p==0 or act=='REDEPLOY':
                    executed=p+1
                    if p==0 or not np.array_equal(x,c.x):
                        anchor=node.copy()
                        changed=p+1
                previous=node.copy()
                futures.append(pool.submit(c.execute,p,inputs,x,act,info))
                futures.append(pool.submit(arms['current'].execute,p,inputs,*current(arms['current'],node)))
                for future in futures:
                    future.result()
                dem.advance()
                print(seed,p+1,cursor,round(time.perf_counter()-start,2),windows_memory()['available'],flush=True)
            tail=(*tape(dem,rng,N,cursor),dem.node_demand(N*H,(N+1)*H))
            final={k:arms[k].finish(tail) for k in ARMS[:-1]}
            for p in range(N-13,N):
                offline(p,arms,layouts,cache,plans)
            final['offline']=arms['offline'].finish(tail)
            assert not cache and all(len(u.results)==N for u in arms.values())
            write(out/'done.json',dict(tail=final,plans=plans,requests=cursor,wall=time.perf_counter()-start))
    finally:
        for runner in arms.values():
            runner.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('seed',type=int,choices=KEY)
    parser.add_argument('--root',type=Path,default=ROOT)
    args=parser.parse_args()
    if not __debug__ or sim.RESULTS.resolve() not in args.root.resolve().parents:
        parser.error('Assertions and experiment output under runs/results required')
    run(args.seed,args.root/str(args.seed))
