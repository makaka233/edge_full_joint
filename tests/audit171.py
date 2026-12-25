"""Offline diagnostics only. No optimizer calls. Windows REBUILD170 inputs."""
import json, sys, math
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from training.command170 import BASE, prepare, config
from training.trainer170 import Trainer
from training.storage170 import read
from training.live168 import digest,convert,Session
from training.credit169 import resources,replay,vector
from training.optimizer170 import flat
from agents.deployment.value169 import features,values

def log(key,**d):
    print(key,json.dumps(d,separators=(",",":"),allow_nan=False),flush=True)

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
dll,lib,identity=prepare()
run=BASE/"pair171"
c=config("short",16601,50)
assert c==read(run/"config.json") and identity==read(run/"identity.json")
tr=Trainer(dll,lib,c,identity)
def rows(k):
    return [json.loads(x) for x in (run/(k+".jsonl")).read_text().splitlines()]
updates=rows("updates")
def load(k):
    s=torch.load(BASE/"pair171-local-only"/f"frozen{k}.pt",map_location="cpu",weights_only=True)
    assert s["m"]["batches"]==k+1 and s["config"]==c
    tr.actor.load_state_dict(s["actor"])
    tr.critic.load_state_dict(s["critic"])
    assert tr.actor.fingerprint()==updates[k]["actor_after"]
def pack(x):
    return np.packbits(x.reshape(-1)).tobytes().hex()

@torch.no_grad()
def pred(s,x):
    h=s.inputs()[0]
    sc=s.policy.encode(h)
    rec=s.policy.score(sc,action=torch.from_numpy(x.copy()))
    f=features(h,sc)
    y=resources(s.policy.actor,rec.y,rec.x)
    return rec.logs.tolist(),values(torch.stack([tr.critic(f),tr.critic(f,y)])).tolist()

def catalog(j):
    return tr.fresh("evaluation",j)

def actual(s,cap):
    trace=[]
    while not s.b.stop and len(trace)<cap:
        item=s.step()
        r=s.b.report
        d=item["decision"]
        trace.append([r.time,r.arrived,r.completed,r.pending,r.delay,r.age,
            s.b.risk["area"],s.b.risk["reason"],int(d["x"].sum()),
            str(d["draw"]),str(item["physical"]["arrivals"])])
    return trace

def physical():
    for k in [52,0,3,6,8,10,21,22,31,43,44]:
        if k>=len(updates):continue
        load(k)
        for stream in (range(5) if k==52 else range(3) if k in (0,3,6,8) else [0]):
            envs=[]
            for j in range(4):
                cfg=tr.scenario("evaluation",j)
                cfg["stream"]+=10000000*stream
                if stream>=3:cfg["scene"]+=1000000
                envs.append(Session(dll,lib,cfg,tr.actor))
            try:
                cap=8 if k==52 or (k in (0,3,6,8) and stream==0) else 1
                with ThreadPoolExecutor(4) as pool:
                    results=list(pool.map(lambda s:actual(s,cap),envs))
                for j,(s,trace) in enumerate(zip(envs,results)):
                    d=s.trace[0]["decision"]
                    h,sc,rec,y=replay(s.policy,d)
                    f=features(h,sc)
                    v=values(torch.stack([tr.critic(f),tr.critic(f,y)])).detach().tolist()
                    log("PROBE",k=k,j=j,stream=stream,rows=trace,baseline=v,logs=rec.logs.detach().tolist(),
                        x=pack(d["x"]),scene=s.config["scene"],frame=digest(s.initial))
            finally:
                for s in envs:s.close()

def credit():
    acts=rows("actions")
    settle=rows("settlements")
    ends={e["task"]:e for e in rows("episodes")}
    groups={}
    first=0
    for k,u in enumerate(updates):
        for d in u["details"]:
            a,r=acts[first],settle[first]
            first+=1
            assert a["action"]==d["action"]==r["action"]
            end=ends.get(a["task"])
            boot=u["bootstrap"][a["slot"]] is not None
            period="early" if k<=10 else "late"
            key=(period if u["kind"]=="online" else u["kind"],boot,end is not None)
            lam=a["lam"]
            b,q=d["baseline"]
            v,w=d["adv"]
            y,z=d["target"]
            row=[b[0],b[1],q[0],q[1],y,z,v,w,abs(w-v),v<0,w<0,v*w<0,a["failure"],a["cost"]]
            if end:
                t=end["cost"]-r["area0"]/147873600
                ref=b[0]-t+lam*(b[1]-end["f"])
                row.extend([t,end["f"],abs(t-y),abs(t-b[0]),abs(t-q[0]),(b[1]-end["f"])**2,
                        (q[1]-end["f"])**2,ref,ref*v<0,len(end["versions"])>1])
            groups.setdefault(key,[]).append(row)
        log("UPDATE",k=k,slopes=(u["proposal"] or {}).get("slopes"),adv=u["adv_mean"],var=u["adv_var"],boot=u["bootstrap"],err=u["reconstruction"])
    assert first==len(acts)==len(settle)
    for key,group in groups.items():
        log("CREDIT",group=key,n=len(group),mean=np.mean(group,axis=0).tolist())

def sample(k):
    load(k)
    result=[]
    for j in range(4):
        s=catalog(j)
        try:
            x=s.policy.decide(s.inputs()[0],s.stream.getrandbits(64))[0].x
            result.append(x.detach().clone())
        finally:s.close()
    return result

def cosine(a,b):
    return float(a@b/(a.norm()*b.norm()).clamp_min(1e-24))

def gradient():
    acts=rows("actions")
    for k in [3,4,6,7,8,9,52]:
        if k>=len(updates):continue
        u=updates[k]
        after=sample(k)
        delta=flat(tr.actor)
        before=sample(k-1)
        delta-=flat(tr.actor)
        pars=tuple(tr.actor.parameters())
        path=run/"records"/f"batch-{k+1:06d}"/"trajectory.pt"
        raw=convert(torch.load(path,weights_only=True,map_location="cpu"),False)
        offset=sum(len(t["details"]) for t in updates[:k])
        n=0
        gy,gb,one,score,boot=[torch.zeros_like(delta) for _ in range(5)]
        for j,trace in enumerate(raw):
            cfg=tr.scenario("evaluation",j)
            cfg["scene"]=acts[offset+n]["scene"]
            s=Session(dll,lib,cfg,tr.actor)
            try:
                for it in trace:
                    if it["decision"] is None:continue
                    d=u["details"][n]
                    assert it["action"]==d["action"]
                    n+=1
                    h,sc,rec,y=replay(s.policy,it["decision"])
                    a,b=d["adv"]
                    p=vector(rec.logs[1],pars,True)/u["budget"]
                    q=vector(rec.logs[2],pars)/u["budget"]
                    gy+=p*a
                    gb+=q*b
                    one+=(p+q)*a
                    score+=p+q
                    if u["bootstrap"][j] is not None:boot+=p*a+q*b
            finally:s.close()
        main=gy+gb
        assert n==len(u["details"])
        den=max(float(main.norm()),1e-20)
        err=abs(den-u["physical"]["main"])
        assert err < 1e-8*max(1,den)
        common=score*u["adv_mean"][0]
        log("GRAD",k=k,err=err,cosYB=cosine(gy,gb),second=float((main-one).norm())/den,
            common=float(common.norm())/den,cosCommon=cosine(main,common),boot=float(boot.norm())/den,
            dY=float(delta@gy),dB=float(delta@gb),align=cosine(delta,main))
        for j,(a,b) in enumerate(zip(before,after)):
            s=catalog(j)
            try:
                h=s.inputs()[0]
                dif=s.policy(h,action=b).logs-s.policy(h,action=a).logs
                slope=vector(dif[0],pars)
                with torch.no_grad():
                    load(k)
                    now=s.policy(h,action=b).logs-s.policy(h,action=a).logs
                    load(k-1)
                log("ODDS",k=k,j=j,shift=(now-dif.detach()).tolist(),lin=float(delta@slope),
                    main=cosine(slope,main),Y=cosine(slope,gy),B=cosine(slope,gb),
                    change=int((a!=b).sum()))
            finally:s.close()

