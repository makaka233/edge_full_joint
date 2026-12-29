"""S-clock, independent engineering check. No model training or checkpoint input.

python -B -m research.REBUILD192.s_clock --run s_clock_a
python -B -m pytest -q -p no:cacheprovider tests/test_s_clock192.py

Eight physical 2h opportunities per small world. At t=0 draw D. Later T
chooses hold or invoke. D draws an ordered legal prefix including STOP. S
dispatches at actual native events, also during final natural settlement.
Small untrained random policies are for exact instrumentation tests only.
"""
import argparse
import ctypes as C
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time

for variable in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[variable]="1"

import numpy as np

from research.REBUILD192 import s_proof as proof
from research.REBUILD192.s_entropy import single_core
from simulation.catalog192 import M, BUS, key, provision, draw
from simulation.world192 import OUT, STEP, SRC
from training.management192 import config
from training.noise192 import race
from training.run192 import write
from training.speed192 import equal, sha

ROOT = SRC.parents[1]
PROBE = SRC/"experimental/s_clock.hpp"
AUDIT, STRESS, PERIODS = 19298061, 19298062, 8
SECONDS = 900*STEP
DOMAIN = "clock-probe-v1"
WIDTH = {"T":3,"D":5,"S":64}
SLICES = {"T":slice(0,3),"D":slice(3,8),"S":slice(8,72)}
require = proof.require


def independent(folder):
    # The builder and native bindings belong to a private module instance.
    spec = importlib.util.spec_from_file_location("_s_clock_builder",proof.__file__)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    base = mod.generate

    def generate():
        src = base().decode()
        for pos, suffix in (
            ("    SProof probe;","\n    std::vector<double> clock_done,clock_live;"),
            ("    void occupancy(double t){","\n        clock_live.insert(clock_live.end(),{t,double(active)});"),
            ("            --refs[h];","\n            clock_done.insert(clock_done.end(),{double(j.key),double(j.i),double(z),now});"),
        ):
            require(src.count(pos)==1, "unreviewed instrumentation point")
            src = src.replace(pos,pos+suffix)
        return src.encode()+b"\n"+PROBE.read_bytes()

    mod.generate = generate
    engine = mod.independent(folder)
    lib = engine.load()
    p = C.c_void_p
    lib.e192_clock.argtypes = [p,C.c_int,p,p,p,p]
    lib.e192_clock.restype = C.c_int
    lib.e192_clock_tape.argtypes = [p,p,C.c_uint64,p,C.c_uint64]
    lib.e192_clock_tape.restype = C.c_int
    return engine


def native_state(w):
    installed = np.empty_like(w.previous)
    refs = np.empty(installed.shape,np.int32)
    state,counts = np.empty(132),np.empty(8,np.uint64)
    ptr = proof.ref.baseline.ptr
    require(w.lib.e192_clock(w.h,installed.size,*map(ptr,(installed,refs,state,counts)))==0,"boundary state")
    require(np.isfinite(state).all() and (refs>=0).all() and counts[0]==w.t
            and counts[1]==counts[2]+counts[3], "native accounting")
    np.testing.assert_array_equal(w.previous, installed)
    np.testing.assert_array_equal(w.pins, refs>0)
    np.testing.assert_array_equal(state[:3],w.out[w.t-1,[19,21,20]])
    return installed,refs,state,counts


def native_events(w, counts):
    require(max(counts[6:])<1_000_000, "unexpected numerical fixture size")
    done = np.empty((int(counts[6])//4,4))
    live = np.empty((int(counts[7])//2,2))
    ptr = proof.ref.baseline.ptr
    require(w.lib.e192_clock_tape(w.h,ptr(done),done.size,ptr(live),live.size)==0,"native event read")
    return done,live

def case(index):
    # The low arrival count permits full per-event finite differences. The
    # second system changes only CPU service intensity, not the time axis,
    # the contention model, the action mask or any terminal condition.
    require(index in (AUDIT,STRESS),"numerical probe only")
    s=provision(draw("audit",index))
    cdf,caps=s.exogenous(PERIODS*STEP,density=.001)
    if index==STRESS:
        caps[:,:s.n]*=.00004
    theta={k:np.random.default_rng(key("audit",index,(DOMAIN,"weight",k))).normal(0.,.2,n)
           for k,n in WIDTH.items()}
    return s,(cdf,caps),theta


def seed(s, kind, arm, step):
    return key(s.split,s.index,(DOMAIN,kind,arm,step))


def policy_features(kind, z):
    # Each row is one action. No preferred direction. For T the features
    # are known before the decision; for D the partial deployment legality
    # is entirely supplied by Prefix.
    if kind=="T":
        active,age=z
        return np.array([[0.,0.,0.],[1.,np.tanh(active/100.),age/PERIODS]])
    prior,pins=z
    n=prior.shape[1]
    x=np.zeros((M*n+1,WIDTH["D"]))
    x[:-1,0]=np.repeat(np.arange(M)/M,n)
    x[:-1,1]=np.tile(np.arange(n)/n,M)
    x[:-1,2]=prior.ravel()
    x[:-1,3]=pins.ravel()
    x[-1,4]=1.
    return x


def categorical(x,weights,rng,mask):
    choices=np.flatnonzero(mask)
    require(len(choices)>0,"empty prefix")
    scores=x[choices]@weights
    centered=scores-scores.max()
    a=int(np.argmax(centered+race(rng,len(choices))))
    p=np.exp(centered)
    p/=p.sum()
    return int(choices[a]), float(np.log(p[a])), x[choices[a]]-p@x[choices]


def decision(engine,w,theta,side,k,kind,age):
    active=0 if not k else int(w.out[w.t-1,4])
    features=policy_features(kind,(active,age) if kind=="T" else (w.previous,w.pins))
    source=seed(w.s,kind,side,k)
    rng=np.random.default_rng(source)
    values=[]
    def sample(mask):
        choice,lp,score=categorical(features,theta[kind],rng,mask)
        values.append((choice,lp,score,np.packbits(mask)))
        return choice
    if kind=="T":
        result=sample(np.ones(2,np.uint8))
    else:
        result=np.zeros_like(w.previous)
        with engine.Prefix(w.s,w.pins) as prefix:
            previous=-1
            for _ in range(result.size+1):
                j=sample(prefix.choices(previous))
                if j==result.size:
                    break
                result.flat[j]=1
                previous=j
            else:
                raise ArithmeticError("missing STOP")
        w.check(result)
    ids,lp,scores,masks=map(np.asarray,zip(*values))
    return result, dict(kind=kind,step=k,seed=source,ids=ids,lp=lp,scores=scores,masks=masks)


def execute(engine,data,side,playback=None):
    s,tape,theta=data
    mode="scored" if playback is None else "playback"
    logs={name:[] for name in ("x","after","holders","residual","cached","pairs","resources","pins","state","counts")}
    visits=[]
    trigger=np.full(PERIODS,-1,np.int32)
    last=0
    with engine.World(s,len(tape[0]),dispatch=DOMAIN,neural=theta["S"],tape=tape,
                      management=config(s,100.)) as w:
        proof.setup(engine,w,mode,side,playback is None,playback)
        for k in range(PERIODS):
            require(w.t==k*STEP,"time alignment")
            logs["pins"].append(w.pins.copy())
            if k:
                trigger[k],mark=decision(engine,w,theta,side,k,"T",k-last)
                visits.append(mark)
            if not k or trigger[k]:
                x,mark=decision(engine,w,theta,side,k,"D",0)
                visits.append(mark)
                last=k
            else:
                x=w.previous.copy()
            logs["x"].append(x)
            w.advance(x,STEP)
            np.testing.assert_array_equal(x,w.previous)
            for src,field in (("pins","after"),("residual","residual"),("cached","cached")):
                logs[field].append(getattr(w,src).copy())
            logs["pairs"].append(w.last[1])
            logs["resources"].append(w.last[0])
            if playback is None:
                actual,holders,state,counts=native_state(w)
                np.testing.assert_array_equal(x,actual)
                logs["holders"].append(holders)
                logs["state"].append(state)
                logs["counts"].append(counts)
        row,score,trace,ties=proof.end(engine,w,mode,playback is None)
        arrays={k:np.stack(v) for k,v in logs.items() if v}
        arrays.update(frame=w.out,history=w.history,hist=w.hist,exposure=np.stack(w.exposure),
                      pulls=np.stack(w.pulls),trigger=trigger)
        if playback is None:
            done,live=native_events(w,arrays["counts"][-1])
            arrays.update(done=done,live=live,trace=trace)
    return arrays,row,visits,score,ties


def area_at(live,t):
    # Occupancy samples are taken just before each change in active count
    # and at each frame end, including actual completion times in the drain.
    times,active=live.T
    lengths=np.diff(np.r_[0.,times])
    require((lengths>=0).all() and (active>=0).all() and active[0]==0
            and (np.abs(np.diff(active))<=1).all(),"occupancy")
    end=np.cumsum(lengths.astype(np.longdouble)*active)
    i=np.searchsorted(times,t,side="left")
    require((i<len(times)).all(),"after settlement")
    return np.asarray(end[i]-(times[i]-t).astype(np.longdouble)*active[i],float)


def physical(data,a,row):
    s,(_,caps),_=data
    frame=a["frame"]
    end=frame[STEP-1::STEP]
    total=row["total"]
    n=row["requests"]
    require(frame[:,0].sum()==frame[:,1].sum()==a["hist"].sum()==a["history"].sum()==n
            and frame[-1,23]==0 and not a["after"][-1].any() and not a["residual"][-1].any(),"settlement")
    np.testing.assert_array_equal(frame[:,23],np.cumsum(frame[:,0]-frame[:,1]))
    np.testing.assert_array_equal(frame[:-1,4],frame[:-1,23])
    np.testing.assert_array_equal(a["pins"][1:],a["after"][:-1])
    np.testing.assert_array_equal(a["counts"][:,3],end[:,23])
    np.testing.assert_array_equal(a["counts"][:,4:6],frame[:,6:8].cumsum(0)[STEP-1::STEP])
    np.testing.assert_array_equal(a["counts"][:,1:3],frame[:,:2].cumsum(0)[STEP-1::STEP])
    np.testing.assert_array_equal(a["pairs"][:,:,:,0].sum((0,2)),a["history"].sum((0,1))[BUS])
    each=a["exposure"].sum(1)
    np.testing.assert_allclose(each,frame[:,3].reshape(PERIODS,STEP).sum(1),rtol=2e-8,atol=1e-7)
    np.testing.assert_allclose(each.cumsum(),end[:,21],rtol=2e-8,atol=1e-7)
    np.testing.assert_allclose(area_at(a["live"],end[:,19]),end[:,21],rtol=2e-10,atol=2e-8)
    wait=a["exposure"][:,-1].sum()
    np.testing.assert_allclose([frame[:,2].sum(),frame[:,3].sum(),frame[:,8:11].sum()+wait,
                                a["resources"][:,:,2].sum()+wait,each.sum(),*frame[-1,20:23]],
                               total,rtol=1e-8,atol=1e-7)
    remaining=a["residual"][:,:,1]
    delivered=a["resources"][:,:,1]-np.diff(remaining,axis=0,prepend=np.zeros_like(remaining[:1]))
    available=caps.reshape(PERIODS,STEP,-1).sum(1)*900.
    available[-1]+=caps[-1]*(row["elapsed_physical"]-PERIODS*SECONDS)
    require(delivered.min()>=-1e-6 and (delivered<=available*(1+1e-8)).all(),"supply")
    require(not a["pins"][0].any(),"foreign pins")
    for resource in (s.ram,s.disk):
        usage=np.einsum("tij,i->tj",np.maximum(a["pins"],a["x"]),resource[:M].astype(np.int64))
        require((usage<=resource[M:]).all(),"capacity")
    keep=np.flatnonzero(a["trigger"]==0)
    np.testing.assert_array_equal(a["x"][keep],a["x"][keep-1])
    require(not a["pulls"][keep].any(),"unnecessary image pull")
    return dict(area=each.sum(),completion_cost=frame[:,2].sum(),startup_wait=wait,
                active_at_cutoff=int(frame[-1,4]),active_after=int(frame[-1,23]),
                drain_seconds=row["elapsed_physical"]-PERIODS*SECONDS,
                max_supply_ratio=(delivered/available).max())

def relative(x,y):
    return float(np.linalg.norm(x-y)/max(1.,np.linalg.norm(y)))


def finite_lp(x,w,j):
    # Independent log-sum-exp arithmetic and central derivative of every
    # action in the observed conditional path.
    eps=2.e-6
    logits=x@w
    lp=logits-np.logaddexp.reduce(logits)
    score=x[j]-np.exp(lp)@x
    def shift(sign):
        values=logits[:,None]+sign*eps*x
        return values[j]-np.logaddexp.reduce(values,axis=0)
    return lp[j],score,(shift(1)-shift(-1))/(2*eps)


def replay_td(engine,data,side,a,visits):
    s,tape,theta=data
    sequence=[]
    last=0
    for k,t in enumerate(a["trigger"]):
        require(t==-1 if k==0 else t in (0,1),"trigger")
        if k:
            sequence.append(("T",k,k-last))
        if t!=0:
            sequence.append(("D",k,0))
            last=k
    rows=[]
    derivatives=[]
    numerical=[]
    errors=[]
    packed={}
    for idx,((kind,k,age),mark) in enumerate(zip(sequence,visits,strict=True)):
        require((kind,k,seed(s,kind,side,k))==(mark["kind"],mark["step"],mark["seed"]),"call alignment")
        rng=np.random.default_rng(mark["seed"])
        sec=k*SECONDS
        at=a["state"][k-1,1] if k else 0.
        h=policy_features(kind, (int(a["counts"][k-1,3]),age) if kind=="T" else
                          (a["x"][k-1] if k else np.zeros_like(a["x"][0]),a["pins"][k]))
        trial=np.zeros_like(a["x"][k])
        masks=[]
        if kind=="D":
            with engine.Prefix(s,a["pins"][k]) as prefix:
                prev=-1
                for j in mark["ids"]:
                    masks.append(prefix.choices(prev))
                    if j!=trial.size:
                        require(0<=j<trial.size and not trial.flat[j], "duplicate D element")
                        trial.flat[j]=1
                    prev=int(j)
            require(mark["ids"][-1]==trial.size and trial.sum()+1==len(mark["ids"]),"D STOP path")
            np.testing.assert_array_equal(trial,a["x"][k])
        else:
            require(len(mark["ids"])==1 and mark["ids"][0]==a["trigger"][k],"T mismatch")
            masks=[np.ones(2,np.uint8)]
        for i,(j,mask) in enumerate(zip(mark["ids"],masks,strict=True)):
            np.testing.assert_array_equal(np.packbits(mask),mark["masks"][i])
            legal=np.flatnonzero(mask)
            logits=h[legal]@theta[kind]
            winner=int(np.argmax((logits-logits.max())+race(rng,len(legal))))
            require(legal[winner]==j,"T/D random action replay")
            lp,score,fd=finite_lp(h[legal],theta[kind],winner)
            errors.append(abs(lp-mark["lp"][i]))
            np.testing.assert_allclose(score,mark["scores"][i],atol=1e-12)
            rows.append([0 if kind=="T" else 1,k,sec,at,lp,j,len(legal)==1,-1,-1])
            for value,dst in ((mark["scores"][i],derivatives),(fd,numerical)):
                vec=np.zeros(72)
                vec[SLICES[kind]]=value
                dst.append(vec)
        for field in ("ids","masks","lp","scores"):
            packed[f"{kind}{k}_{field}"]=mark[field]
    require(max(errors)<1e-10,"T/D log likelihood")
    return np.asarray(rows),np.stack(derivatives),np.stack(numerical),max(errors),packed


def replay_s(data,side,a,row,stats):
    s,(_,caps),weights=data
    net=weights["S"]
    tape=a["trace"]
    req,stage,t,area,n,choice,node,src,logits,saved=tape[:,:10].T
    start=np.flatnonzero(np.r_[True,(req[1:]!=req[:-1]) | (stage[1:]!=stage[:-1])])
    count=np.diff(np.r_[start,len(tape)])
    require(len(start)==row["decisions"] and (count>1).sum()==row["free"] and (np.diff(t)>=0).all()
            and np.isfinite(tape).all() and len(a["done"])==len(start),"S event count")
    np.testing.assert_array_equal(count,n[start])
    np.testing.assert_array_equal(tape[:,:6],np.repeat(tape[start,:6],count,axis=0))
    # Assignment occurs at actual dispatch time, not request arrival or
    # CPU completion. The last installed matrix stays through settlement.
    bucket=np.minimum((t[start]//SECONDS).astype(int),PERIODS-1)
    current=np.full((row["requests"],M),-1,np.int32)
    finished=np.full_like(current,np.nan,dtype=float)
    destinations=np.full_like(current,-1)
    for i,j,host,when in a["done"]:
        i,j,host=int(i),int(j),int(host)
        require(0<=i<len(current) and 0<=j<M and destinations[i,j]==-1,"CPU completion")
        finished[i,j],destinations[i,j]=when,host
    seed_s=key(s.split,s.index,("S",DOMAIN))
    records=[]
    picked=np.zeros_like(a["pairs"][:,:,:,0])
    for k,pos,length in zip(bucket,start,count,strict=True):
        i,j=int(req[pos]),int(stage[pos])
        require(0<=i<len(current) and current[i,j]==-1,"S address repeated")
        ids=np.flatnonzero(a["x"][k,j])
        require(length==len(ids) and np.array_equal(ids,node[pos:pos+length]),"wrong current deployment")
        if length==1:
            winner=int(ids[0])
            require(logits[pos]==0 and saved[pos]==0,"forced score")
        else:
            values=logits[pos:pos+length]
            utility=np.array([proof.noise(seed_s,i,side,j,int(h)) for h in ids])-(values.max()-values)
            tied=ids[utility==utility.max()]
            winner=int(max(tied,key=lambda h:proof.philox(seed_s,i,side,j,int(h),tag=0x54)))
        require(choice[pos]==winner and destinations[i,j]==winner and finished[i,j]>=t[pos],
                "dispatch, sampled action and CPU destination disagree")
        if j and BUS[j-1]==BUS[j]:
            require(current[i,j-1]==src[pos] and finished[i,j-1]==t[pos],"stage continuity")
        current[i,j]=winner
        picked[k,j,winner]+=1
        hit=pos+int(np.searchsorted(ids,winner))
        records.append([2,k,t[pos],area[pos],saved[hit],winner,length==1,i,j])
    records=np.asarray(records)
    np.testing.assert_array_equal(current,destinations)
    np.testing.assert_array_equal(picked,a["pairs"][:,:,:,0])
    np.testing.assert_array_equal(np.bincount(bucket,minlength=PERIODS).cumsum(),a["counts"][:,4])
    drain=t[start]>=PERIODS*SECONDS
    require(drain.sum()==stats["drain_events"] and (drain & (count>1)).sum()==stats["drain_free"],"S drain")
    task,phase,host=(records[:,k].astype(int) for k in (7,8,5))
    completed=finished[task,phase]
    holds=[]
    for k in range(PERIODS-1):
        boundary=(k+1)*SECONDS
        # Complete events exactly on the boundary belong to the next frame.
        active=(records[:,2]<boundary)&(completed>=boundary)
        live=np.zeros_like(a["holders"][k])
        np.add.at(live,(phase[active],host[active]),1)
        np.testing.assert_array_equal(live,a["holders"][k])
        if a["trigger"][k+1]:
            holds.append([k+1,int(live.sum()),int((live*a["x"][k+1]).sum()),
                          int((live*(1-a["x"][k+1])).sum())])
    require(not a["holders"][-1].any(),"terminal pins")
    free=n>1
    counts=count[count>1]
    offsets=np.cumsum(np.r_[0,counts[:-1]])
    chosen=node[free]==choice[free]
    features=tape[free,10:]
    frame=np.minimum((t[free]//900).astype(int),len(caps)-1)
    j,h=stage[free].astype(int),node[free].astype(int)
    np.testing.assert_array_equal(features[:,0],.5+proof.ref.uniform(req[free].astype(np.uint64)+877,
                                                                  key(s.split,s.index,"arrival")))
    np.testing.assert_allclose(features[:,1],s.work[j,h]/500.,rtol=1e-14)
    np.testing.assert_allclose(features[:,2],caps[frame,h]/3000.,rtol=1e-14)
    np.testing.assert_array_equal(features[:,4],src[free]==h)
    require((features[:,[3,5]]>=0).all() and (features[features[:,4]>0,5]==0).all(),"queue units")
    hidden,raw,lp=proof.ref.likelihood(net,features,offsets)
    np.testing.assert_allclose(raw,logits[free],atol=1e-12,rtol=1e-12)
    np.testing.assert_allclose(lp,saved[free],atol=1e-12,rtol=1e-12)
    np.testing.assert_allclose(lp[chosen].sum(),stats["sum_logp"],rtol=1e-12)
    coef=chosen-np.exp(lp)
    dz=coef[:,None]*(1.-hidden**2)*net.reshape(8,8)[:,7]
    # Group by actual decision, not request or candidate. Forced choices
    # retain their row and contribute exactly zero.
    derivatives=np.zeros((len(start),72))
    for h in range(8):
        grad=np.column_stack((dz[:,h,None]*features,dz[:,h],coef*hidden[:,h]))
        derivatives[count>1,8+8*h:16+8*h]=np.add.reduceat(grad,offsets,axis=0)
    fd=np.zeros_like(derivatives)
    eps=2e-6
    for k in range(64):
        d=np.zeros_like(net)
        d[k]=eps
        hi=proof.ref.likelihood(net+d,features,offsets)[2][chosen]
        lo=proof.ref.likelihood(net-d,features,offsets)[2][chosen]
        fd[count>1,k+8]=(hi-lo)/(2*eps)
    return records,derivatives,fd,np.abs(saved[free]-lp).max(),current,holds

def check_clocks(a,td,ss):
    events=np.vstack([td[0],ss[0]])
    analytic=np.vstack([td[1],ss[1]])
    numerical=np.vstack([td[2],ss[2]])
    # Same instant order: T, then D's sampled prefix, then S in native order.
    idx=np.lexsort((np.arange(len(events)),events[:,0],events[:,2]))
    events,analytic,numerical=events[idx],analytic[idx],numerical[idx]
    kind,k,t,at,lp,action,forced,job,stage=events.T
    epoch=k.astype(int)
    np.testing.assert_array_equal(epoch,np.minimum((t//SECONDS).astype(int),PERIODS-1))
    np.testing.assert_array_equal(k[kind==0],np.arange(1,PERIODS))
    require(np.all(t[kind!=2]==k[kind!=2]*SECONDS),"T/D clock")
    require(not analytic[forced>0].any() and not lp[forced>0].any(),"forced gradient")
    np.testing.assert_array_equal(np.unique(epoch[kind==1]),np.flatnonzero(a["trigger"]!=0))
    actual=area_at(a["live"],t)
    np.testing.assert_allclose(actual,at,rtol=1e-10,atol=1e-8)
    each=a["exposure"].sum(1)
    stop=a["state"][:,1]
    remaining=stop[-1]-actual
    require(remaining.min()>=-1e-7,"negative cost-to-go")
    direct=remaining@analytic
    fd=remaining@numerical
    # At every step re-evaluate the prefix integral, including all prior
    # scores and only the cost after each within-step decision.
    prefix=np.zeros((PERIODS+1,72))
    interval=np.zeros((PERIODS,72))
    stage_scores=np.zeros_like(interval)
    native_score=0.
    native_integral=0.
    for i in range(PERIODS):
        here=epoch==i
        stage_scores[i]=analytic[here].sum(0)
        prefix[i+1]=prefix[i]+stage_scores[i]
        interval[i]=each[i]*prefix[i]+(stop[i]-actual[here])@analytic[here]
        # Independent comparator uses only events already observed at this
        # boundary, not the next interval or final-state gradients.
        current=epoch<=i
        check=(stop[i]-actual[current])@analytic[current]
        require(relative(interval[:i+1].sum(0),check)<1.e-8,"step integral")
        np.testing.assert_allclose(lp[(kind==2)&current].sum(),a["state"][i,3],rtol=1e-12,atol=1e-9)
        native_score=max(native_score,relative(prefix[i+1,8:],a["state"][i,4:68]))
        native_integral=max(native_integral,relative(check[8:],a["state"][i,68:]))
    require(max(native_score,native_integral)<1.e-8,"native S gradient")
    naive=each[::-1].cumsum()[::-1]@stage_scores
    drain=t>=PERIODS*SECONDS
    require((kind[drain]==2).all(),"T or D during settlement")
    errors={}
    for name,sl in SLICES.items():
        q=direct[sl]
        step=relative(interval[:,sl].sum(0),q)
        finite=relative(fd[sl],q)
        event=relative(analytic[:,sl],numerical[:,sl])
        require(step<1.e-8 and max(finite,event)<1.e-6,"gradient "+name)
        if name!="S":
            require(relative(naive[sl],q)<1.e-8,"T/D suffix")
        errors[name]=dict(norm=np.linalg.norm(q),step_relative=step,
                          finite_difference_relative=finite,per_event_fd_relative=event)
    coarse_error=relative(naive[8:],direct[8:])
    omitted=remaining[~drain]@analytic[~drain,8:]
    summary=dict(gradients=errors,max_native_S_prefix_relative=native_score,
                 max_native_S_integral_relative=native_integral,
                 wrong_S_at_period_start_relative=coarse_error,
                 wrong_S_without_drain_relative=relative(omitted,direct[8:]),
                 total_logp=lp.sum(),max_area_error=np.abs(actual-at).max(),
                 max_td_logp_error=td[3],max_s_logp_error=ss[3],
                 trigger_opportunities=int((kind==0).sum()),calls=int((a["trigger"]!=0).sum()),
                 retained=int((a["trigger"]==0).sum()),D_decisions=int((kind==1).sum()),
                 S_decisions=int((kind==2).sum()),S_free=int(((kind==2)&(forced==0)).sum()),
                 S_free_drain=int((drain&(forced==0)).sum()))
    arrays=dict(events=events,event_score=analytic,event_derivative=numerical,
                step_scores=stage_scores,step_gradient=interval,all_gradient=direct,all_fd=fd,
                reconstructed_area=actual,post_action_area=remaining)
    return summary,arrays


def audit(engine,data,side,folder=None):
    a,row,visits,stats,ties=execute(engine,data,side)
    ledger=physical(data,a,row)
    td=replay_td(engine,data,side,a,visits)
    ss=replay_s(data,side,a,row,stats)
    clocks,details=check_clocks(a,td,ss)
    require(relative(details["all_gradient"][8:],stats["gradient"])<1.e-8,"native final gradient")
    require(clocks["S_free_drain"]==stats["drain_free"],"missing drain")
    # Fresh empty world. T/D run again with their own keys. The table of
    # independently checked S decisions is for same-path physical replay only.
    b,replayed,marks,_,_=execute(engine,data,side,playback=ss[4])
    equal(a,b,"independent dispatch replay")
    require(replayed==row,"physical summary")
    for v,q in zip(visits,marks,strict=True):
        for k in ("ids","lp","masks","scores"):
            np.testing.assert_array_equal(v[k],q[k])
    s,tape,theta=data
    calls=[v["step"] for v in visits if v["kind"]=="D"]
    result=dict(arm=side,system=s.index,row=row,physical=ledger,clock=clocks,ties=ties,
                calls=calls,triggers=a["trigger"],S_key=key(s.split,s.index,("S",DOMAIN)),
                S_counter_arm=side,TD_keys=[dict(step=v["step"],kind=v["kind"],seed=v["seed"]) for v in visits],
                holders_on_invoke=ss[5],physical_replay_bitwise=True)
    if folder:
        path=folder/f"{s.index}_{side}.npz"
        with path.open("xb") as stream:
            np.savez_compressed(stream,**a,**details,**td[4],cdf=tape[0],caps=tape[1],actions=ss[4],
                                weights_T=theta["T"],weights_D=theta["D"],weights_S=theta["S"])
        result["sha256"]=sha(path)
        write(path.with_suffix(".json"),result)
    return result,a["history"],ss[4],details["step_scores"],a["exposure"].sum(1)


def paired(engine,index,folder=None):
    data=case(index)
    arms=[audit(engine,data,side,folder) for side in (0,1)]
    left,right=arms
    np.testing.assert_array_equal(left[1],right[1])
    np.testing.assert_array_equal(left[2]>=0,right[2]>=0)
    require(left[0]["row"]["hash"]==right[0]["row"]["hash"],"request stream")
    seeds=[v["seed"] for r,*_ in arms for v in r["TD_keys"]]
    seeds += [left[0]["S_key"],key("audit",index,"arrival")]
    require(len(set(seeds))==len(seeds) and left[0]["S_counter_arm"]!=right[0]["S_counter_arm"],
            "domain reuse")
    # An algebraic check for synchronous T/D pair differences only. There
    # is no paired S baseline in this test. No independence theorem is inferred.
    diff=left[4]-right[4]
    scores=.5*(left[3][:,:8]-right[3][:,:8])
    paired_error=relative(diff@scores.cumsum(0),diff[::-1].cumsum()[::-1]@scores)
    require(paired_error<1e-8,"physical-time pair indexing")
    result=dict(system=index,arms=[r[0] for r in arms],paired_td_identity_relative=paired_error,
                S_destinations_different=int((left[2]!=right[2]).sum()),
                same_requests=True,mode="low volume" if index==AUDIT else "synthetic CPU pressure")
    if index==STRESS:
        for arm in result["arms"]:
            holds=np.asarray(arm["holders_on_invoke"])
            require(holds[:,2].sum()>0 and holds[:,3].sum()>0 and arm["clock"]["S_free_drain"]>0,
                    "insufficient stress coverage")
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--run",required=True)
    name=parser.parse_args(argv).run
    require(name.isidentifier() and name.startswith("s_clock_"),"output")
    files=[PROBE,Path(__file__).resolve(),ROOT/"tests/test_s_clock192.py",Path(proof.__file__),
           Path(proof.ref.__file__),ROOT/"training/management192.py",ROOT/"training/noise192.py",
           ROOT/"simulation/catalog192.py",ROOT/"simulation/world192.py",ROOT/"research/REBUILD192/s_entropy.py"]
    sources={p.relative_to(ROOT).as_posix():sha(p) for p in files}
    with single_core() as cpu:
        engine=independent(OUT/name)
        binary=Path(engine.load()._name)
        build=proof.read(binary.parent/"build.json")
        dest=Path(tempfile.mkdtemp(dir=OUT/name,prefix="evidence_"))
        started=time.perf_counter()
        print(dest,flush=True)
        write(dest/"run.json",dict(affinity=cpu,command=["python","-B","-m","research.REBUILD192.s_clock","--run",name],
              revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),sources=sources,
              library=binary.parent.name,build=build,periods=PERIODS,seconds=SECONDS,stream=DOMAIN,
              event_columns="kind(0=T 1=D 2=S) step physical_s area logp action forced request stage",
              score_columns="T[3] D[5] S[64]",trace_columns="request stage physical_s area count chosen node source logit logp scale work rate qcpu local qfirst",
              holders_on_invoke="step total_refs refs_reused refs_retired_still_held",
              state="now area completed_delay S_logp S_prefix[64] S_integral[64]",
              counts="frames arrivals completions active S_events S_free CPU_record_doubles occupancy_record_doubles",
              trigger="-1 initial D no T, 0 hold, 1 invoke"))
        cases=[paired(engine,i,dest) for i in (AUDIT,STRESS)]
        require(all(sha(ROOT/p)==h for p,h in sources.items()) and sha(binary)==build["sha256"] and
                proof.ref.physical()==build["inputs"]["physical"],"changed source")
        summary=dict(cases=cases,hashes={p.name:sha(p) for p in dest.iterdir() if p.is_file()},
                     elapsed_s=time.perf_counter()-started,process=proof.ref.memory(),
                     limits=["Synthetic stochastic policies only. No training or optimizer, no formal performance or generalization test.",
                             "Requests at .001 density for complete traces, second case CPU rates multiplied by .00004 for numerical contention. No production distribution inference.",
                             "Non-normalized positive system area. Finite differences of fixed actions, histories and cost weights. No differentiation through the event engine.",
                             "Time-order objective uses the ideal categorical law. Finite PRNG keys do not prove statistical independence or exact probabilities.",
                             "D/T pair identity checks arithmetic alignment only. S has separate arm counters and no fitted baseline.",
                             "Artificial clock cases cover a finite 16-hour stream plus full settlement. No evidence on long-run trigger frequency."])
        write(dest/"summary.json",summary)
        for case_result in cases:
            for r in case_result["arms"]:
                print(r["system"],r["arm"],r["calls"],r["clock"],flush=True)
    return summary


if __name__=="__main__":
    main()
