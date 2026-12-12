"""Environment B. One hardware realization per continuous native trajectory."""
import argparse
import ctypes as C
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import numpy as np

from .configuration import audit, digest
from .paths import CONFIG, NATIVE, PROJECT, RESULTS
from .validation.environment_b import dump, table
from .validation.environment_b_build import COMPILER, PROBE, compile_probe
from .validation.environment_b_demand import Demand, H
from .validation.environment_b_design import legal, fees
from .validation.environment_b_pair import ROW, stats

# The candidate extends the accepted physical inputs; it does not load archived runs.
SPEC = CONFIG/"environment_b.json"
SPEC_SHA = "d18ece3035adecd57ec324ca92bbd830d5e533a02c82c4ce3668418496ed2ae1"
TAIL = 1.50001
DONE = C.CFUNCTYPE(None,C.c_int,C.c_double,C.c_int)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def fingerprint(value):
    return sha256(json.dumps(value,sort_keys=True,allow_nan=False,separators=(",",":")).encode()).hexdigest()


def profile(demand_key):
    contract = audit()
    check(contract["status"]=="PASS" and digest(SPEC)==SPEC_SHA,"Unverified environment inputs")
    spec = read(SPEC)
    check(spec["schema"]=="environment-b-fixed-v1","Unknown environment schema")
    check(demand_key in spec["demand_keys"],"Unknown demand key")
    eff = contract["effective_configuration"]
    hw = spec['hardware']
    sources = [Path(__file__),NATIVE/"native_api.cpp",NATIVE/"native_exact.cpp",PROBE,
               CONFIG/"contract.json",SPEC,CONFIG/"exp112_lifecycle.json",Path(__file__).with_name("formal_userplan.py")]
    sources += [PROBE.with_name("environment_b"+suffix+".py")
                for suffix in ("","_build","_design","_demand","_pair")]
    identity = dict(version=1,hardware_id=hw["key"],demand_key=demand_key,period_s=H,
                    capacity_scope="fixed_all_runs",scheduler="native_frozen_heuristic",
                    hardware_sha256=fingerprint(hw),numpy=np.__version__,compiler=digest(COMPILER),
                    inputs={p.relative_to(PROJECT).as_posix():digest(p) for p in sources})
    return spec,hw,eff,identity


def layout(value,hw):
    x=np.asarray(value)
    check(x.shape==(28,32) and x.dtype.kind in "biuf" and np.isin(x,(0,1)).all(),"Expected 28x32 binary action")
    x=np.array(x,dtype=bool,order="C",copy=True)
    check(legal(x,hw),"Coverage or RAM/SSD violation")
    return x


def capacity(hw):
    return np.r_[hw["cpu_CU_s"],np.repeat(hw["link_Mbps_each_direction"],2),np.full(32,hw["ap_Mbps"])]


def bind(lib):
    ptr,integer,real=C.c_void_p,C.c_int,C.c_double
    lib.fast_create.argtypes=[integer]
    lib.fast_create.restype=ptr
    for name,restype,args in (
        ("fast_destroy",None,()),("fast_use_bounded",integer,()),("fast_now",real,()),
        ("fast_active",integer,()),("fast_verify",integer,(ptr,ptr)),
        ("fast_set_layout",integer,(ptr,)),("fast_set_callbacks",None,(ptr,ptr)),
        ("fast_save_state",integer,(C.c_char_p,)),("fast_restore_state",integer,(C.c_char_p,)),
        ("fast_add_arrivals",integer,(ptr,integer)),("fast_advance",integer,(real,)),
        ("fast_score_detail",integer,(integer,ptr)),("fast_score",integer,(integer,ptr)),
        ("eb_observe",integer,(ptr,ptr))):
        fn=getattr(lib,name)
        fn.argtypes=[ptr,*args]
        fn.restype=restype


class Score(C.Structure):
    _fields_=[(name,C.c_int) for name in ("arrived","done","timeout","pending")]+[("mean",C.c_double)]


def check_resume(folder,identity):
    state=read(folder/"checkpoint.json")
    check(state["identity"]==identity,"Resume requires the same hardware, demand, compiler and source")
    for f in ("engine.chk","cohort.npz"):
        check(digest(folder/f)==state["files"][f],"Checkpoint changed: "+f)
    return state


class EnvironmentB:
    """Apply a legal matrix once per GS. Only current and past state is observable."""

    def __init__(self,out,demand_key,resume=None):
        spec,self._hw,eff,self.identity=profile(demand_key)
        saved=check_resume(resume,self.identity) if resume else None
        self._demand=Demand(spec,demand_key)
        self._capacity=capacity(self._hw)
        self._out=out
        out.mkdir(parents=True,exist_ok=False)
        dump(out/"identity.json",dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],
             cwd=PROJECT,text=True).strip(),resume_sha256=digest(resume/"checkpoint.json") if resume else None,
             identity=self.identity))
        dump(out/"hardware.json",self._hw)
        self._lib,_=compile_probe(out/"build",self._hw,eff)
        bind(self._lib)
        self._handle=self._lib.fast_create(0)
        check(self._handle,"Native engine creation failed")
        self._old=None
        self._last_counts=np.zeros((32,10),dtype=int)
        self._cohort=None
        self._cursor=0
        self._rows=[]
        self._finished=False
        try:
            if saved:
                self._restore(resume,saved)
            else:
                check(self._lib.fast_use_bounded(self._handle)==0,"Bounded engine required")
            self._sample()
        except Exception:
            self.close()
            raise

    def close(self):
        if self._handle:
            self._lib.fast_destroy(self._handle)
            self._handle=None

    def _sample(self):
        check(self._handle,"Session closed")
        state=np.empty((168,5),float)
        x=np.empty((28,32),dtype="u1")
        check(not self._lib.eb_observe(self._handle,state.ctypes.data,x.ctypes.data),"Observation failed")
        check(np.array_equal(state[:,0],self._capacity),"Resource capacity changed within trajectory")
        check(np.isfinite(state).all() and (state[:,2]<=state[:,0]+1e-8).all() and
              (state>=-1e-8).all(),"Invalid resource observation")
        if self._old is not None:
            check(np.array_equal(x,self._old),"Active layout mismatch")
        return state

    def observe(self):
        check(self._handle and not self._finished,"Session has been finalized")
        return dict(time_s=self._lib.fast_now(self._handle),resources=self._sample(),
                    layout=None if self._old is None else self._old.copy(),
                    hardware=json.loads(json.dumps(self._hw)),last_ap_service_counts=self._last_counts.copy())

    def _restore(self,folder,state):
        self._rows=state["periods"]
        self._cursor=state["cursor"]
        self._old=layout(state["layout"],self._hw)
        with np.load(folder/"cohort.npz",allow_pickle=False) as z:
            self._cohort=(z["arrival"],z["ends"])
            self._last_counts=z["counts"]
        check(not self._lib.fast_restore_state(self._handle,bytes(folder/"engine.chk")),"Native restore failed")
        check(self._lib.fast_now(self._handle)==len(self._rows)*H and
              self._lib.fast_active(self._handle)==int((self._cohort[1]==0).sum()) and
              sha256(self._sample()).hexdigest()==state["resources_sha256"],"Restored clock or queues differ")

    def _advance(self,tail=False):
        p=len(self._rows)
        external=self._demand.requests(p)
        if tail:
            external=external[external["seconds"]<p*H+TAIL]
        block=np.zeros(len(external),dtype=ROW)
        start=self._cursor
        block["id"]=np.arange(start,start+len(block))
        for dest,src in (("t","seconds"),("uid","uid"),("ap","ap"),("service","service")):
            block[dest]=external[src]
        check(len(block)>0 or tail,"Empty registered GS")
        prior=self._cohort[1] if self._cohort is not None else np.empty(0)
        current=np.zeros(len(block))
        bad=[]
        @DONE
        def terminal(idx,when,expired):
            target,offset=(current,idx-start) if idx>=start else (prior,idx-start+len(prior))
            if not 0<=offset<len(target) or target[offset]!=0:
                bad.append(idx)
            else:
                target[offset]=-when if expired else when
        native=self._lib
        x=self._handle
        native.fast_set_callbacks(x,None,terminal)
        samples=[]
        try:
            check(not native.fast_add_arrivals(x,block.ctypes.data,len(block)),"Arrival injection failed")
            for dt in ([TAIL] if tail else range(300,H+1,300)):
                check(not native.fast_advance(x,p*H+dt) and native.fast_now(x)==p*H+dt,"Clock mismatch")
                if not tail:
                    samples.append(self._sample())
        finally:
            native.fast_set_callbacks(x,None,None)
        check(not bad and (prior!=0).all(),"Missing or duplicate terminal")
        errors=np.empty(2,float)
        check(not native.fast_verify(x,errors.ctypes.data,errors.ctypes.data+8),"Conservation failure")
        check(int((current==0).sum())==native.fast_active(x),"Active count mismatch")
        if p:
            self._settle(p-1)
        if tail:
            return
        self._last_counts=np.bincount(block["ap"]*10+block["service"],minlength=320).reshape(32,10)
        self._cursor+=len(block)
        self._cohort=(block["t"].copy(),current)
        return np.array(samples),dict(gs=p+1,arrived=len(block),active=int((current==0).sum()),
             request_sha256=sha256(external).hexdigest(),work_error=errors[0],capacity_error=errors[1])

    def _settle(self,p):
        row=self._rows[p]
        arrival,ends=self._cohort
        dt=np.abs(ends)-arrival
        check((ends!=0).all() and (dt>=0).all() and (dt<=1.50000001).all(),"Invalid request lifetime")
        check(np.allclose(dt[ends<0],1.5,atol=1e-8,rtol=0),"Deadline mismatch")
        sums=stats(np.where(ends<0,-1.,dt))
        score=Score()
        check(not self._lib.fast_score(self._handle,p,C.byref(score)) and
              score.pending==0 and score.arrived==row["arrived"]==len(ends) and
              score.done==sums["completed"] and score.timeout==sums["timeouts"] and
              abs(score.mean*1000-sums["penalized_ms"])<1e-7,"Score mismatch")
        row.update(sums,terminal_sha256=sha256(ends).hexdigest(),
                   reward_raw=-10*score.mean-row["holding"]-row["switch"])

    def step(self,action):
        """Advance exactly one GS, keeping in-flight work. No rollout lookahead."""
        check(self._handle and not self._finished,"Session closed")
        check(len(self._rows)+1<self._demand.steps,"A background interval is required for settlement")
        x=layout(action,self._hw)
        prev=self._old if self._old is not None else x
        holding,switch=fees(x,prev,self._hw)
        if self._old is None or not np.array_equal(x,prev):
            check(not self._lib.fast_set_layout(self._handle,x.ctypes.data),"Layout rejected")
        self._old=x
        before=self._sample()
        samples,row=self._advance()
        end=self._sample()
        util=(end[:,4]-before[:,4])/(H*self._capacity)
        check((util>=-1e-8).all() and (util<=1+1e-8).all(),"Capacity exceeded")
        row.update(holding=holding,switch=switch,changed_bits=int((x!=prev).sum()),
                   layout_hex=np.packbits(x).tobytes().hex(),resources_sha256=sha256(end).hexdigest(),
                   cpu_max=float(util[:32].max()),wired_max=float(util[32:136].max()))
        np.save(self._out/f"resources_{row['gs']:04d}.npy",samples,allow_pickle=False)
        row["samples_sha256"]=sha256(samples).hexdigest()
        self._rows.append(row)
        return self.observe()

    def checkpoint(self):
        check(self._handle and self._rows and not self._finished,"No live boundary")
        folder=self._out
        check(not (folder/"engine.chk").exists(),"Checkpoint already exists")
        check(not self._lib.fast_save_state(self._handle,bytes(folder/"engine.chk")),"Save failed")
        times,ends=self._cohort
        np.savez(folder/"cohort.npz",arrival=times,ends=ends,counts=self._last_counts)
        dump(folder/"checkpoint.json",dict(identity=self.identity,layout=self._old.astype(int).tolist(),
             cursor=self._cursor,periods=self._rows,resources_sha256=sha256(self._sample()).hexdigest(),
             files={f:digest(folder/f) for f in ("engine.chk","cohort.npz")}))

    def finish(self):
        """Settle a disposable endpoint. Resumption uses the pre-tail checkpoint."""
        check(self._handle and self._rows and not self._finished,"No live boundary")
        self._finished=True
        self._advance(tail=True)
        table(self._out/"periods.csv",self._rows)
        dump(self._out/"receipt.json",dict(periods=len(self._rows),boundary_s=len(self._rows)*H,
             terminal_clock_s=self._lib.fast_now(self._handle),target_requests=self._cursor,
             settled=sum(r["completed"]+r["timeouts"] for r in self._rows),
             tail_background_active=self._lib.fast_active(self._handle),
             hardware_sha256=self.identity["hardware_sha256"],periods_sha256=digest(self._out/"periods.csv")))


def main():
    parser=argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--steps",required=True,type=int)
    parser.add_argument("--resume",type=Path,help="Trusted previous Environment B output directory")
    parser.add_argument("--demand-key",type=int)
    parser.add_argument("--layout",type=Path,help="A legal 28x32 JSON binary matrix")
    args=parser.parse_args()
    out=args.output.resolve()
    check(out.is_relative_to(RESULTS.resolve()) and out.parent!=RESULTS.resolve() and
          out!=RESULTS.resolve(),"Use a new run under runs/results/<round>")
    start=0
    key=args.demand_key
    if args.resume:
        folder=args.resume.resolve()
        check(folder.is_relative_to(RESULTS.resolve()),"Expected local checkpoint")
        state=read(folder/"checkpoint.json")
        if key is None:
            key=state["identity"]["demand_key"]
        start=len(state["periods"])
    else:
        check(key is not None and args.layout,"New runs require --layout and --demand-key")
    check(0<args.steps and start+args.steps<read(SPEC)["days"]*12,"Invalid horizon or missing tail")
    action=layout(read(args.layout),read(SPEC)["hardware"]) if args.layout else None
    env=EnvironmentB(out,key,args.resume)
    try:
        if action is None:
            action=env.observe()["layout"]
        for _ in range(args.steps):
            observation=env.step(action)
            print("GS boundary",observation["time_s"],flush=True)
        env.checkpoint()
        env.finish()
    finally:
        env.close()


if __name__=="__main__":
    main()
