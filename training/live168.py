"""Frozen decision-boundary driver. Reuse the native 166 environment and labels."""
import ctypes as ct
from dataclasses import asdict
from hashlib import sha256
import json
import os
import random
import sys
from time import perf_counter
from uuid import uuid4

import numpy as np
import torch

from agents.deployment.decision168 import Decision
from training.environment import Environment, Report, DoublePtr, checked, read_catalog, read_routes
from training.live166 import (GS, Boundary, attach, snapshot, boundary_observation, targets,
                              buffer, require, same, match)
from training.ledger168 import Ledger


def digest(v):
    h = sha256()
    def add(x):
        if isinstance(x,dict):
            h.update(b"{")
            for k in sorted(x):
                add(k)
                add(x[k])
            h.update(b"}")
        elif isinstance(x,(list,tuple)):
            h.update(b"[")
            for item in x:
                add(item)
            h.update(b"]")
        elif isinstance(x,np.ndarray):
            h.update(str((x.dtype.str,x.shape)).encode())
            h.update(x.tobytes())
        elif torch.is_tensor(x):
            add(x.detach().numpy())
        else:
            h.update(json.dumps(x,allow_nan=False).encode()+b"\n")
    add(v)
    return h.hexdigest()


def convert(x,saving):
    if isinstance(x,dict):
        return {k:convert(v,saving) for k,v in x.items()}
    if isinstance(x,(list,tuple)):
        return type(x)(convert(v,saving) for v in x)
    if saving and isinstance(x,np.ndarray):
        return torch.from_numpy(x.copy())
    if not saving and torch.is_tensor(x):
        return x.numpy()
    return x


def restore_boundary(d):
    if d is None:
        return None
    return Boundary(**dict(d,report=Report(**d["report"])))


def audit(env):
    u = ct.c_uint64 * 11
    raw,bins = u(),np.empty(8)
    checked(env.dll.rebuild168_state(env.handle,bins.ctypes.data_as(DoublePtr),raw))
    match(bins.sum(),env.risk()["high"],"rolling age profile",0,1e-7)
    keys = "cpu wire changed requests queues heap events spans raw arrivals load_state"
    return bins,dict(zip(keys.split(),raw,strict=True))


class Session:
    def __init__(self,dll,lib,config,shared=None):
        if config["arm"]==0 and config["periods"]!=168:
            raise ValueError("formal horizon must be 168 GS")
        self.shared = shared is not None
        self.config = dict(config)
        self.env = Environment(dll,config["scene"],config["periods"],occupancy=True)
        self.clean = False
        try:
            attach(self.env,config["arm"])
            dll.rebuild168_observer.argtypes = [ct.c_void_p,ct.c_char_p,ct.c_int]
            dll.rebuild168_state.argtypes = [ct.c_void_p,DoublePtr,ct.POINTER(ct.c_uint64)]
            self.cat = read_catalog(dll)
            self.b,self.prior = snapshot(self.env),None
            self.initial = self.b.frame.copy()
            self.policy = Decision(lib,self.initial,config["model"],shared)
            self.version = self.policy.fingerprint()
            spec = self.policy.kernel.catalog()
            same(spec["caps"],self.initial[32:96].reshape(2,32).T,"quota binding")
            same(np.ravel(spec["nodes"]),self.initial[:32],"initial capacity")
            same(spec["need"],self.cat.stages[:,6:],"RAM/SSD")
            same(spec["routes"],read_routes(dll),"directed paths")
            same(spec["bandwidth"],self.cat.links[:,2],"link capacity")
            self.stream = random.Random(config["stream"])
            self.book = Ledger(config["task"],config["periods"])
            self.trace,self.timings = [],[]
            self.clean = True
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.env.handle:
            self.env.__exit__()

    def inputs(self):
        obs,n = boundary_observation(self.env,self.b,self.prior)
        seconds,_ = audit(self.env)
        h = self.policy.history(self.cat,obs,n,self.b,self.prior,self.env.periods,seconds)
        return h,obs,n

    @torch.no_grad()
    def step(self):
        if not self.clean or self.b.stop or self.policy.fingerprint()!=self.version:
            raise RuntimeError("closed, interrupted or stale episode")
        self.clean = False  # exceptions require replay from last safe boundary
        b = self.b
        tail = b.report.time>=self.env.periods*GS
        t = {}
        if not tail:
            h,obs,n = self.inputs()
            draw = self.stream.getrandbits(64)
            start = perf_counter()
            r,forecast = self.policy.decide(h,draw)
            t["actor"] = perf_counter()-start
            x = r.x.numpy().copy()
            self.env.validate_layout(x)
            start = perf_counter()
            fixed = self.policy(h,action=r.x)
            t["replay"] = perf_counter()-start
            same(r.logs.numpy(),fixed.logs.numpy(),"fixed X replay")
            same(r.x.numpy(),fixed.x.numpy(),"X replay")
            match(r.logs[0].item(),r.logs[1:].sum().item(),"chain rule",0,1e-11)
            gs = len(self.book.records)+1
            key = digest([self.book.task,gs,self.version,self.policy.catalog_id,draw,x])
            decision = dict(inputs=convert(vars(h),False),obs=obs,n=n,draw=draw,x=x,y=r.y,
                            logs=r.logs.numpy(),xi=r.xi.numpy(),gamma=r.gamma.numpy(),
                            prediction=forecast.numpy(),version=self.version,catalog=self.policy.catalog_id)
            start = perf_counter()
            self.book.begin(gs,key)
            t["ledger"] = perf_counter()-start
        else:
            gs,key = self.book.pending["gs"],self.book.pending["action"]
            decision = None
            x = self.trace[gs-1]["decision"]["x"]
            t["ledger"] = 0.
        start = perf_counter()
        self.env.step(x)
        t["physics"] = perf_counter()-start
        end = snapshot(self.env)
        fn=self.env.dll.rebuild171_interval
        fn.argtypes=[ct.c_void_p,DoublePtr,ct.c_size_t]
        interval=buffer(self.env,fn,1408).reshape(2,22,32)
        y,m,d = targets(b,end,x,interval=interval)
        p = end.report
        start = perf_counter()
        row = self.book.post(gs,key,b.report.time,b.risk["area"],p.time,end.risk["area"],
                             p.arrived,p.pending,end.risk["reason"],p.done)
        segment = None
        if row and (end.stop or gs%8==0):
            segment = self.book.cut()["bootstrap"]
        t["ledger"] += perf_counter()-start
        bins,physical = audit(self.env)
        item = dict(gs=gs,action=key,tail=tail,decision=decision,boundary=asdict(end),
                    census=self.env.audit(),physical=physical,bins=bins,settlement=row,
                    labels=dict(y=y,mask=m,delta=d,exposure=p.time-b.report.time),
                    bootstrap=segment)
        self.trace.append(item)
        self.timings.append(t)
        self.b,self.prior = end,b
        require(self.version==self.policy.fingerprint(),"parameter mutation")
        self.clean = True
        return item

    def publish(self,old,master):
        """Coordinator only, after a complete batch and before the next Window."""
        if (not self.clean or self.b.stop or self.book.pending or self.version!=old
                or self.book.time!=self.b.report.time or not self.book.records
                or self.book.records[-1]["gs"]%8 or not all(
                    p is q for p,q in zip(self.policy.parameters(),master.parameters(),strict=True))):
            raise ValueError("unsafe version transition")
        version = master.fingerprint()
        require(version==self.policy.fingerprint(),"mismatched policy publication")
        self.version = version

    def identity(self):
        return dict(schema=17101,config=self.config,version=self.version,catalog=self.policy.catalog_id,
                    initial=digest(self.initial),torch=str(torch.__version__),numpy=str(np.__version__),
                    python=sys.version,threads=torch.get_num_threads(),learning=None)

    def witness(self):
        return digest([asdict(self.b),audit(self.env),self.env.audit(),
                       self.env.observe() if self.b.report.time<GS*self.env.periods else None])

    def save(self,path):
        if not self.clean or self.b.stop or not self.trace or self.policy.fingerprint()!=self.version:
            raise ValueError("save requires a live frozen boundary")
        tmp = path.with_name(path.name+"-"+uuid4().hex)
        tmp.mkdir()
        self.env.save(tmp/"engine")
        checked(self.env.dll.rebuild168_observer(self.env.handle,os.fsencode(tmp/"observer"),1))
        data = dict(trace=self.trace,prior=asdict(self.prior),book=asdict(self.book),
                    rng=self.stream.getstate(),witness=self.witness())
        torch.save(dict(data=convert(data,True),weights=self.policy.state_dict()),tmp/"episode.pt")
        manifest = dict(identity=self.identity(),files=hashes(tmp))
        (tmp/"manifest.json").write_text(json.dumps(manifest),encoding="utf8")
        tmp.rename(path)

    def restore(self,path):
        if self.trace or not self.clean or self.b.report.time:
            raise ValueError("restore requires fresh binding")
        manifest = json.loads((path/"manifest.json").read_text(encoding="utf8"))
        if manifest!={"identity":self.identity(),"files":hashes(path)}:
            raise ValueError("incompatible or damaged checkpoint")
        self.clean = False
        payload = torch.load(path/"episode.pt",map_location="cpu",weights_only=True)
        # Never write through a shared Parameter into another environment.
        if digest(payload["weights"])!=digest(self.policy.state_dict()):
            raise ValueError("frozen parameter mismatch")
        if not self.shared:
            # Rebind the complete frozen state in this fresh process only.
            self.policy.load_state_dict(payload["weights"],strict=True,assign=True)
            require(self.policy.fingerprint()==self.version,"checkpoint parameters")
        data = convert(payload["data"],False)
        self.env.restore(path/"engine")
        checked(self.env.dll.rebuild168_observer(self.env.handle,os.fsencode(path/"observer"),0))
        self.b = snapshot(self.env)
        self.trace,self.prior = data["trace"],restore_boundary(data["prior"])
        self.book = Ledger(**data["book"])
        self.stream.setstate(data["rng"])
        require(self.witness()==data["witness"],"physical reconstruction mismatch")
        require(digest(asdict(self.b))==digest(self.trace[-1]["boundary"]) and
                self.book.time==self.b.report.time and self.book.area==self.b.risk["area"] and
                self.trace[-1]["action"]==(self.book.pending or self.book.records[-1])["action"],
                "trajectory boundary mismatch")
        self.clean = True


def hashes(path):
    return {k:sha256((path/k).read_bytes()).hexdigest()
            for k in ("engine","engine.demand","observer","episode.pt")}
