"""Four actual Sessions. Only complete, single-version batches reach Adam."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import math
import random
import threading
from time import perf_counter as clock

import numpy as np
import psutil
import torch
from agents.deployment.decision168 import Decision
from agents.deployment.value169 import Critic, CalibratedCritic
from training.credit169 import check, Window
from training.live168 import Session, digest, convert
from training.physical169 import Scale
from training.optimizer170 import gradients, controls, empirical, proposal, flat, step


def phase(m,c):
    if not m["batches"]:
        return "initial"
    if m["online"]//c["interval"]>m["calibrations"]:
        return "calibration"
    return "online" if m["online"]<c["online"] else "complete"


def rng():
    name,keys,*rest = np.random.get_state()
    return dict(python=random.getstate(),numpy=[name,keys.tolist(),*rest],
                torch=torch.get_rng_state())


def restore_rng(r):
    random.setstate(r["python"])
    name,keys,*rest = r["numpy"]
    np.random.set_state((name,np.array(keys,dtype=np.uint32),*rest))
    torch.set_rng_state(r["torch"])


def state_of(s):
    if not s:
        return None
    return dict(config=s.config,gs=len(s.book.records),pending=s.b.report.pending,
                physics=s.witness(),risk=s.b.risk,stream=digest(s.stream.getstate()),
                version=s.version,ledger=digest(asdict(s.book)),trace=digest(s.trace))


def rollout(s,w,notify):
    start = clock()
    while not s.b.stop and (w.full or len(w.samples)<8 or w.pending):
        notify(s,len(s.book.records)+1)
        w.record(s,s.step())
    w.finish(s)
    notify(s,None)
    return clock()-start


def records(j,s,w,i,detail,lam):
    first = w.first+i
    sample = w.samples[i]
    d,row = sample.decision,sample.row
    x = d["x"]
    prev = s.trace[first-1]["decision"]["x"] if first else np.zeros_like(x)
    items = s.trace[first:] if row["tail"] else [s.trace[first]]
    times = s.timings[len(s.timings)-len(s.trace)+first:]
    spent = times if row["tail"] else times[:1]
    end = items[-1]
    report = end["boundary"]["report"]
    shared = sum(a["labels"]["delta"]["shared"] for a in items)
    return dict(slot=j,task=w.task,scene=s.config["scene"],gs=row["gs"],action=row["action"],
                actor=d["version"],catalog=d["catalog"],draw=d["draw"],X=digest(x),
                replicas=int(x.sum()),stages=x.sum(1).tolist(),nodes=x.sum(0).tolist(),
                changes=int((x!=prev).sum()),logs=d["logs"].tolist(),gate=detail["gate"],
                xi=d["xi"].tolist(),gamma=d["gamma"].tolist(),report=report,
                shared_seconds=[float(shared[:32].sum()),float(shared[32:].sum())],
                residence=row["area1"],physical=row["physical"],extra=row["extra"],
                cost=row["c"],failure=row["f"],reason=row["reason"],lam=lam,
                reward=-row["c"]-lam*row["f"],tail=row["tail"],unsettled=False,
                audit=end["physical"],inputs=digest(d["inputs"]),successor=digest(items),
                actor_s=spent[0]["actor"],replay_s=spent[0]["replay"],
                physics_s=spent[0]["physics"],drain_s=sum(t["physics"] for t in spent[1:]))


def episode(s,kind,seconds,lam):
    end = s.book.terminal
    p = s.b.report
    check(end and abs(math.fsum(x["c"] for x in s.book.records)-end["cost"])<1e-10
          and sum(x["f"] for x in s.book.records)==end["f"],"ledger")
    return dict(task=s.book.task,scene=s.config["scene"],arm=s.config["arm"],kind=kind,
                versions=sorted({t["decision"]["version"] for t in s.trace if t["decision"]}),
                gs=len(s.book.records),**end,report=asdict(p),seconds=seconds,
                fixed_lambda=lam,fixed_return=-end["cost"]-lam*end["f"],
                e2e=p.delay/p.arrived if p.done and p.arrived else None,p95=None,p99=None)


class Trainer:
    def __init__(self,dll,lib,c,identity,path=None):
        self.dll,self.lib,self.c,self.source = dll,lib,c,digest(identity)
        self.slots = [None]*4
        self.elapsed = [0.]*4
        self.other = []
        if path is None:
            random.seed(c["seed"])
            np.random.seed(c["seed"])
            torch.manual_seed(c["seed"]+169000)
            self.m = dict(batches=0,online=0,calibrations=0,attempts=0,accepted=0,
                          online_accepted=0,rejected=0,reduced=0,halves=0,gs=0,
                          risk=[],lam=c["lambda0"],entropy=dict(history=[],reference=None,
                          active=[False,False]),generations=[0]*4)
            self.scale = Scale()
            s = Session(dll,lib,self.scenario("initial",0))
            self.initial = s.initial
            self.actor = s.policy
            s.close()
        else:
            data = torch.load(path/"learning.pt",weights_only=True,map_location="cpu")
            check(data["source"]==self.source and data["config"]==c,"learning identity")
            self.m,self.elapsed = data["m"],data["elapsed"]
            self.scale = Scale.restore(data["scale"])
            self.initial = data["initial"].numpy()
            self.actor = Decision(lib,self.initial,c["seed"])
            self.actor.load_state_dict(data["actor"])
        self.corrected=c.get("arm171","corrected")=="corrected"
        self.critic = CalibratedCritic() if self.corrected else Critic()
        opts = dict(betas=tuple(c["betas"]),eps=c["eps"],weight_decay=0.,foreach=False)
        self.a = torch.optim.Adam(self.actor.parameters(),lr=c["actor_lr"],**dict(opts,betas=(c.get("actor_beta1",c["betas"][0]),c["betas"][1])))
        self.v = torch.optim.Adam(self.critic.parameters(),lr=c["critic_lr"],**opts)
        if path is not None:
            self.critic.load_state_dict(data["critic"])
            self.a.load_state_dict(data["adam"])
            self.v.load_state_dict(data["value_adam"])
            for j,cfg in enumerate(data["slots"]):
                if cfg:
                    s = Session(dll,lib,cfg,self.actor)
                    self.slots[j] = s
                    s.restore(path/str(j))
            restore_rng(data["random"])
            check(self.signature()==data["signature"],"learning restoration")
        self.steps()

    def steps(self):
        for opt,key in ((self.a,"accepted"),(self.v,"batches")):
            steps = {int(d["step"]) for d in opt.state.values()} or {0}
            check(steps=={self.m[key]},"Adam counter")

    def signature(self):
        return digest([self.actor.state_dict(),self.critic.state_dict(),self.a.state_dict(),
                       self.v.state_dict(),self.scale.state(),self.m,rng(),
                       [state_of(s) for s in self.slots]])

    def save(self,path):
        for j,s in enumerate(self.slots):
            if s:
                s.save(path/str(j))
        torch.save(dict(config=self.c,source=self.source,m=self.m,elapsed=self.elapsed,
                        initial=torch.from_numpy(self.initial),scale=self.scale.state(),
                        actor=self.actor.state_dict(),critic=self.critic.state_dict(),
                        adam=self.a.state_dict(),value_adam=self.v.state_dict(),
                        slots=[s.config if s else None for s in self.slots],
                        random=rng(),signature=self.signature()),path/"learning.pt")

    def scenario(self,kind,j):
        c,m = self.c,self.m
        k = m["generations"][j] if kind=="online" else (
            m["calibrations"]+1 if kind=="calibration" else 0)
        scene = c["scenes"][kind][j]+4*k
        stream = c["streams"][kind][j]+4*k
        arm,periods = 0,168
        if c["profile"]=="diagnostic":
            arm,periods = 2,([2 if k==0 else 10,9,17,18][j] if kind=="online" else 1)
        return dict(arm=arm,periods=periods,scene=scene,stream=stream,model=c["seed"],
                    source=self.source,task=f"{kind}-{j}-{k}-{scene}")

    def fresh(self,kind,j):
        return Session(self.dll,self.lib,self.scenario(kind,j),self.actor)

    def close(self):
        for s in self.slots+self.other:
            if s:
                s.close()

    def run_batch(self,progress):
        start = clock()
        m,c = self.m,self.c
        kind = phase(m,c)
        check(kind!="complete","budget exhausted")
        full = kind!="online"
        old = self.actor.fingerprint()
        cv = digest(self.critic.state_dict())
        pred = flat(self.actor.actor.predict)
        risk = m["lam"]
        clock_state = m["entropy"]
        active = controls(clock_state)
        total = c["online"]+c["online"]//c["interval"]
        pure = m["attempts"]*10>=9*total
        if full:
            retained = [state_of(s) for s in self.slots]
            for j in range(4):
                self.other.append(self.fresh(kind,j))
            envs = self.other
        else:
            for j,s in enumerate(self.slots):
                if not s:
                    self.slots[j] = self.fresh(kind,j)
                    self.elapsed[j] = 0.
                    m["generations"][j] += 1
            envs = self.slots
        check(all(len({key(s) for s in envs})==4 for key in (
            lambda s:s.env.handle,lambda s:s.config["stream"],lambda s:s.config["scene"],
            lambda s:id(s.policy.kernel),lambda s:id(s.book))),"environment alias")
        windows = [Window(s,self.critic,self.scale,risk,full=full) for s in envs]
        lock = threading.Lock()
        def notify(s,n):
            with lock:
                progress(kind,envs.index(s),s,n)
        with ThreadPoolExecutor(c["workers"]) as pool:
            jobs = [pool.submit(rollout,s,w,notify) for s,w in zip(envs,windows)]
            durations = [f.result() for f in jobs]
        collect = clock()-start
        check(self.actor.fingerprint()==old and cv==digest(self.critic.state_dict()),"collection mutation")
        if full:
            check(retained==[state_of(s) for s in self.slots],"online slot advanced")
        direction,dc,summary,rows,layers = gradients(windows,self.critic,not pure,active,return_layers=True)
        actions,settlements,episodes,raw = [],[],[],[]
        for j,(s,w) in enumerate(zip(envs,windows)):
            for i,t in enumerate(w.samples):
                detail = summary["details"][len(actions)]
                actions.append(records(j,s,w,i,detail,risk))
                settlements.append(t.row)
            raw.append(s.trace[w.first:])
            if not full:
                self.elapsed[j] += durations[j]
            if s.b.stop:
                episodes.append(episode(s,kind,durations[j] if full else self.elapsed[j],c["fixed_lambda"]))
        t = clock()
        result = None
        if kind!="initial":
            result = proposal(self.actor,self.a,direction,lambda:empirical(rows),c["kl"],
                              layers=layers,protect=self.corrected)
            m["attempts"] += 1
            m["halves"] += result["halves"]
            if result["accepted"]:
                m["accepted"] += 1
                m["online_accepted"] += int(not full)
                m["reduced"] += int(result["halves"]>0)
            else:
                m["rejected"] += 1
        actor_s = clock()-t
        new = self.actor.fingerprint()
        check((new!=old)==bool(result and result["accepted"]),"version change")
        t = clock()
        v0 = flat(self.critic)
        step(self.critic,self.v,dc)
        if kind=="initial" and self.corrected:
            self.critic.calibrate(episodes)
        movement = float((flat(self.critic)-v0).norm())
        check(math.isfinite(movement),"nonfinite Critic")
        critic_s = clock()-t
        if full:
            check(len(episodes)==4 and all(e["versions"]==[old] for e in episodes),"mixed full task")
            rate = sum(e["f"] for e in episodes)/4
            m["risk"].append(rate)
            m["lam"] = max(0.,risk+c["lambda_step"]*(rate-c["epsilon"]))
            m["calibrations"] += int(kind=="calibration")
        else:
            m["online"] += 1
        m["gs"] += len(actions)
        m["batches"] += 1
        self.steps()
        clock_state["active"] = active
        clock_state["history"] = (clock_state["history"]+[summary["normalized"]])[-8:]
        if kind=="initial":
            clock_state["reference"] = summary["normalized"]
        self.scale = self.scale.after(t.label for w in windows for t in w.samples)
        for j,s in enumerate(envs):
            if s.b.stop:
                s.close()
                if not full:
                    self.slots[j] = None
        self.other = []
        for s in self.slots:
            if s:
                s.publish(old,self.actor)
        summary.update(kind=kind,actor_before=old,actor_after=new,critic_before=cv,
                       critic_after=digest(self.critic.state_dict()),critic_move=movement,
                       pred_move=float((flat(self.actor.actor.predict)-pred).norm()),
                       actor_adam=digest(self.a.state_dict()),critic_adam=digest(self.v.state_dict()),
                       proposal=result,progress=self.m,scale=self.scale.state(),pure=pure,
                       lengths=[len(w.samples) for w in windows],lam_old=risk,
                       starts=[w.first for w in windows],bootstrap=[
                           None if w.bootstrap is None else w.bootstrap.tolist() for w in windows],
                       slots=[state_of(s) for s in self.slots],signature=self.signature(),
                       collect_s=collect,actor_s=actor_s,critic_s=critic_s,
                       rss=psutil.Process().memory_info().rss/2**20,
                       peak=psutil.Process().memory_info().peak_wset/2**20,
                       reward=sum(x["reward"] for x in actions)/summary["budget"],
                       fixed=sum(-x["cost"]-c["fixed_lambda"]*x["failure"] for x in actions)/summary["budget"])
        return dict(actions=actions,settlements=settlements,episodes=episodes,updates=[summary]),raw
