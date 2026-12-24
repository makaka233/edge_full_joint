"""Freeze before collection, validate the actual records, then replay without sampling."""
from copy import deepcopy
from dataclasses import dataclass
import math

import torch

from agents.deployment.decision168 import Input
from agents.deployment.value169 import features, values, value_loss
from training.live166 import N0, GS
from training.live168 import digest
from training.physical169 import auxiliary, combine, denominators


def check(condition,reason):
    if not condition:
        raise ValueError(reason)


def history(d):
    return Input(**{k:torch.from_numpy(v.copy()) if k!="catalog_id" else v
                    for k,v in d["inputs"].items()})


def resources(net,ids,x):
    check(len(ids)==32 and all(0<=i<w for i,w in zip(ids,net.widths)),"local option")
    y = net.counts[net.start+torch.as_tensor(ids)].T.contiguous()
    check(torch.equal(y,torch.stack([x[group].long().sum(0) for group in net.groups])),
          "resource identity")
    return y


def replay(policy,d,probe=False):
    check(d["version"]==policy.fingerprint() and d["catalog"]==policy.catalog_id,"stale binding")
    h = history(d)
    if probe:
        for v in (h.rates,h.split,h.risk_bins,h.links):
            v.requires_grad_()
    sc = policy.encode(h)
    x = torch.from_numpy(d["x"].copy())
    rec = policy.score(sc,action=x)
    check(torch.equal(x,rec.x) and tuple(d["y"])==rec.y,"action replay")
    for k,v in (("prediction",sc.forecast),("logs",rec.logs),("xi",rec.xi),("gamma",rec.gamma)):
        check(torch.equal(v.detach(),torch.from_numpy(d[k])),k+" mismatch")
    y = resources(policy.actor,rec.y,x)
    return h,sc,rec,y


@dataclass(frozen=True)
class Sample:
    row: dict
    decision: dict
    label: dict
    stamp: str

    def verify(self):
        check(self.stamp==digest([self.row,self.decision,self.label]),"modified sample")


class Window:
    """External caller owns Session.step. No optimizer or implicit task resets."""
    def __init__(self,s,critic,scale,lam,*,full):
        check(s.clean and not s.b.stop and not s.book.pending,"not a decision boundary")
        check(not full or not s.trace,"full task must start at zero")
        check(math.isfinite(lam) and lam>=0,"risk multiplier")
        self.full,self.lam,self.scale = full,lam,scale
        self.old = deepcopy(critic).eval().requires_grad_(False)
        self.version = digest(critic.state_dict())
        self.policy = s.policy
        self.actor = s.policy.fingerprint()
        self.env = digest(s.config)
        self.catalog,self.task = s.policy.catalog_id,s.book.task
        self.first = len(s.trace)
        self.next = self.first
        self.samples = []
        self.pending = None
        self.tails = []
        self.target = None
        self.bootstrap = None
        self.elapsed = s.b.report.time

    def record(self,s,item):
        check(self.target is None and self.next==len(s.trace)-1 and item is s.trace[-1]
              and s.clean and digest(s.config)==self.env and self.task==s.book.task
              and self.catalog==s.policy.catalog_id and self.actor==s.version,"window binding")
        gs = self.first+len(self.samples)+1
        check(item["gs"]==gs and (self.full or gs-self.first<=8),"decision budget")
        d,label = item["decision"],item["labels"]
        check(label["exposure"]>0 and label["exposure"]==s.b.report.time-self.elapsed,"duration")
        if d is not None:
            check(not item["tail"] and self.pending is None and d["version"]==self.actor
                  and d["catalog"]==self.catalog and d["inputs"]["catalog_id"]==self.catalog,
                  "unexpected action")
            self.pending = (d,label,digest([d,label]))
        else:
            check(item["tail"] and self.pending is not None and gs==s.env.periods,"orphan tail")
            self.tails.append((item["action"],label))
        actual,primary,stamp = self.pending
        key = digest([self.task,gs,self.actor,self.catalog,actual["draw"],actual["x"]])
        check(stamp==digest([actual,primary]) and key==item["action"],"action key")
        x = torch.as_tensor(actual["x"])
        mask = torch.as_tensor(label["mask"])
        wire = torch.as_tensor(label["delta"]["wire"])
        expected = (x[:,:,None,None]==torch.arange(2)[None,None,:,None]).expand_as(mask).clone()
        expected[...,2] &= (wire>0).unsqueeze(2)
        check(torch.equal(mask,expected),"invalid branch or exposure")
        row = item["settlement"]
        if row is not None:
            check(row==s.book.records[-1] and row["task"]==self.task and row["gs"]==gs
                  and row["action"]==key and row["start"]==(gs-1)*GS and row["end"]==s.b.report.time
                  and row["terminal"]==s.b.stop,"settlement mismatch")
            self.samples.append(Sample(row,actual,primary,digest([row,actual,primary])))
            self.pending = None
        self.elapsed = s.b.report.time
        self.next += 1

    @torch.no_grad()
    def finish(self,s):
        check(self.target is None and s.clean and self.pending is None and self.samples
              and self.next==len(s.trace) and self.env==digest(s.config)
              and self.actor==s.policy.fingerprint() and self.catalog==s.policy.catalog_id
              and self.version==digest(self.old.state_dict()),"missing, pending or stale")
        for sample in self.samples:
            sample.verify()
        if self.full:
            end = s.book.terminal
            check(end and s.b.stop and len(self.samples)==len(s.book.records),"missing true suffix")
            target = torch.tensor([[end["cost"]-t.row["area0"]/N0,end["f"]] for t in self.samples])
        else:
            rest = torch.zeros(2)
            if not s.b.stop:
                h,_,_ = s.inputs()
                self.bootstrap = values(self.old(features(h,self.policy.encode(h))))
                rest = self.bootstrap
            rows = []
            for t in reversed(self.samples):
                rest = rest+rest.new_tensor([t.row["c"],t.row["f"]])
                rows.append(rest)
            target = torch.stack(rows[::-1])
        check(torch.isfinite(target).all() and (target>=0).all() and (target[:,1]<=1).all(),"targets")
        self.target = target.detach()
        self.seal = digest([self.target,self.actor,self.version,self.scale.state(),self.lam,
                            self.full,self.env,self.catalog,[t.stamp for t in self.samples]])
        return self.target

    def validate(self,critic):
        check(self.target is not None and self.actor==self.policy.fingerprint()
              and self.version==digest(critic.state_dict())==digest(self.old.state_dict())
              and self.seal==digest([self.target,self.actor,self.version,self.scale.state(),self.lam,
                                     self.full,self.env,self.catalog,[t.stamp for t in self.samples]]),
              "invalid frozen version or target")
        for sample in self.samples:
            sample.verify()


def advantage(target,old,lam):
    # G-b = (V_C - y_C) + lambda (V_F - y_F)
    return ((old[:,0]-target[0])+lam*(old[:,1]-target[1])).detach()


def performance(logs,adv):
    return -(logs[...,1:]*adv.detach()).sum(-1)


def losses(w,i,critic,counts,probe=False):
    t = w.samples[i]
    t.verify()
    h,sc,rec,y = replay(w.policy,t.decision,probe)
    f = features(h,sc)
    old = values(torch.stack((w.old(f),w.old(f,y))))
    adv = advantage(w.target[i],old,w.lam)
    raw = torch.stack((critic(f),critic(f,y)))
    parts = value_loss(raw,w.target[i])
    pred = sc.forecast[...,:8].reshape(22,32,2,4)
    aux,channels = auxiliary(pred,t.label,w.scale,counts)
    return dict(h=h,sc=sc,record=rec,y=y,raw=raw,old=old,adv=adv,parts=parts,
                critic=parts.sum(1).mean(),main=performance(rec.logs,adv),
                prediction=pred,aux=aux,channels=channels)


def vector(loss,params,retain=False):
    if loss is None:
        return torch.cat([torch.zeros_like(p).flatten() for p in params])
    grad = torch.autograd.grad(loss,params,allow_unused=True,retain_graph=retain)
    return torch.cat([(torch.zeros_like(p) if g is None else g).flatten()
                      for p,g in zip(params,grad,strict=True)])


def batch(windows,critic,planned,enabled=True,inspect=None):
    """Stream a single batch. Fixed scaling, no per-survivor normalization."""
    check(len(windows)==planned>0,"missing environment")
    first = windows[0]
    check(len({(w.task,w.env) for w in windows})==planned,"duplicate trajectory")
    params = tuple(first.policy.parameters())
    cp = tuple(critic.parameters())
    for w in windows:
        w.validate(critic)
        check((w.actor,w.full,w.scale,w.lam)==(first.actor,first.full,first.scale,first.lam)
              and all(a is b for a,b in zip(params,w.policy.parameters(),strict=True)),"mixed batch")
    budget = planned*(1 if first.full else 8)
    counts = denominators(t.label for w in windows for t in w.samples)
    main = vector(None,params)
    aux = torch.zeros_like(main)
    value = vector(None,cp)
    scalars = dict(main=0.,critic=0.,aux=0.)
    missing = 0
    for w in windows:
        for i in range(len(w.samples)):
            row = losses(w,i,critic,counts)
            if inspect:
                inspect(w,i,row,counts)
            main -= vector(row["main"],params,True)/budget
            aux -= vector(row["aux"],params)
            value += vector(row["critic"],cp)/budget
            for k in scalars:
                if row[k] is not None:
                    scalars[k] += row[k].item()/(1 if k=="aux" else budget)
            missing += int(row["aux"] is None)
            del row
    direction,stats = combine(main,aux,enabled)
    check(torch.isfinite(value).all(),"critic gradient")
    return dict(actor_ascent=direction,performance_ascent=main,auxiliary_ascent=aux,
                critic_descent_gradient=value,loss=scalars,counts=counts.tolist(),
                skipped=missing,stats=stats,budget=budget,versions=[w.seal for w in windows])
