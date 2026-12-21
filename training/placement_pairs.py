"""REBUILD135. Finite schedules of disjoint joint redistributions. No training."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from functools import lru_cache
from hashlib import sha256
from itertools import combinations
from math import log
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np
import torch

from agents.deployment.hierarchy import NEED, ROW, TYPES
from training.agent_d_run import (advance, setup, sha, version, save_json, Environment, PERIODS)
from training.deployment_feedback import outcome
from training.placement_location import (ROOT as OLD, MODELS, TEST, match, packed, read, software, watchdog)

ROOT = OLD.parent/"REBUILD135"
PRIOR = "dddeb52caa2d1ea56401bfd8768ba18159e922546e9b7b319e35d7055bf16e46"
DEPTHS = (1,5,31)
PAIRS = list(combinations(range(32),2))


def unpack(s):
    return np.unpackbits(np.frombuffer(bytes.fromhex(s),np.uint8)).reshape(22,32)


def dictionary(codes,left,right):
    need = np.asarray([TYPES[c] for c in codes],dtype=int).reshape(-1,2)
    return need,need.sum(0)-right,np.asarray(left)


@lru_cache(4096)
def choices(codes,left,right):
    """Enumerate exclusive placements and separately count them by resource totals."""
    need,lo,hi = dictionary(codes,left,right)
    m = len(need)
    bits = ((np.arange(1<<m)[:,None] >> np.arange(m))&1).astype(np.uint8)
    use = bits @ need
    good = bits[((use>=lo)&(use<=hi)).all(1)]
    dp = {(0,0):1}
    for a,b in need.tolist():
        nxt = defaultdict(int,dp)
        for (x,y),count in dp.items():
            if x+a<=left[0] and y+b<=left[1]:
                nxt[x+a,y+b] += count
        dp = nxt
    ways = sum(n for (x,y),n in dp.items() if x>=lo[0] and y>=lo[1])
    assert len(good)==ways>0
    return good,ways


def pair_space(x,caps,u,v):
    both = x[:,u]+x[:,v]
    ids = np.flatnonzero(both==1)
    used = NEED[both==2].sum(0)
    key = (tuple(ROW[ids]),tuple(caps[u]-used),tuple(caps[v]-used))
    opts,n = choices(*key)
    return ids,opts,n


def log_probability(x,caps,u,v,y,scores):
    """Differentiable log probability under arbitrary finite position scores."""
    ids,opts,_ = pair_space(x,caps,u,v)
    assert np.array_equal(x[:,u]+x[:,v],y[:,u]+y[:,v])
    a = torch.as_tensor(opts,dtype=scores.dtype,device=scores.device)
    found = np.where((opts==y[ids,u]).all(1))[0]
    assert len(found)==1
    weights = a @ (scores[ids,u]-scores[ids,v])
    return weights.log_softmax(0)[int(found[0])]


def schedule(seed,rep):
    ring = np.random.default_rng([135,seed,rep]).permutation(32).tolist()
    out = []
    for _ in range(31):
        out.append([tuple(sorted((ring[j],ring[31-j]))) for j in range(16)])
        ring = [ring[0],ring[-1],*ring[1:-1]]
    assert sorted(sum(out,[]))==PAIRS
    assert all(sorted(i for pair in layer for i in pair)==list(range(32)) for layer in out)
    return out


def component(deltas):
    """Connected component of unchanged placement under one-stage moves in this pair."""
    patterns = set(int(w) for w in deltas.astype(np.int64) @ (1<<np.arange(deltas.shape[1])))
    visited = {0}
    todo = [0]
    while todo:
        w = todo.pop()
        for i in range(deltas.shape[1]):
            b = w^(1<<i)
            if b in patterns and b not in visited:
                visited.add(b)
                todo.append(b)
    return visited


def check(x,b,caps):
    assert np.isin(x,[0,1]).all() and x.any(1).all() and (x.T@NEED<=caps).all()
    assert np.array_equal(x.sum(1),b.sum(1))


def survey(b,caps):
    check(b,b,caps)
    blocked,records = [],[]
    for u,v in PAIRS:
        ids,opts,n = pair_space(b,caps,u,v)
        d = opts!=b[ids,u]
        same = np.where(~d.any(1))[0]
        assert len(same)==1
        single = d[d.sum(1)==1].any(0)
        possible = d.any(0)
        if n>1:
            comp = component(d)
            for j in np.where((d.sum(1)>1)&~(d&single).any(1))[0]:
                code = int(d[j].astype(np.int64) @ (1<<np.arange(len(ids))))
                if code not in comp:
                    blocked.append((u,v,int(j)))
            reachable = len(comp)
        else:
            reachable = 1
        records.append([n,reachable,ids[single].tolist(),ids[possible].tolist()])
    return records,blocked


def redirect(x,u,v,ids,choice):
    x[ids,u] = choice
    x[ids,v] = 1-choice


def generate(b,caps,seed,rep):
    x = b.copy()
    rng = np.random.default_rng([1351,seed,rep])
    trace,actions = [],{}
    lp = 0.
    for step,layer in enumerate(schedule(seed,rep),1):
        nums = []
        for u,v in layer:
            ids,opts,n = pair_space(x,caps,u,v)
            redirect(x,u,v,ids,opts[rng.integers(n)])
            nums.append(n)
            lp -= log(n)
        check(x,b,caps)
        trace.append(dict(x=packed(x),sizes=nums,lp=lp))
        if step in DEPTHS:
            actions[str(step)] = (x.copy(),lp)
    audit_path(b,caps,seed,rep,trace)
    return trace,actions


def audit_path(b,caps,seed,rep,trace):
    x = b
    total = 0.
    assert len(trace)==31
    for rec,layer in zip(trace,schedule(seed,rep)):
        y = unpack(rec["x"])
        check(y,b,caps)
        assert len(rec["sizes"])==16
        for (u,v),size in zip(layer,rec["sizes"]):
            assert np.array_equal(x[:,u]+x[:,v],y[:,u]+y[:,v])
            ids,opts,n = pair_space(x,caps,u,v)
            assert size==n and (opts==y[ids,u]).all(1).sum()==1
            total += log(1/n)
        assert abs(total-rec["lp"])<1e-8
        x = y


def example():
    """Nonuniform exact probabilities and gradient, including two independent pairs."""
    x = np.zeros((22,4),np.uint8)
    x[[0,1,3],0] = 1
    x[[10,9,1],1] = 1
    x[[7,6],2] = 1
    x[[13,12],3] = 1
    caps = np.array([[48,640],[48,640],[32,384],[32,384]])
    s = torch.linspace(-.8,1.2,88,dtype=torch.double).reshape(22,4).square_().requires_grad_()
    from itertools import product
    laws = []
    for u,v in [(0,1),(2,3)]:
        ids = np.where(x[:,u]!=x[:,v])[0]
        terms,observed = [],[]
        for bits in product((0,1),repeat=len(ids)):
            y = x.copy()
            redirect(y,u,v,ids,np.array(bits))
            if (y.T@NEED>caps).any():
                continue
            terms.append((s*torch.tensor(y)).sum())
            observed.append(log_probability(x,caps,u,v,y,s))
        truth = torch.stack(terms).log_softmax(0)
        lp = torch.stack(observed)
        assert len(lp)>1
        torch.testing.assert_close(lp,truth)
        torch.testing.assert_close(torch.autograd.grad(lp[0],s)[0],torch.autograd.grad(truth[0],s)[0])
        laws.append(lp.exp().detach())
    torch.testing.assert_close(torch.outer(*laws).sum(),s.new_tensor(1.))
    return list(map(len,laws))


def archive():
    files = sorted([*OLD.rglob("*.json"),*OLD.rglob("*.pt")])
    h = "".join(f"{p.relative_to(OLD).as_posix()} {sha(p)}\n" for p in files)
    assert sha256(h.encode()).hexdigest()==PRIOR
    base = sorted(sum([read(OLD/str(k)/"eval-base.json")["rows"] for k in MODELS],[]),
                  key=lambda r:r["seed"])
    zero = read(OLD/str(MODELS[0])/"eval-zero.json")["rows"]
    assert [r["seed"] for r in base]==TEST and [r["seed"] for r in zero]==[s for s in TEST for _ in range(4)]
    return base,zero

def run_chunk(dll,jobs,base,capacity):
    assert 1<=len(jobs)<=16
    todo,rows = [],[]
    with ExitStack() as stack:
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=len(jobs)))
        for idx,rep,tag,x,lp,old in jobs:
            seed,b = TEST[idx],base[idx]
            env = stack.enter_context(Environment(dll,seed,PERIODS,occupancy=True))
            obs,n = env.observe()
            frame = env.resources()
            stamp = sha256(frame.tobytes()).hexdigest()
            assert n==0 and stamp==b["steps"][0]["exogenous"]
            caps = frame[32:96].reshape(2,32).T.astype(int)
            assert np.array_equal(capacity.setdefault(seed,caps),caps)
            check(x,unpack(b["base"]),caps)
            act = SimpleNamespace(action=x,logp=lp)
            job = pool.submit(advance,env,act,0,(0,0.))
            todo.append((seed,b,rep,tag,job,stamp,old))
        for seed,b,rep,tag,job,stamp,old in todo:
            logs = [dict(job.result(),exogenous=stamp)]
            z = outcome(logs,1)
            r = dict(seed=seed,steps=logs,status=z.status,f=z.failure,pending=z.pending,
                     n=z.arrivals,area=z.area,delay=z.delay,base=b["base"],rep=rep,tag=tag)
            assert z.failure is not None
            match([b],[r])
            if old is not None:
                assert all(old[k]==v for k,v in r.items() if k!="tag")
            rows.append(r)
    return rows


def main():
    if not __debug__ or (ROOT/"manifest.json").exists():
        raise RuntimeError("require fresh output and assertions")
    start = monotonic()
    guard = watchdog(1500)
    ROOT.mkdir(exist_ok=True,parents=True)
    dll = setup()
    base,zero = archive()
    meta = dict(sha=version(),entry=sha(Path(__file__)),prior=PRIOR,software=software(),small=example(),
                calls=0,done=False,progress=[])
    capacity = {}

    def record(tag):
        size = sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file())
        assert size<490_000_000 and meta["calls"]<=550
        t = monotonic()-start
        line = [tag,meta["calls"],round(t,2),size]
        meta["progress"].append(line)
        meta.update(size=size,seconds=t)
        save_json(ROOT/"manifest.json",meta)
        print(*line,flush=True)

    def execute(tag,jobs):
        rows = []
        for j in range(0,len(jobs),16):
            part = jobs[j:j+16]
            assert meta["calls"]+len(part)<=550
            rows += run_chunk(dll,part,base,capacity)
            meta["calls"] += len(part)
            save_json(ROOT/f"{tag}.json",rows)
            record(tag)
        return rows

    def replay(i,r,tag):
        s = r["steps"][0]
        return i,r["rep"],tag,unpack(s["packed"]),s["lp"],r

    try:
        record("start")
        jobs = [replay(i,r,"base") for i,r in enumerate(base)]
        jobs += [replay(i,zero[i*4],"zero") for i in range(4)]
        execute("checks",jobs)
        plans = {str(j):[] for j in DEPTHS}
        plans["blocked"] = []
        for i,seed in enumerate(TEST):
            b = unpack(base[i]["base"])
            caps = capacity[seed]
            records,blocks = survey(b,caps)
            obj = dict(seed=seed,caps=caps.tolist(),base=packed(b),survey=records,
                       blocked=len(blocks),draws=[],traces=[])
            if blocks:
                rng = np.random.default_rng([1352,seed])
                for rep,j in enumerate(rng.choice(len(blocks),min(4,len(blocks)),replace=False)):
                    u,v,k = blocks[j]
                    ids,opts,_ = pair_space(b,caps,u,v)
                    y = b.copy()
                    redirect(y,u,v,ids,opts[k])
                    check(y,b,caps)
                    obj["draws"].append(blocks[j])
                    plans["blocked"].append((i,rep,"blocked",y,-log(len(blocks)-rep),None))
            for rep in range(4):
                trace,actions = generate(b,caps,seed,rep)
                obj["traces"].append(trace)
                for tag,(x,lp) in actions.items():
                    plans[tag].append((i,rep,tag,x,lp,None))
            save_json(ROOT/f"space-{seed}.json",obj)
            if (i+1)%8==0:
                record(f"space-{i+1}")
        for tag,jobs in plans.items():
            execute(tag,jobs)
        assert meta["calls"]==420+len(plans["blocked"])
        meta["done"] = True
        record("done")
    finally:
        guard.cancel()
