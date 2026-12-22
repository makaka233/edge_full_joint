"""REBUILD144. One categorical policy over legal local assignments, one final layout."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from training import placement_acceptance as last
from training.placement_acceptance import (old,q,joint,prev,layout_digest,save,check,packed,SEEDS,
                                           STEPS,ORDER,count_draws,Equal,compare)
from training.placement_pairs import pair_space,unpack,NEED

ROOT = old.ROOT.parent/"REBUILD144"
PRIOR = "c16ca687e41f18a9edfeb56f379e9fd1b33fd22a5dee30fcba994762a117239e"
TRAIN = list(range(144790001,144790385))
DEV = list(range(144791001,144791017))
TEST = list(range(144792001,144792129))
ARMS = [f"{m}-{a}" for m in SEEDS for a in ("equal","learned")]
DIM = 32
RADIUS = .25


def archive():
    last.archive()
    assert prev.read(last.ROOT/"manifest.json")["digest"]==PRIOR==old.digest(last.ROOT)
    assert len(set(TRAIN+DEV+TEST))==528
    assert not set(TRAIN+DEV+TEST)&set(last.TRAIN+last.DEV+last.TEST)


def limits(meta):
    assert meta["calls"]<=9000 and meta["forwards"]+meta["cached_scores"]<=12000000 and meta["updates"]<=384


def locations(x,caps,pair):
    """Original assignment at index zero, then every other legal joint assignment."""
    a,b = pair
    ix,opts,n = pair_space(x,caps,a,b)
    current = x[ix,a]
    other = opts[(opts!=current).any(1)]
    assert n==1+len(other)
    values = np.repeat(x[None],n,axis=0)
    values[1:,ix,a] = other
    values[1:,ix,b] = 1-other
    return values


def quantities(x,caps,a):
    present = x[:,a].astype(bool)
    room = caps[a]-x[:,a]@NEED
    ids = np.flatnonzero(np.where(present,x.sum(1)>1,(NEED<=room).all(1)))
    values = np.repeat(x[None],1+len(ids),axis=0)
    values[1+np.arange(len(ids)),ids,a] ^= 1
    return values


def options(x,caps,where):
    y = quantities(x,caps,where) if np.isscalar(where) else locations(x,caps,where)
    assert np.array_equal(y[0],x) and np.all(y<=1)
    assert y.any(2).all() and (y.transpose(0,2,1)@NEED<=caps).all()
    return y


@torch.no_grad()
def encode(scorer,graphs,cpu,work,meta):
    """The GAT trunk and its old score stay fixed. Score all layouts in a batch."""
    meta["forwards"] += len(graphs)
    limits(meta)
    outputs = []
    for j in range(0,len(graphs),128):
        x = torch.from_numpy(graphs[j:j+128].astype(bool))
        host = cpu[j:j+128]
        task = work[j:j+128]
        score,rate,load,shared,extra = scorer(x,host,task)
        assert not rate[~x].any()
        values = []
        for sl in (slice(32),slice(32,None)):
            s = load[:,sl]
            for v in (s,s.square(),s**3,shared[:,sl],extra[:,sl]):
                values.extend((v.sum(1),v.amax(1)))
        counts = x.sum(2).float()
        peak = rate.amax(2)
        pressure = (rate*task[:,:,:1]/host[:,None,:]).amax(2)
        values.extend([counts.sum(1),*[ (counts==i).float().sum(1) for i in range(1,6)],
                       peak.sum(1)/15,peak.amax(1)/15,pressure.sum(1),pressure.amax(1)])
        outputs.append(torch.stack([score,*values],1).double().numpy())
    out = np.concatenate(outputs)
    assert out.shape==(len(graphs),31) and np.isfinite(out).all()
    return out


def probabilities(logits,starts):
    sizes = np.diff(np.r_[starts,len(logits)])
    centered = logits-np.repeat(np.maximum.reduceat(logits,starts),sizes)
    exp = np.exp(centered)
    p = exp/np.repeat(np.add.reduceat(exp,starts),sizes)
    assert (p>0).all() and abs(np.add.reduceat(p,starts)-1).max()<1e-12
    return p


def policy_input(encoded,starts,quantity):
    sizes = np.diff(np.r_[starts,len(encoded)])
    best = np.repeat(np.maximum.reduceat(encoded[:,0],starts),sizes)
    base = 12*np.tanh((encoded[:,0]-best)/12)
    phi = encoded[:,1:]-np.repeat(encoded[starts,1:],sizes,axis=0)
    changed = np.ones(len(base))
    changed[starts] = 0.
    return base,np.column_stack((phi,changed*quantity,changed*(not quantity)))


def choose(p,starts,coins):
    ends = np.r_[starts[1:],len(p)]
    picked = []
    for a,b,u in zip(starts,ends,coins,strict=True):
        cdf = p[a:b].cumsum()
        j = np.searchsorted(cdf/cdf[-1],u,side="right")
        assert 0<=j<b-a
        picked.append(a+j)
    return np.asarray(picked)


def generate(weights,scorer,cases,reps,meta,record=False):
    cpu,work = joint.inputs(cases)
    plans = [(joint.draws(c.info["seed"],r),count_draws(c.info["seed"],r))
             for c,r in zip(cases,reps,strict=True)]
    x = [c.base.copy() for c in cases]
    traces = [dict(rep=r,steps=[],lp=0.,layers=[]) for r in reps]
    tape = []
    for kind,k in ORDER:
        quantity = kind=="count"
        blocks,ids,coins = [],[],[]
        for i,(c,plan) in enumerate(zip(cases,plans)):
            order,u = plan[int(quantity)]
            y = options(x[i],c.caps,order[k])
            traces[i]["steps"].append([0,[1.]])
            if len(y)>1:
                blocks.append(y)
                ids.append(i)
                coins.append(u[k,0])
        if blocks:
            sizes = np.array(list(map(len,blocks)))
            starts = sizes.cumsum()-sizes
            index = np.repeat(ids,sizes)
            graphs = np.concatenate(blocks)
            enc = encode(scorer,graphs,cpu[index],work[index],meta)
            base,phi = policy_input(enc,starts,quantity)
            p = probabilities(base+phi@weights,starts)
            picked = choose(p,starts,coins)
            for i,a,n,v in zip(ids,starts,sizes,picked):
                traces[i]["steps"][-1] = [int(v-a),p[a:a+n].tolist()]
                traces[i]["lp"] += float(np.log(p[v]))
                x[i] = graphs[v].copy()
            if record:
                tape.append((np.array(ids),sizes,base,phi,picked-starts,p))
        if not quantity and k%16==15:
            for v,t in zip(x,traces):
                t["layers"].append(packed(v))
    for c,v,t in zip(cases,x,traces):
        check(v,v,c.caps)
        assert np.isfinite(t["lp"]) and t["lp"]<=0 and t["layers"][-1]==packed(v)
    return x,traces,tape


def flatten(tape):
    ids,sizes,base,phi,offset,p = (np.concatenate(v) for v in zip(*tape))
    starts = sizes.cumsum()-sizes
    return ids,starts,base,phi,starts+offset,p


def direction(phi,starts,p,selected,ids,adv):
    """Analytic score gradient and conditional Fisher of the linear readout."""
    sizes = np.diff(np.r_[starts,len(p)])
    means = np.add.reduceat(phi*p[:,None],starts,axis=0)
    centered = phi-np.repeat(means,sizes,axis=0)
    g = centered[selected].T@adv[ids]/len(adv)
    fisher = centered.T@(centered*p[:,None])/len(adv)
    return g,np.linalg.solve(fisher+.05*np.eye(len(g)),g)


def trust_step(starts,p,logit_delta,n):
    # KL(old || new) summed over conditional actions, averaged over trajectories.
    # This uses the exact exponential-family ratio; no new graph encodings.
    scale = 1.
    for _ in range(48):
        delta = scale*logit_delta
        if abs(delta).max()<100:
            norm = np.add.reduceat(p*np.exp(delta),starts)
            kl = (np.log(norm).sum()-p@delta)/n
            assert kl>=-1e-10 and np.isfinite(kl)
            if kl<=RADIUS:
                return scale,max(0.,kl)
        scale *= .5
    raise ArithmeticError("KL bound unsatisfied")


def update(weights,tape,rows,meta):
    ids,starts,base,phi,selected,p = flatten(tape)
    logits = base+phi@weights
    np.testing.assert_allclose(probabilities(logits,starts),p,rtol=1e-11,atol=1e-14)
    reward = np.array([joint.reward(r) for r in rows])
    adv = (reward-reward.reshape(-1,4).mean(1).repeat(4))*4/3
    g,d = direction(phi,starts,p,selected,ids,adv)
    step = 8*d
    factor,kl = trust_step(starts,p,phi@step,len(reward))
    candidate = weights+step*factor
    new_p = probabilities(base+phi@candidate,starts)
    exact = (p@np.log(p/new_p))/len(reward)
    assert abs(kl-exact)<1e-9 and exact<=RADIUS+1e-10
    if np.linalg.norm(g)>0:
        assert meta["updates"]<384
        weights[:] = candidate
        meta["updates"] += 1
    return dict(reward=float(reward.mean()),adv=float(np.abs(adv).mean()),
                grad=float(np.linalg.norm(g)),scale=factor,kl=float(kl),weights=weights.tolist())

def verify(pool,dll,actors,scorers,meta):
    q.replay(pool,dll,actors,{f"{m}-warm":s for m,s in scorers.items()},meta)
    records = prev.read(last.ROOT/"replay.json")
    jobs = []
    for v in records:
        for key in ("base","after"):
            r = v[key]
            x = unpack(r["steps"][0]["packed"])
            c = joint.NS(info=v["info"],base=unpack(r["base"]),caps=np.asarray(v["info"]["caps"]))
            jobs.append((c,r,old.submit(pool,dll,c,x,meta)))
    for c,r,h in jobs:
        assert joint.result(c,h)[0]==r
    assert len(jobs)==14
    meta["reproduced_failures"] = True


def sources(dll,actors,equal,seeds,meta):
    cases = {a:[joint.prepare(dll,net,s,meta) for s in seeds]
             for a,net in (("equal",equal),("learned",actors))}
    assert [c.info for c in cases["equal"]]==[c.info for c in cases["learned"]]
    return cases


def training(pool,dll,cases,models,scorers,meta,k):
    pending = {}
    for name,weights in models.items():
        m,origin = name.split("-")
        batch = [c for c in cases[origin] for _ in range(4)]
        ends,tr,tape = generate(weights,scorers[int(m)],batch,[0,1,2,3]*4,meta,True)
        jobs = [old.submit(pool,dll,c,x,meta) for c,x in zip(batch,ends)]
        pending[name] = batch,tr,tape,jobs
    runs,obs = {},[]
    for name,(batch,tr,tape,jobs) in pending.items():
        rows,counts = zip(*(joint.result(c,h) for c,h in zip(batch,jobs)))
        for rep in (1,2,3):
            prev.match(rows[::4],rows[rep::4])
        if runs:
            compare(runs[ARMS[0]]["rows"],rows)
        assert all(t["layers"][-1]==r["steps"][0]["packed"] for t,r in zip(tr,rows))
        log = update(models[name],tape,rows,meta)
        runs[name] = dict(rows=rows,paths=tr,learning=log)
        obs.extend(counts)
    q.save_counts(ROOT/f"train/{k:03}.npz",obs)
    save(ROOT/f"train/{k:03}.json",dict(inputs=[c.info for c in cases["equal"]],runs=runs))


def evaluate(pool,dll,cases,reps,models,props,scorers,meta,path,probes=None):
    pending,actions,traces = {},{},{}
    for name,weights in models.items():
        m,origin,*rest = name.split("-")
        m = int(m)
        source = cases[origin]
        if rest and rest[0] in ("140","142"):
            cost = q.counter()
            if rest[0]=="140":
                ends,paths = q.fixed(scorers[m],source,reps,cost)
            else:
                ends,paths,_ = old.generate(props[m],scorers[m],source,reps,cost)
            meta["forwards"] += cost["forwards"]
            limits(meta)
        else:
            ends,paths,tape = generate(weights,scorers[m],source,reps,meta,probes is not None)
            if probes is not None:
                probes[name].extend(tape)
        traces[name] = paths
        actions[name] = []
        for c,x in zip(source,ends,strict=True):
            key = (c.info["seed"],packed(x))
            if key not in pending:
                pending[key] = c,old.submit(pool,dll,c,x,meta)
            actions[name].append((key,packed(c.base)))
    results = {key:joint.result(c,h) for key,(c,h) in pending.items()}
    rows,ref = {},{}
    for name,keys in actions.items():
        rows[name] = []
        for key,base in keys:
            r = dict(results[key][0],base=base)
            assert r["steps"][0]["packed"]==key[1] and r["seed"]==key[0]
            compare([ref.setdefault(key[0],r)],[r])
            rows[name].append(r)
    q.save_counts(path.with_suffix(".npz"),[o for _,o in results.values()])
    save(path.with_suffix(".json"),dict(inputs=[c.info for c in cases["equal"]],reps=reps,
         rows=rows,paths=traces,unique=list(results)))


def develop(pool,dll,dev,models,scorers,meta,k,probes):
    for j in (0,8):
        cases = {a:[c for c in cs[j:j+8] for _ in range(2)] for a,cs in dev.items()}
        evaluate(pool,dll,cases,[4,5]*8,models,None,scorers,meta,ROOT/f"dev/{k:03}-{j}",
                 None if k else probes)
    for name,weights in models.items():
        if not k:
            _,starts,base,phi,picked,p = flatten(probes[name])
            np.testing.assert_allclose(probabilities(base,starts),p,atol=1e-14,rtol=1e-12)
            np.savez_compressed(ROOT/f"dev/{name}.npz",starts=starts,base=base,phi=phi)
            probes[name] = starts,base,phi
        starts,base,phi = probes[name]
        p = probabilities(base+phi@weights,starts)
        # Cached GAT features: only a linear projection, no extra graph encoding.
        meta["cached_scores"] += len(p)
        file = ROOT/f"models/{name}-{k:03}.npz"
        np.savez_compressed(file,weights=weights,p=p)
        meta["files"][file.name] = prev.sha(file)


def evaluate_final(pool,dll,actors,equal,models,props,scorers,meta,progress):
    jobs = {}
    for name,w in models.items():
        with np.load(ROOT/f"models/{name}-096.npz") as saved:
            np.testing.assert_array_equal(saved["weights"],w)
            jobs[name] = saved["weights"].copy()
        jobs[name+"-init"] = np.zeros(DIM)
    prior = sources(dll,actors,equal,[142792072,142792114],meta)
    evaluate(pool,dll,prior,[2,2],jobs,props,scorers,meta,ROOT/"old")
    progress("old")
    for m in SEEDS:
        jobs[f"{m}-learned-140"] = None
        jobs[f"{m}-equal-142"] = None
    for j in range(0,len(TEST),8):
        cases = sources(dll,actors,equal,TEST[j:j+8],meta)
        evaluate(pool,dll,cases,[4]*8,jobs,props,scorers,meta,ROOT/f"test/{j:03}")
        progress(f"test-{j+8}")


def main(args):
    if not __debug__ or args!=["run"]:
        raise ValueError("use rebuild144 run with assertions")
    start = monotonic()
    guard = prev.watchdog(12600)
    for sub in ("train","dev","test","models"):
        (ROOT/sub).mkdir()
    archive()
    sim = prev.Simulation(prev.setup())
    dll = prev.configure()
    actors = {s:prev.restore(sim,prev.AROOT/str(s)/"A/policy-096.pt").agent.actor for s in prev.MODELS}
    equal = {s:Equal() for s in prev.MODELS}
    torch.set_default_dtype(torch.float32)
    cat,routes = joint.read_catalog(dll),joint.read_routes(dll)
    scorers = {m:joint.restore(cat,routes,m,"flow").requires_grad_(False) for m in SEEDS}
    props = {m:last.restore(m,"flow") for m in SEEDS}
    models = {a:np.zeros(DIM) for a in ARMS}
    frozen = {str(m):layout_digest(scorers[m]) for m in SEEDS}
    meta = dict(sha=prev.version(),source=prev.sha(Path(__file__)),engine=prev.sha(prev.LIB),
                parent=prev.sha(Path(last.__file__)),prior=PRIOR,software=prev.software(),
                frozen=frozen,files={},cached_scores=0,progress=[],done=False,**q.counter())

    def progress(label):
        meta.update(seconds=monotonic()-start,
                    size=sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file()))
        assert meta["seconds"]<12600 and meta["size"]<1_490_000_000
        limits(meta)
        assert frozen=={str(m):layout_digest(scorers[m]) for m in SEEDS}
        line = [label,meta["calls"],meta["updates"],meta["forwards"]+meta["cached_scores"],
                round(meta["seconds"],2)]
        meta["progress"].append(line)
        save(ROOT/"manifest.json",meta)
        print(*line,flush=True)

    progress("start")
    with ThreadPoolExecutor(max_workers=15) as pool:
        verify(pool,dll,actors,scorers,meta)
        progress("verified")
        dev = sources(dll,actors,equal,DEV,meta)
        probes = {a:[] for a in ARMS}
        develop(pool,dll,dev,models,scorers,meta,0,probes)
        progress("dev-0")
        for k in range(1,97):
            cases = sources(dll,actors,equal,TRAIN[4*(k-1):4*k],meta)
            training(pool,dll,cases,models,scorers,meta,k)
            progress(f"train-{k:03}")
            if k in STEPS:
                develop(pool,dll,dev,models,scorers,meta,k,probes)
                progress(f"dev-{k}")
        evaluate_final(pool,dll,actors,equal,models,props,scorers,meta,progress)
    meta["done"] = True
    meta["digest"] = old.digest(ROOT)
    progress("done")
    guard.cancel()
