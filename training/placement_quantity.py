"""REBUILD141. Interleaved replica count and location decisions, first period only."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from agents.deployment.hierarchy import NEED
from training import placement_joint as joint
from training.placement_joint import prev, save, check, packed, unpack, layout_digest
from training.placement_convergence import Equal

ROOT = joint.ROOT.parent/"REBUILD141"
PRIOR = "c4e1c7a4b1fc013dd801fe971422dc886d7c24c3cc0000a8b879b8e2de947f22"
TRAIN = list(range(141790001,141790769))
DEV = list(range(141791001,141791017))
TEST = list(range(141792001,141792129))
STEPS = (0,4,8,16,32,48,72,96)
SEEDS = (12401,12402)
ARMS = [f"{m}-{a}" for m in SEEDS for a in ("cold","warm")]
# Count proposals visit each node exactly once. Each position step still
# has the same dedicated random numbers used by the fixed-count control.
ORDER = []
for k in range(80):
    ORDER.append(("position",k))
    if k%5 in (0,3):
        ORDER.append(("count",2*(k//5)+int(k%5==3)))


def counter():
    return dict(updates=0,forwards=0,calls=0)


def account(meta,local):
    for k in ("updates","forwards","calls"):
        meta[k] += local[k]
    assert meta["updates"]<=384 and meta["forwards"]<=3_800_000 and meta["calls"]<=9600


def count_draws(seed,rep):
    rng = np.random.default_rng([141,seed,rep])
    return rng.permutation(32),rng.random((32,2))


def toggle(x,caps,node,q):
    """Draw uniformly among legal single-cell changes. A choice is never mandatory."""
    room = caps[node]-x[:,node]@NEED
    present = x[:,node].astype(bool)
    valid = np.where(present,x.sum(1)>1,(NEED<=room).all(1))
    options = np.flatnonzero(valid)
    n = len(options)
    if not n:
        return 1,x,0
    row = int(options[int(n*q)])
    y = x.copy()
    y[row,node] ^= 1
    check(y,y,caps)
    return n+1,y,(row+1)*(-1 if present[row] else 1)


@torch.no_grad()
def generate(net,cases,reps,meta,keep=False):
    cpu,work = joint.inputs(cases)
    plans = [(joint.draws(c.info["seed"],r),count_draws(c.info["seed"],r))
             for c,r in zip(cases,reps,strict=True)]
    x = [c.base.copy() for c in cases]
    traces = [dict(rep=r,steps=[],lp=0.,layers=[]) for r in reps]
    tape = []
    cost = counter()
    for kind,k in ORDER:
        selected,options,coins = [],[],[]
        for i,c in enumerate(cases):
            (pairs,u),(nodes,w) = plans[i]
            if kind=="position":
                n,y = joint.proposal(x[i],c.caps,pairs[k],u[k,0])
                marker,coin = 0,u[k,1]
            else:
                n,y,marker = toggle(x[i],c.caps,nodes[k],w[k,0])
                coin = w[k,1]
            traces[i]["steps"].append([n,marker])
            if n>1:
                selected.append(i)
                options.append([x[i],y])
                coins.append(coin)
        if selected:
            idx = torch.tensor(selected)
            pair = torch.from_numpy(np.asarray(options,dtype=bool))
            p = joint.conditional(net,(idx,pair,None,None),cpu,work,cost)
            a = torch.tensor(coins,dtype=torch.double)<p
            lp = joint.log_action(p,a)
            for j,i in enumerate(selected):
                item = traces[i]["steps"][-1]
                item.extend((float(p[j]),int(a[j])))
                traces[i]["lp"] += float(lp[j])-float(np.log(item[0]-1))
                x[i] = options[j][int(a[j])]
            if keep:
                tape.append((idx,pair,p,a))
        if kind=="position" and k%16==15:
            for v,t in zip(x,traces):
                t["layers"].append(packed(v))
    for c,v,t in zip(cases,x,traces):
        check(v,v,c.caps)
        assert np.isfinite(t["lp"]) and t["lp"]<=0 and t["layers"][-1]==packed(v)
    account(meta,cost)
    return x,traces,(tape,cpu,work)


def fixed(net,cases,reps,meta):
    cost = counter()
    ends,paths,_ = joint.generate(net,cases,reps,cost)
    account(meta,cost)
    return ends,paths


def archive():
    joint.check_archive()
    files = [f for f in joint.ROOT.rglob("*") if f.suffix in (".json",".pt",".npz")
             and f.name!="manifest.json"]
    assert prev.digest(joint.ROOT,files)==PRIOR==prev.read(joint.ROOT/"manifest.json")["digest"]
    assert len(set(TRAIN+DEV+TEST))==912


def queue(pool,dll,c,v,meta):
    check(v,v,c.caps)
    assert meta["calls"]<9600
    meta["calls"] += 1
    return pool.submit(prev.measure,dll,c.info,v,c.info["seed"])


def save_counts(path,counters):
    np.savez_compressed(path,**{k:np.stack([o[k] for o in counters]) for k in counters[0]})


def replay(pool,dll,actors,initial,meta):
    joint.verify(pool,dll,actors,{f"{s}-flow":initial[f"{s}-warm"] for s in SEEDS},meta)
    # Check same RNG, pair redistribution and round outputs as 140.
    cases = [joint.prepare(dll,actors,s,meta) for s in joint.TEST[:8]]
    for s in SEEDS:
        _,paths = fixed(initial[f"{s}-warm"],cases,[2]*8,meta)
        for c,path in zip(cases,paths):
            d = prev.read(joint.ROOT/f"test/{c.info['seed']}.json")
            assert c.info==d["info"] and packed(c.base)==d["rows"]["base"]["base"]
            assert path==d["paths"][f"{s}-flow"]
    meta["joint_replay"] = True


def block(pool,dll,cases,meta,models,opts,index):
    expanded = [c for c in cases for _ in range(2)]
    pending = []
    for name,net in models.items():
        ends,traces,cache = generate(net,expanded,[0,1]*8,meta,True)
        if index==1 and name.endswith("cold"):
            assert all(s[2]==.5 for tr in traces for s in tr["steps"] if len(s)>2)
        jobs = [queue(pool,dll,c,x,meta) for c,x in zip(expanded,ends)]
        pending.append((name,ends,traces,cache,jobs))
    last,values,counts = None,{},[]
    for name,ends,traces,cache,jobs in pending:
        rows,obs = zip(*(joint.result(c,h) for c,h in zip(expanded,jobs)))
        prev.match(rows[::2],rows[1::2])
        if last is not None:
            prev.match(last,rows)
        last = rows
        for tr,r in zip(traces,rows):
            assert tr["layers"][-1]==r["steps"][0]["packed"]
        cost = counter()
        learning = joint.update(models[name],opts[name],cost,cache,rows,obs,ends)
        account(meta,cost)
        values[name] = dict(paths=traces,rows=rows,learning=learning,updated=cost["updates"])
        counts.extend(obs)
    save_counts(ROOT/f"train/{index:03}.npz",counts)
    save(ROOT/f"train/{index:03}.json",dict(inputs=[c.info for c in cases],runs=values))

@torch.no_grad()
def probe(net,cache,meta):
    # Compare acceptance probabilities on exactly the same proposals over time.
    tape,cpu,work = cache
    result = []
    cost = counter()
    for step in tape:
        result.extend(joint.conditional(net,step,cpu,work,cost).tolist())
    account(meta,cost)
    return result


def evaluate(pool,dll,cases,reps,meta,jobs,path):
    from training.agent_d_run import compare
    pending,maps,traces = {},{},{}
    for name,source,mode,net in jobs:
        if mode=="base":
            ends = [c.base for c in source]
        elif mode=="fixed":
            ends,traces[name] = fixed(net,source,reps,meta)
        else:
            ends,traces[name],_ = generate(net,source,reps,meta)
        actions = []
        for c,x,r in zip(source,ends,reps,strict=True):
            k = (c.info["seed"],packed(x))
            if k not in pending:
                pending[k] = (c,queue(pool,dll,c,x,meta))
            actions.append(k)
        maps[name] = actions
    results = {k:joint.result(c,h) for k,(c,h) in pending.items()}
    rows = {}
    reference = {}
    for name,source,_,_ in jobs:
        rows[name] = []
        for c,k in zip(source,maps[name]):
            r = dict(results[k][0],base=packed(c.base))
            assert r["steps"][0]["packed"]==k[1] and r["seed"]==k[0]
            compare([reference.setdefault(k[0],r)],[r])
            rows[name].append(r)
    save_counts(path.with_suffix(".npz"),[v[1] for v in results.values()])
    save(path.with_suffix(".json"),dict(inputs=[c.info for c in cases],reps=reps,
         rows=rows,paths=traces,unique=list(results)))


def develop(pool,dll,dev,meta,models,cache,k):
    scores = {}
    for name,net in models.items():
        digest = layout_digest(net)
        file = ROOT/f"models/{name}-{k:03}.pt"
        torch.save(dict(state=net.state_dict(),digest=digest),file)
        scores[name] = dict(digest=digest,file=prev.sha(file),p=probe(net,cache,meta))
    save(ROOT/f"dev/probe-{k:03}.json",scores)
    for j in (0,8):
        cases = [c for c in dev[j:j+8] for _ in range(2)]
        jobs = [(name,cases,"joint",net) for name,net in models.items()]
        evaluate(pool,dll,cases,[2,3]*8,meta,jobs,ROOT/f"dev/{k:03}-{j}")
    if not k:
        assert all(p==.5 for item in (scores[f"{m}-cold"] for m in SEEDS) for p in item["p"])


def test(pool,dll,meta,actors,equal,models,initial,progress):
    for name,net in models.items():
        state = torch.load(ROOT/f"models/{name}-096.pt",map_location="cpu",weights_only=True)
        assert state["digest"]==layout_digest(net)
        net.load_state_dict(state["state"])
        assert layout_digest(net)==state["digest"]
    for start in range(0,len(TEST),8):
        group = TEST[start:start+8]
        cases = [joint.prepare(dll,equal,s,meta) for s in group]
        refs = [joint.prepare(dll,actors,s,meta) for s in group]
        assert all(c.info==d.info for c,d in zip(cases,refs))
        jobs = [("base",cases,"base",None),("prior",refs,"base",None),
                ("zero",cases,"joint",initial["12401-cold"])]
        for m in SEEDS:
            net = initial[f"{m}-warm"]
            jobs.extend([(f"{m}-prior",refs,"fixed",net),(f"{m}-transfer",cases,"joint",net),
                         (f"{m}-fixed",cases,"fixed",net)])
        for name,net in models.items():
            jobs.extend([(name,cases,"joint",net),(name+"-fixed",cases,"fixed",net)])
        assert len(jobs)==17
        evaluate(pool,dll,cases,[2]*8,meta,jobs,ROOT/f"test/{start:03}")
        progress(f"test-{start+8}")


def main(args):
    if not __debug__ or args!=["run"]:
        raise ValueError("use rebuild141 run with assertions")
    start = monotonic()
    guard = prev.watchdog(9000)
    for sub in ("train","dev","test","models"):
        (ROOT/sub).mkdir()
    archive()
    sim = prev.Simulation(prev.setup())
    dll = prev.configure()
    actors = {s:prev.restore(sim,prev.AROOT/str(s)/"A/policy-096.pt").agent.actor for s in prev.MODELS}
    equal = {s:Equal() for s in prev.MODELS}
    torch.set_default_dtype(torch.float32)
    cat,routes = joint.read_catalog(dll),joint.read_routes(dll)
    initial = {f"{s}-{a}":(joint.FlowNet(cat,routes,s) if a=="cold" else
                joint.restore(cat,routes,s,"flow")) for s in SEEDS for a in ("cold","warm")}
    models = {key:deepcopy(v).train() for key,v in initial.items()}
    opts = {s:torch.optim.Adam([
        dict(params=[net.entry],lr=.004),
        dict(params=[*net.edge.parameters(),*net.attn.parameters()],lr=.002),
        dict(params=net.share.parameters(),lr=.004),
        dict(params=net.head.parameters(),lr=.0075)]) for s,net in models.items()}
    meta = dict(sha=prev.version(),source=prev.sha(Path(__file__)),engine=prev.sha(prev.LIB),
                parent=prev.sha(Path(joint.__file__)),prior=PRIOR,software=prev.software(),
                reproduced=False,joint_replay=False,progress=[],done=False,**counter())

    def progress(label):
        meta.update(seconds=monotonic()-start,
                    size=sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file()))
        assert meta["seconds"]<9000 and meta["size"]<1_490_000_000
        account(meta,counter())
        line = [label,meta["calls"],meta["updates"],meta["forwards"],round(meta["seconds"],2)]
        meta["progress"].append(line)
        save(ROOT/"manifest.json",meta)
        print(*line,flush=True)

    progress("start")
    with ThreadPoolExecutor(max_workers=15) as pool:
        replay(pool,dll,actors,initial,meta)
        progress("verified")
        dev = [joint.prepare(dll,equal,s,meta) for s in DEV]
        _,paths,cache = generate(initial["12401-cold"],dev,[2]*len(dev),meta,True)
        save(ROOT/"dev/probes.json",dict(paths=paths,indices=[v[0].tolist() for v in cache[0]]))
        develop(pool,dll,dev,meta,models,cache,0)
        progress("dev-0")
        for start_id in range(0,len(TRAIN),8):
            k = 1+start_id//8
            cases = [joint.prepare(dll,equal,s,meta) for s in TRAIN[start_id:start_id+8]]
            block(pool,dll,cases,meta,models,opts,k)
            progress(f"train-{k:03}")
            if k in STEPS:
                develop(pool,dll,dev,meta,models,cache,k)
                progress(f"dev-{k}")
        test(pool,dll,meta,actors,equal,models,initial,progress)
    meta["done"] = True
    meta["digest"] = prev.digest(ROOT,[p for p in ROOT.rglob("*") if p.suffix in
                                       (".json",".npz",".pt") and p.name!="manifest.json"])
    progress("done")
    guard.cancel()
