"""REBUILD145. Paired frozen and extended readouts, empirical deployment headroom."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from training import placement_direct as direct
from training.placement_direct import (SEEDS, ORDER, check, packed, joint, prev, q,
                                       save, compare, layout_digest, count_draws)

ROOT = direct.ROOT.parent/"REBUILD145"
PRIOR = "52fa59ade5d007afda2bdbda4340093707ce16c392fc52cbf4aa46aebfabaaba"
TRAIN = list(range(145790001,145790193))
TEST = list(range(145792001,145792065))
PROJECT = np.random.default_rng(145).normal(size=(32,64))/np.sqrt(32)
ARMS = [f"{m}-{method}" for m in SEEDS for method in ("linear","expanded")]


def limits(meta):
    assert (meta["calls"]<=7200 and meta["updates"]<=192 and
            meta["forwards"]<=9_000_000 and meta["cached_scores"]==0)


def archive():
    direct.archive()
    m = prev.read(direct.ROOT/"manifest.json")
    assert m["done"] and m["digest"]==PRIOR==direct.old.digest(direct.ROOT)
    assert m["source"]==prev.sha(Path(direct.__file__)) and m["engine"]==prev.sha(prev.LIB)
    assert len(set(TRAIN+TEST))==256 and not set(TRAIN+TEST)&set(direct.TRAIN+direct.TEST+direct.DEV)
    return m


def extended(phi):
    return np.column_stack((phi,np.tanh(phi@PROJECT)))


def weights(m,step=96,origin="learned"):
    with np.load(direct.ROOT/f"models/{m}-{origin}-{step:03}.npz") as f:
        return f["weights"].copy()


def sample(net,cases,reps,w,mode,meta,record=False):
    # Keep the exact 144 generator for unmodified policies.
    if mode=="linear":
        result = direct.generate(w,net,cases,reps,meta,record)
        limits(meta)
        return result
    assert mode in ("expanded","uniform","features")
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
            y = direct.options(x[i],c.caps,order[k])
            traces[i]["steps"].append([0,[1.]])
            if len(y)>1:
                blocks.append(y)
                ids.append(i)
                coins.append(u[k,0])
        if blocks:
            sizes = np.array(list(map(len,blocks)))
            starts = sizes.cumsum()-sizes
            graphs = np.concatenate(blocks)
            if mode=="uniform":
                assert not record
                logits = np.zeros(len(graphs))
            else:
                index = np.repeat(ids,sizes)
                assert meta["forwards"]+len(graphs)<=9_000_000
                enc = direct.encode(net,graphs,cpu[index],work[index],meta)
                base,phi = direct.policy_input(enc,starts,quantity)
                if mode=="expanded":
                    phi = extended(phi)
                else:
                    base = np.zeros_like(base)
                logits = base+phi@w
            p = direct.probabilities(logits,starts)
            chosen = direct.choose(p,starts,coins)
            for i,a,n,v in zip(ids,starts,sizes,chosen):
                traces[i]["steps"][-1] = [int(v-a),p[a:a+n].tolist()]
                traces[i]["lp"] += float(np.log(p[v]))
                x[i] = graphs[v].copy()
            if record:
                tape.append((np.asarray(ids),sizes,base,phi,chosen-starts,p))
        if not quantity and k%16==15:
            for v,t in zip(x,traces):
                t["layers"].append(packed(v))
    for c,v,t in zip(cases,x,traces):
        check(v,v,c.caps)
        assert np.isfinite(t["lp"]) and t["layers"][-1]==packed(v)
    return x,traces,tape


def gradients(tape,rows):
    ids,starts,_,phi,selected,p = direct.flatten(tape)
    r = np.asarray([joint.reward(row) for row in rows]).reshape(-1,4)
    adv = ((r-r.mean(1,keepdims=True))*4/3).ravel()
    means = np.add.reduceat(phi*p[:,None],starts,axis=0)
    per = np.zeros((len(rows),phi.shape[1]))
    np.add.at(per,ids,(phi[selected]-means)*adv[ids,None])
    return per.reshape(len(r),4,-1).mean(1)


def submit(pool,dll,c,x,meta):
    assert meta["calls"]<7200
    return q.queue(pool,dll,c,x,meta)


def measured(c,h,refs):
    r,o = joint.result(c,h)
    assert r["seed"]==c.info["seed"] and r["steps"][0]["exogenous"]==c.info["stamp"]
    report = r["steps"][0]["report"]
    assert report["completed"]+r["pending"]==report["arrived"]==r["n"]
    assert r["f"] or report["time"]==7200
    compare([refs.setdefault(r["seed"],r)],[r])
    return r,o


def reproduce(pool,dll,actors,nets,meta):
    original = prev.read(direct.ROOT/"test/000.json")
    batch = [joint.prepare(dll,actors,s,meta) for s in direct.TEST[:8]]
    assert [c.info for c in batch]==original["inputs"]
    refs,proof = {},{}
    for m in SEEDS:
        tag = f"{m}-learned"
        w = np.r_[weights(m),np.zeros(64)]
        xs,trs,_ = sample(nets[m],batch,[4]*8,w,"expanded",meta)
        for t,ref in zip(trs,original["paths"][tag],strict=True):
            assert t["layers"]==ref["layers"] and abs(t["lp"]-ref["lp"])<1e-9
            for (a,p),(b,law) in zip(t["steps"],ref["steps"],strict=True):
                assert a==b
                np.testing.assert_allclose(p,law,rtol=1e-10,atol=1e-12)
        jobs = [submit(pool,dll,c,x,meta) for c,x in zip(batch,xs)]
        proof[tag] = [measured(c,h,refs)[0] for c,h in zip(batch,jobs)]
        assert proof[tag]==original["rows"][tag]
    save(ROOT/"replay.json",proof)
    meta["reproduced"] = True


def train(pool,dll,actors,nets,models,meta,k):
    cases = [joint.prepare(dll,actors,s,meta) for s in TRAIN[4*k:4*k+4]]
    batch = [c for c in cases for _ in range(4)]
    pending = {}
    for name,w in models.items():
        m,mode = name.split("-")
        ends,tr,tape = sample(nets[int(m)],batch,[0,1,2,3]*4,w,mode,meta,True)
        jobs = [submit(pool,dll,c,x,meta) for c,x in zip(batch,ends)]
        pending[name] = tr,tape,jobs
        if not k and mode=="expanded":
            assert [p["layers"] for p in tr]==[p["layers"] for p in pending[m+"-linear"][0]]
    runs,obs,refs = {},[],{}
    for name,(tr,tape,jobs) in pending.items():
        rows,counts = zip(*(measured(c,h,refs) for c,h in zip(batch,jobs)))
        assert all(t["layers"][-1]==r["steps"][0]["packed"] for t,r in zip(tr,rows))
        g = gradients(tape,rows)
        assert meta["updates"]<192
        log = direct.update(models[name],tape,rows,meta)
        np.testing.assert_allclose(log["grad"],np.linalg.norm(g.mean(0)),rtol=1e-9,atol=1e-12)
        runs[name] = dict(rows=rows,paths=tr,learning=log,gradients=g.tolist())
        obs.extend(counts)
    q.save_counts(ROOT/f"train/{k+97:03}.npz",obs)
    save(ROOT/f"train/{k+97:03}.json",dict(inputs=[c.info for c in cases],runs=runs))


def comparisons(models):
    for origin in ("equal","learned"):
        yield origin+"-base",origin,None,"base",None,1
        yield origin+"-uniform",origin,None,"uniform",None,1
    for m in SEEDS:
        for k in (0,16,48,72,96):
            n = {0:2,96:16}.get(k,1)
            yield f"{m}-s{k}","learned",m,"linear",weights(m,k),n
        yield f"{m}-features","learned",m,"features",weights(m),1
        yield f"{m}-equal0","equal",m,"linear",weights(m,0),1
        yield f"{m}-equal96","equal",m,"linear",weights(m),1
        yield f"{m}-own96","equal",m,"linear",weights(m,96,"equal"),1
        for mode in ("linear","expanded"):
            name = f"{m}-{mode}"
            yield name,"learned",m,mode,models[name],2


def evaluate(pool,dll,actors,equal,nets,models,meta,j):
    cases = direct.sources(dll,actors,equal,TEST[j:j+4],meta)
    pending,actions,paths = {},{},{}
    for name,origin,m,mode,w,n in comparisons(models):
        batch = [c for c in cases[origin] for _ in range(n)]
        if mode=="base":
            xs = [c.base for c in batch]
        else:
            reps = list(range(4,4+n))*4
            xs,paths[name],_ = sample(nets.get(m),batch,reps,w,mode,meta)
        actions[name] = []
        for c,x in zip(batch,xs,strict=True):
            key = (c.info["seed"],packed(x))
            if key not in pending:
                pending[key] = c,submit(pool,dll,c,x,meta)
            actions[name].append((key,packed(c.base)))
    refs = {}
    results = {key:measured(c,h,refs) for key,(c,h) in pending.items()}
    rows = {name:[dict(results[key][0],base=base) for key,base in seq]
            for name,seq in actions.items()}
    q.save_counts(ROOT/f"test/{j:03}.npz",[v[1] for v in results.values()])
    save(ROOT/f"test/{j:03}.json",dict(inputs=[c.info for c in cases["learned"]],
                                      rows=rows,paths=paths,unique=list(results)))


def main(args):
    if not __debug__ or args!=["run"]:
        raise ValueError("use rebuild145 run with assertions")
    start = monotonic()
    guard = prev.watchdog(8100)
    for sub in ("train","test","models"):
        (ROOT/sub).mkdir()
    prior = archive()
    sim = prev.Simulation(prev.setup())
    dll = prev.configure()
    actors = {s:prev.restore(sim,prev.AROOT/str(s)/"A/policy-096.pt").agent.actor for s in prev.MODELS}
    equal = {s:direct.Equal() for s in prev.MODELS}
    torch.set_default_dtype(torch.float32)
    cat,routes = joint.read_catalog(dll),joint.read_routes(dll)
    nets = {m:joint.restore(cat,routes,m,"flow").requires_grad_(False) for m in SEEDS}
    frozen = {str(m):layout_digest(nets[m]) for m in SEEDS}
    assert prior["frozen"]==frozen
    models = {a:np.pad(weights(int(a.split("-")[0])),(0,64 if a.endswith("expanded") else 0))
              for a in ARMS}
    meta = dict(sha=prev.version(),source=prev.sha(Path(__file__)),engine=prev.sha(prev.LIB),
                parent=prior["source"],prior=PRIOR,software=prev.software(),frozen=frozen,
                files={},cached_scores=0,progress=[],done=False,**q.counter())

    def progress(label):
        meta.update(seconds=monotonic()-start,
                    size=sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file()))
        assert meta["seconds"]<8100 and meta["size"]<1_180_000_000
        limits(meta)
        assert frozen=={str(m):layout_digest(nets[m]) for m in SEEDS}
        line = [label,meta["calls"],meta["updates"],meta["forwards"],round(meta["seconds"],2)]
        meta["progress"].append(line)
        save(ROOT/"manifest.json",meta)
        print(*line,flush=True)

    progress("start")
    with ThreadPoolExecutor(max_workers=15) as pool:
        reproduce(pool,dll,actors,nets,meta)
        progress("verified")
        for k in range(48):
            train(pool,dll,actors,nets,models,meta,k)
            progress(f"train-{k+97}")
        for name,w in models.items():
            file = ROOT/f"models/{name}.npz"
            np.savez_compressed(file,weights=w)
            meta["files"][name] = prev.sha(file)
            with np.load(file) as saved:
                np.testing.assert_array_equal(saved["weights"],w)
                models[name] = saved["weights"].copy()
        for j in range(0,len(TEST),4):
            evaluate(pool,dll,actors,equal,nets,models,meta,j)
            progress(f"test-{j+4}")
    meta["digest"] = direct.old.digest(ROOT)
    meta["done"] = True
    progress("done")
    guard.cancel()
