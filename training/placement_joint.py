"""REBUILD140. Sequential joint placement from a fixed-count feasible layout."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from time import monotonic
from types import SimpleNamespace as NS

import numpy as np
import torch

from agents.deployment.hierarchy import decision
from training import placement_flow as old
from training.placement_flow import prev, save
from training.placement_flow_fit import (SEEDS, FlowNet, probability, batch, reward,
                                         read_catalog, read_routes, layout_digest, visible, tensors)
from training.placement_pairs import check, pair_space, redirect, schedule, packed, unpack

ROOT = old.ROOT.parent/"REBUILD140"
TRAIN = list(range(140790001,140790257))
TEST = list(range(140791001,140791193))
ARCHIVE = "ea0ded1d751290b7a7a56c0a4222215aa025131b8b6e48d130f511f3a56a062a"


def proposal(x,caps,pair,q):
    u,v = pair
    ids,opts,n = pair_space(x,caps,u,v)
    if n==1:
        assert np.array_equal(opts[0],x[ids,u])
        return n,x
    current, = np.flatnonzero((opts==x[ids,u]).all(1))
    k = int(q*(n-1))
    y = x.copy()
    redirect(y,u,v,ids,opts[k+int(k>=current)])
    check(y,x,caps)
    assert (x!=y).any()
    return n,y


def draws(seed,rep):
    pairs = sum(schedule(seed,rep)[:5],[])
    u = np.random.default_rng([140,seed,rep]).random((80,2))
    return pairs,u


def inputs(cases):
    cpu,work = [],[]
    for c in cases:
        node,w,link,clock = map(np.asarray,c.info["visible"])
        assert not (node[:,3:].any() or link.any() or clock.any())
        cpu.append(node[:,0]*30)
        work.append(w)
    return (
        torch.tensor(np.stack(cpu),dtype=torch.float32),torch.tensor(np.stack(work),dtype=torch.float32))


def log_action(p,a):
    return torch.where(a,p.log(),torch.log1p(-p))


def conditional(net,step,cpu,work,meta):
    idx,x,_,_ = step
    meta["forwards"] += 2*len(idx)
    assert meta["forwards"]<=1_000_000
    out = batch(net,x,cpu[idx],work[idx])
    return probability(out[0])[1].flatten()


@torch.no_grad()
def generate(net,cases,reps,meta,training=False):
    assert len(cases)==len(reps)
    cpu,work = inputs(cases)
    plans,uniform = zip(*(draws(c.info["seed"],r) for c,r in zip(cases,reps)))
    uniform = np.stack(uniform)
    x = [c.base.copy() for c in cases]
    traces = [dict(rep=r,steps=[],lp=0.,layers=[]) for r in reps]
    tape = []
    for t in range(80):
        selected,options = [],[]
        for i,c in enumerate(cases):
            n,y = proposal(x[i],c.caps,plans[i][t],uniform[i,t,0])
            traces[i]["steps"].append([n])
            if n>1:
                selected.append(i)
                options.append([x[i],y])
        if selected:
            pair = torch.from_numpy(np.array(options,dtype=bool))
            idx = torch.tensor(selected)
            if net is None:
                p = torch.full((len(idx),),.5,dtype=torch.float64)
            else:
                p = conditional(net,(idx,pair,None,None),cpu,work,meta)
            a = torch.from_numpy(uniform[selected,t,1])<p
            lp = log_action(p,a)
            for j,i in enumerate(selected):
                record = traces[i]["steps"][-1]
                record.extend((float(p[j]),int(a[j])))
                traces[i]["lp"] += float(lp[j])-float(np.log(record[0]-1))
                x[i] = options[j][int(a[j])]
            if training:
                tape.append((idx,pair,p,a))
        if (t+1)%16==0:
            for c,y,tr in zip(cases,x,traces):
                check(y,c.base,c.caps)
                tr["layers"].append(packed(y))
    for tr in traces:
        assert np.isfinite(tr["lp"]) and tr["lp"]<=0 and len(tr["layers"])==5
    return x,traces,(tape,cpu,work)


def check_archive():
    old.archive()
    files = [f for f in old.ROOT.rglob("*") if f.suffix in (".pt",".json",".npz")]
    assert prev.digest(old.ROOT,files)==ARCHIVE
    assert not (set(TEST)&set(TRAIN+old.TEST+old.TRAIN))


def restore(cat,routes,m,arm):
    path = old.ROOT/f"{m}-{arm}"
    rec = prev.read(path/"training.json")
    assert rec["done"] and rec["file"]==prev.sha(path/"policy.pt")
    net = FlowNet(cat,routes,m)
    net.load_state_dict(torch.load(path/"policy.pt",map_location="cpu",weights_only=True)["state"])
    assert layout_digest(net)==rec["digest"]
    return net.eval()


def prepare(dll,actors,s,meta):
    torch.set_default_dtype(torch.float64)
    with prev.Environment(dll,s,prev.PERIODS,occupancy=True) as env:
        obs,n = env.observe()
        assert n==0
        frame = env.resources()
        ctx = prev.state(obs,0,frame,0)
        caps = frame[32:96].reshape(2,32).T.astype(np.int64)
        with torch.no_grad():
            x,_,_ = decision(actors[prev.MODELS[s%2]],ctx,tuple(map(tuple,caps)),
                             np.random.default_rng([136,s]))
        check(x,x,caps)
        info = dict(seed=s,caps=caps.tolist(),stamp=prev.sha256(frame.tobytes()).hexdigest(),
                    visible=[v.tolist() for v in ctx[2:]])
    torch.set_default_dtype(torch.float32)
    meta["forwards"] += 1
    return NS(info=info,caps=caps,base=x)


def submit(pool,dll,c,x,meta):
    check(x,c.base,c.caps)
    assert meta["calls"]<4400
    meta["calls"] += 1
    return pool.submit(prev.measure,dll,c.info,x,c.info["seed"])


def result(c,job):
    row,counters = job.result()
    row["base"] = packed(c.base)
    assert sum(counters["arrivals"])==row["n"]
    return row,counters


def verify(pool,dll,actors,nets,meta):
    saved = [prev.read(old.DATA/f"{s}-0.json") for s in old.TEST[:8]]
    cases = [prepare(dll,actors,s,meta) for s in old.TEST[:3]]
    pending = []
    for c,d in zip(cases,saved):
        assert all(d[k]==v for k,v in c.info.items()) and packed(c.base)==d["rows"][0]["base"]
        for j,r in enumerate(d["rows"]):
            pending.append((c,j,r,submit(pool,dll,c,unpack(r["steps"][0]["packed"]),meta)))
    for c,j,r,h in pending:
        new,arr = result(c,h)
        assert new==r
        with np.load(old.DATA/f"{r['seed']}-0.npz") as f:
            for name,val in arr.items():
                np.testing.assert_array_equal(val,f[name][j])
    data = tensors([visible(d) for d in saved])
    for key,net in nets.items():
        with torch.no_grad():
            score = batch(net,*data)[0]
            meta["forwards"] += score.numel()
            p = probability(score)[1]
            with np.load(old.ROOT/key/"predict.npz") as f:
                np.testing.assert_array_equal(score.numpy(),f["scores"][:8])
            ref = prev.read(old.ROOT/f"{key}.json")[:8]
            np.testing.assert_allclose(p.numpy(),[item["p"][0] for item in ref],atol=1e-13,rtol=0)
    assert meta["calls"]==15
    meta["reproduced"] = True

def update(net,opt,meta,cache,rows,obs,ends):
    tape,cpu,work = cache
    opt.zero_grad(set_to_none=True)
    r = torch.tensor([reward(row) for row in rows],dtype=torch.double)
    delta = r-r.reshape(-1,2).flip(1).flatten()
    pg = 0.
    # Exact same batch shapes and indices as at generation; no old samples reused.
    for step in tape:
        ids,_,old_p,a = step
        p = conditional(net,step,cpu,work,meta)
        torch.testing.assert_close(p.detach(),old_p,rtol=0,atol=1e-12)
        loss = -(delta[ids]*log_action(p,a)).sum()/len(rows)
        pg += float(loss.detach())
        (5*loss).backward()
    valid = torch.tensor([not row["f"] for row in rows],dtype=torch.bool)
    aux = 0.
    if valid.any():
        x = torch.from_numpy(np.asarray(ends,dtype=bool))[valid]
        meta["forwards"] += len(x)
        _,rate,load,_,_ = batch(net,x[:,None],cpu[valid],work[valid])
        actual = torch.tensor(np.stack([o["dispatch"] for o in obs]),dtype=cpu.dtype)[valid]/7200
        hops = torch.tensor(np.stack([o["hops"] for o in obs]),dtype=cpu.dtype)[valid]/7200
        target = torch.cat([(actual*work[valid,:,:1]).sum(1)/cpu[valid],
                            (hops*work[valid,:,1:]*100).sum(1)/net.bw],1)
        err = (load[:,0]-target).square()
        flow = (rate[:,0]-actual).square().mean()+10*err[:,:32].mean()+50*err[:,32:].mean()
        flow.backward()
        aux = float(flow.detach())
    norms = [float(torch.nn.utils.clip_grad_norm_(g["params"],1.,error_if_nonfinite=True))
             for g in opt.param_groups]
    assert meta["updates"]<96 and np.isfinite([pg,aux,*norms]).all()
    if valid.any() or delta.any():
        opt.step()
        meta["updates"] += 1
    return dict(reward=r.mean().item(),adv=float(delta.abs().mean()),pg=pg,flow=aux,norms=norms,
                digest=layout_digest(net))


def learn(pool,dll,actors,meta,nets,progress):
    models = {s:deepcopy(nets[f"{s}-flow"]).train() for s in SEEDS}
    opts = {s:torch.optim.Adam([
        dict(params=[net.entry],lr=.0005),
        dict(params=[*net.edge.parameters(),*net.attn.parameters()],lr=.00025),
        dict(params=net.share.parameters(),lr=.0005),
        dict(params=net.head.parameters(),lr=.001)]) for s,net in models.items()}
    for start in range(0,len(TRAIN),8):
        cases = [prepare(dll,actors,s,meta) for s in TRAIN[start:start+8]]
        expanded = [c for c in cases for _ in range(2)]
        pending,records = [],{}
        for s,net in models.items():
            ends,traces,cache = generate(net,expanded,[0,1]*8,meta,True)
            tasks = [submit(pool,dll,c,x,meta) for c,x in zip(expanded,ends)]
            pending.append((s,tasks,cache,ends,traces))
        counts = {}
        for s,tasks,cache,ends,traces in pending:
            rows,obs = zip(*(result(c,h) for c,h in zip(expanded,tasks)))
            prev.match(rows[::2],rows[1::2])
            if records:
                prev.match(records[str(SEEDS[0])]["rows"],rows)
            for tr,row in zip(traces,rows):
                assert tr["layers"][-1]==row["steps"][0]["packed"]
            for name in ("dispatch","hops"):
                counts[f"{s}-{name}"] = np.stack([o[name] for o in obs])
            stat = update(models[s],opts[s],meta,cache,rows,obs,ends)
            records[str(s)] = dict(paths=traces,rows=rows,learning=stat)
        k = start//8+1
        np.savez_compressed(ROOT/f"train-{k:02}.npz",**counts)
        save(ROOT/f"train-{k:02}.json",dict(inputs=[c.info for c in cases],runs=records))
        progress(f"train-{k:02}")
    for s,net in models.items():
        f = ROOT/f"{s}-trained.pt"
        state = dict(state=net.state_dict(),digest=layout_digest(net))
        torch.save(state,f)
        restored = deepcopy(net)
        restored.load_state_dict(torch.load(f,map_location="cpu",weights_only=True)["state"])
        assert layout_digest(restored)==state["digest"]
        nets[f"{s}-trained"] = restored.eval()
        meta["weights"][str(s)] = [state["digest"],prev.sha(f)]


def evaluate(pool,dll,actors,meta,nets,progress):
    for start in range(0,len(TEST),8):
        cases = [prepare(dll,actors,s,meta) for s in TEST[start:start+8]]
        jobs = [{} for _ in cases]
        traces,keys = {},{}

        def queue(key,ends):
            keys[key] = list(map(packed,ends))
            for i,(c,x) in enumerate(zip(cases,ends)):
                action = keys[key][i]
                if action not in jobs[i]:
                    jobs[i][action] = submit(pool,dll,c,x,meta)
        queue("base",[c.base for c in cases])
        for key,net in [("random",None),*nets.items()]:
            ends,path,_ = generate(net,cases,[2]*len(cases),meta)
            traces[key] = path
            queue(key,ends)
            if key.endswith("-flow"):
                queue(key+"-first",[unpack(t["layers"][0]) for t in path])
        assert len(keys)==14
        for i,c in enumerate(cases):
            done = {a:result(c,job) for a,job in jobs[i].items()}
            rows = {key:done[actions[i]][0] for key,actions in keys.items()}
            for key,r in rows.items():
                prev.match([rows["base"]],[r])
                assert r["steps"][0]["packed"]==keys[key][i]
            folder = ROOT/"test"
            s = c.info["seed"]
            np.savez_compressed(folder/f"{s}.npz",actions=np.array(list(done)),
                                **{k:np.stack([v[1][k] for v in done.values()])
                                   for k in next(iter(done.values()))[1]})
            save(folder/f"{s}.json",dict(info=c.info,rows=rows,
                 paths={k:v[i] for k,v in traces.items()}))
        progress(f"test-{start+8}")


def main(args):
    if not __debug__ or args!=["run"]:
        raise ValueError("use rebuild140 run with assertions")
    start = monotonic()
    guard = prev.watchdog(6000)
    (ROOT/"test").mkdir()
    check_archive()
    sim = prev.Simulation(prev.setup())
    dll = prev.configure()
    actors = {s:prev.restore(sim,prev.AROOT/str(s)/"A/policy-096.pt").agent.actor for s in prev.MODELS}
    torch.set_default_dtype(torch.float32)
    cat,routes = read_catalog(dll),read_routes(dll)
    nets = {f"{m}-{arm}":restore(cat,routes,m,arm) for m in SEEDS for arm in ("return","flow")}
    meta = dict(sha=prev.version(),entry=prev.sha(Path(__file__)),engine=prev.sha(prev.LIB),
                prior=ARCHIVE,software=prev.software(),progress=[],weights={},reproduced=False,
                done=False,calls=0,forwards=0,updates=0)

    def progress(label):
        meta.update(seconds=monotonic()-start,
                    size=sum(f.stat().st_size for f in ROOT.rglob("*") if f.is_file()))
        assert meta["seconds"]<6000 and meta["calls"]<=4400 and meta["size"]<990_000_000
        assert meta["forwards"]<=1_000_000 and meta["updates"]<=96
        line = [label,meta["calls"],meta["updates"],meta["forwards"],round(meta["seconds"],2)]
        meta["progress"].append(line)
        save(ROOT/"manifest.json",meta)
        print(*line,flush=True)

    progress("start")
    with ThreadPoolExecutor(max_workers=15) as pool:
        verify(pool,dll,actors,nets,meta)
        progress("replay")
        learn(pool,dll,actors,meta,nets,progress)
        progress("frozen")
        evaluate(pool,dll,actors,meta,nets,progress)
    meta["done"] = True
    meta["digest"] = prev.digest(ROOT,[p for p in ROOT.rglob("*") if p.suffix in
                                       (".json",".npz",".pt") and p.name!="manifest.json"])
    progress("done")
    guard.cancel()
