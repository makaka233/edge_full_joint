"""REBUILD142. Learn the legal per-host proposal, keeping the GAT scorer fixed."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn

from training import placement_quantity as q
from training.placement_quantity import (joint, prev, layout_digest, save, check, packed, NEED,
                                         SEEDS, STEPS, ORDER, count_draws, Equal)
from training.agent_d_run import compare

ROOT = q.ROOT.parent/"REBUILD142"
PRIOR = "ee20bb094f9c3bb1500d3cf8d7ca6ed163e1d1e46760ade96c2ed11969421101"
TRAIN = list(range(142790001,142790769))
DEV = list(range(142791001,142791017))
TEST = list(range(142792001,142792129))
ARMS = [f"{m}-{kind}" for m in SEEDS for kind in ("count","flow")]


def limits(meta):
    assert meta["calls"]<=9000 and meta["updates"]<=384 and meta["forwards"]<=3200000


def archive():
    q.archive()
    data = prev.read(q.ROOT/"manifest.json")
    assert data["done"] and data["digest"]==PRIOR==digest(q.ROOT)
    assert len(set(TRAIN+DEV+TEST))==912
    assert not set(TRAIN+DEV+TEST).intersection(q.TRAIN+q.DEV+q.TEST)


def digest(root):
    return prev.digest(root,[p for p in root.rglob("*") if p.suffix in (".pt",".json",".npz")
                             and p.name!="manifest.json"])


class Proposal(nn.Module):
    """Same initial weights and dimensions in both arms. Inactive inputs are zero."""
    def __init__(self,seed,rich):
        super().__init__()
        self.rich = rich
        torch.manual_seed(142000+seed)
        self.net = nn.Sequential(nn.Linear(12,32),nn.Tanh(),nn.Linear(32,1,bias=False))
        nn.init.zeros_(self.net[-1].weight)

    def forward(self,features,valid):
        assert valid.any(-1).all()
        logits = self.net(features).squeeze(-1).double()
        logp = (8*torch.tanh(logits/8)).masked_fill(~valid,-torch.inf).log_softmax(-1)
        p = logp.exp()
        assert (p[valid]>0).all() and not p[~valid].any()
        assert (p.sum(1)-1).abs().max()<1e-12
        return logp


def support(x,nodes,caps):
    present = x[np.arange(len(x)),:,nodes].astype(bool)
    room = caps[np.arange(len(x)),nodes]-present@NEED
    valid = np.where(present,x.sum(2)>1,(NEED<=room[:,None,:]).all(2))
    return present,valid


@torch.no_grad()
def features(net,scorer,x,nodes,present,cpu,work,meta):
    rows = torch.arange(len(x))
    here = torch.as_tensor(present,dtype=cpu.dtype)
    base = torch.as_tensor(x,dtype=torch.bool)
    num = base.sum(-1).float()
    z = cpu.new_zeros((len(x),22,12))
    z[:,:,0] = num/3
    z[:,:,1] = 1-2*here
    if net.rich:
        meta["forwards"] += len(x)
        _,rate,load,_,_ = scorer(base,cpu,work)
        pressure = rate*work[:,:,:1]/cpu[:,None,:]
        z[:,:,2] = cpu[rows,nodes,None]/30
        z[:,:,3] = load[rows,nodes,None]
        z[:,:,4:6] = work
        z[:,:,6] = rate.sum(-1)/15
        z[:,:,7] = rate[rows,:,nodes]/10
        z[:,:,8] = rate.amax(-1)/10
        z[:,:,9] = pressure.amax(-1)
        z[:,:,10] = (base*load[:,None,:32]).amax(-1)
        z[:,:,11] = (base*cpu[:,None,:]).sum(-1)/(30*num)
    assert torch.isfinite(z).all()
    return z


def draw(prob,u):
    cdf = np.cumsum(prob,axis=1)
    # Clamp round-off on trailing zero-probability entries to the last valid option.
    cdf /= cdf[:,-1:]
    pick = (cdf<=u[:,None]).sum(1)
    assert np.all(prob[np.arange(len(pick)),pick]>0)
    return pick


@torch.no_grad()
def generate(net,scorer,cases,reps,meta,keep=False):
    """Sample the proposal first. Append its law to the 141 trace for independent replay."""
    cpu,work = joint.inputs(cases)
    plans = [joint.draws(c.info["seed"],r) for c,r in zip(cases,reps,strict=True)]
    nodes,w = map(np.stack,zip(*(count_draws(c.info["seed"],r) for c,r in zip(cases,reps))))
    caps = np.stack([c.caps for c in cases])
    x = np.stack([c.base for c in cases])
    traces = [dict(rep=r,steps=[],lp=0.,layers=[]) for r in reps]
    tape = []
    cost = q.counter()
    for kind,k in ORDER:
        proposed = x.copy()
        chosen = []
        if kind=="count":
            host = nodes[:,k]
            present,valid = support(x,host,caps)
            ids = np.flatnonzero(valid.any(1))
            for t in traces:
                t["steps"].append([1,0])
            if not len(ids):
                continue
            feat = features(net,scorer,x[ids],host[ids],present[ids],cpu[ids],work[ids],cost)
            mask = torch.from_numpy(valid[ids])
            cost["forwards"] += len(ids)
            lp = net(feat,mask)
            prob = lp.exp().numpy()
            picked = draw(prob,w[ids,k,0])
            proposed[ids,picked,host[ids]] ^= 1
            if keep:
                tape.append((torch.from_numpy(ids),feat,mask,torch.from_numpy(picked),lp))
            for j,i in enumerate(ids):
                row = int(picked[j])
                marker = (row+1)*(-1 if present[i,row] else 1)
                traces[i]["steps"][-1] = [1+int(valid[i].sum()),marker]
                traces[i]["lp"] += float(lp[j,row])
                check(proposed[i],proposed[i],caps[i])
                chosen.append((int(i),w[i,k,1]))
        else:
            for i,(pairs,u) in enumerate(plans):
                n,y = joint.proposal(x[i],caps[i],pairs[k],u[k,0])
                traces[i]["steps"].append([n,0])
                if n>1:
                    proposed[i] = y
                    traces[i]["lp"] -= float(np.log(n-1))
                    chosen.append((i,u[k,1]))
        if chosen:
            idx = torch.tensor([i for i,_ in chosen])
            pair = torch.from_numpy(np.stack([x[idx.numpy()],proposed[idx.numpy()]],1).astype(bool))
            p = joint.conditional(scorer,(idx,pair,None,None),cpu,work,cost)
            accept = torch.tensor([u for _,u in chosen],dtype=torch.double)<p
            logp = joint.log_action(p,accept)
            for j,(i,_) in enumerate(chosen):
                step = traces[i]["steps"][-1]
                step.extend([float(p[j]),int(accept[j])])
                if kind=="count":
                    step.append(prob[j,valid[i]].tolist())
                traces[i]["lp"] += float(logp[j])
                if accept[j]:
                    x[i] = proposed[i]
        if kind=="position" and k%16==15:
            for t,y in zip(traces,x):
                t["layers"].append(packed(y))
    for t,y,c in zip(traces,x,cases):
        check(y,y,c.caps)
        assert np.isfinite(t["lp"]) and t["lp"]<=0 and packed(y)==t["layers"][-1]
    q.account(meta,cost)
    limits(meta)
    return list(x),traces,tape


def update(net,opt,rows,tape,meta):
    r = torch.tensor([joint.reward(row) for row in rows],dtype=torch.double)
    delta = r-r.reshape(-1,2).flip(1).flatten()
    opt.zero_grad(set_to_none=True)
    terms = []
    for ids,feat,mask,pick,old in tape:
        meta["forwards"] += len(ids)
        lp = net(feat,mask)
        torch.testing.assert_close(lp.detach(),old,rtol=0,atol=1e-12)
        terms.append((delta[ids]*lp.gather(1,pick[:,None]).flatten()).sum())
    assert terms
    loss = -sum(terms)/len(rows)
    loss.backward()
    norm = float(nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True))
    changed = bool(delta.any())
    if changed:
        assert meta["updates"]<384
        opt.step()
        meta["updates"] += 1
    limits(meta)
    return dict(reward=float(r.mean()),adv=float(delta.abs().mean()),grad=norm,
                loss=float(loss.detach()),updated=changed,digest=layout_digest(net))

def verify(pool,dll,equal,actors,scorers,models,meta):
    q.replay(pool,dll,actors,{f"{m}-warm":s for m,s in scorers.items()},meta)
    old = prev.read(q.ROOT/"test/000.json")
    cases = [joint.prepare(dll,equal,s,meta) for s in q.TEST[:8]]
    assert old["inputs"]==[c.info for c in cases]
    for name,net in models.items():
        m = int(name.split("-")[0])
        key = f"{m}-transfer"
        _,paths,_ = generate(net,scorers[m],cases,[2]*8,meta)
        for i,(tr,ref) in enumerate(zip(paths,old["paths"][key],strict=True)):
            assert packed(cases[i].base)==old["rows"][key][i]["base"]
            assert tr["layers"]==ref["layers"]
            for new,prior in zip(tr["steps"],ref["steps"],strict=True):
                assert new[:4]==prior
                if len(new)==5:
                    np.testing.assert_allclose(new[-1],1/(new[0]-1),rtol=0,atol=1e-14)
            assert abs(tr["lp"]-ref["lp"])<1e-9
    meta["uniform_replay"] = True


def submit(pool,dll,c,x,meta):
    assert meta["calls"]<9000
    return q.queue(pool,dll,c,x,meta)


def train(pool,dll,cases,models,opts,scorers,meta,k):
    expanded = [c for c in cases for _ in range(2)]
    pending = {}
    for name,net in models.items():
        m = int(name.split("-")[0])
        ends,tr,tape = generate(net,scorers[m],expanded,[0,1]*8,meta,True)
        jobs = [submit(pool,dll,c,x,meta) for c,x in zip(expanded,ends)]
        pending[name] = tr,tape,jobs
    runs,counts = {},[]
    for name,(tr,tape,jobs) in pending.items():
        rows,obs = zip(*(joint.result(c,h) for c,h in zip(expanded,jobs)))
        prev.match(rows[::2],rows[1::2])
        if runs:
            prev.match(runs[ARMS[0]]["rows"],rows)
        for t,r in zip(tr,rows):
            assert t["layers"][-1]==r["steps"][0]["packed"]
        learning = update(models[name],opts[name],rows,tape,meta)
        runs[name] = dict(rows=rows,paths=tr,learning=learning)
        counts.extend(obs)
    q.save_counts(ROOT/f"train/{k:03}.npz",counts)
    save(ROOT/f"train/{k:03}.json",dict(inputs=[c.info for c in cases],runs=runs))


def evaluate(pool,dll,cases,reps,jobs,scorers,meta,path,probes=None):
    pending,keys,traces = {},{},{}
    for name,source,net in jobs:
        m = int(name.split("-")[0])
        if net is None:
            ends,paths = q.fixed(scorers[m],source,reps,meta)
        else:
            ends,paths,tape = generate(net,scorers[m],source,reps,meta,probes is not None)
            if probes is not None:
                probes[name].extend([(feat,mask) for _,feat,mask,_,_ in tape])
        traces[name] = paths
        keys[name] = []
        for c,x in zip(source,ends,strict=True):
            key = (c.info["seed"],packed(x))
            if key not in pending:
                pending[key] = c,submit(pool,dll,c,x,meta)
            keys[name].append(key)
    results = {k:joint.result(c,h) for k,(c,h) in pending.items()}
    rows,refs = {},{}
    for name,source,_ in jobs:
        rows[name] = []
        for c,key in zip(source,keys[name],strict=True):
            r = dict(results[key][0],base=packed(c.base))
            assert r["steps"][0]["packed"]==key[1] and key[0]==r["seed"]
            compare([refs.setdefault(key[0],r)],[r])
            rows[name].append(r)
    if probes is not None:
        for m in SEEDS:
            assert rows[f"{m}-count"]==rows[f"{m}-flow"]
    q.save_counts(path.with_suffix(".npz"),[o for _,o in results.values()])
    save(path.with_suffix(".json"),dict(inputs=[c.info for c in cases],reps=reps,
         rows=rows,paths=traces,unique=list(results)))


@torch.no_grad()
def develop(pool,dll,dev,models,scorers,meta,k,probes):
    for j in (0,8):
        cases = [c for c in dev[j:j+8] for _ in range(2)]
        jobs = [(name,cases,net) for name,net in models.items()]
        evaluate(pool,dll,cases,[2,3]*8,jobs,scorers,meta,ROOT/f"dev/{k:03}-{j}",
                 probes if not k else None)
    results = {}
    for name,net in models.items():
        feat,mask = (torch.cat(a) for a in zip(*probes[name]))
        if not k:
            np.savez_compressed(ROOT/f"dev/{name}.npz",feat=feat.numpy(),mask=mask.numpy())
        law = net(feat,mask).exp()
        meta["forwards"] += len(feat)
        file = ROOT/f"models/{name}-{k:03}.pt"
        state = layout_digest(net)
        torch.save(dict(state=net.state_dict(),digest=state),file)
        results[name] = dict(digest=state,file=prev.sha(file),p=law[mask].tolist())
    save(ROOT/f"dev/probe-{k:03}.json",results)


def test(pool,dll,equal,actors,models,uniform,scorers,meta,progress):
    for name,net in models.items():
        rec = torch.load(ROOT/f"models/{name}-096.pt",map_location="cpu",weights_only=True)
        assert rec["digest"]==layout_digest(net)
        net.load_state_dict(rec["state"])
        assert rec["digest"]==layout_digest(net)
    for j in range(0,len(TEST),8):
        cases = [joint.prepare(dll,equal,s,meta) for s in TEST[j:j+8]]
        refs = [joint.prepare(dll,actors,s,meta) for s in TEST[j:j+8]]
        assert all(a.info==b.info for a,b in zip(cases,refs))
        jobs = [(name,cases,net) for name,net in models.items()]
        for m in SEEDS:
            jobs.extend([(f"{m}-uniform",cases,uniform[m]),(f"{m}-fixed",cases,None),
                         (f"{m}-ref",refs,None)])
        evaluate(pool,dll,cases,[2]*8,jobs,scorers,meta,ROOT/f"test/{j:03}")
        progress(f"test-{j+8}")


def main(args):
    if not __debug__ or args!=["run"]:
        raise ValueError("use rebuild142 run with assertions")
    start = monotonic()
    guard = prev.watchdog(8700)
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
    models = {f"{m}-{a}":Proposal(m,a=="flow") for m in SEEDS for a in ("count","flow")}
    uniform = {m:Proposal(m,False).requires_grad_(False) for m in SEEDS}
    opts = {name:torch.optim.Adam(net.parameters(),lr=.02) for name,net in models.items()}
    meta = dict(sha=prev.version(),source=prev.sha(Path(__file__)),engine=prev.sha(prev.LIB),
                parent=prev.sha(Path(q.__file__)),prior=PRIOR,software=prev.software(),
                frozen={str(m):layout_digest(s) for m,s in scorers.items()},
                reproduced=False,joint_replay=False,uniform_replay=False,progress=[],done=False,
                **q.counter())

    def progress(label):
        meta.update(seconds=monotonic()-start,
                    size=sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file()))
        assert meta["seconds"]<8700 and meta["size"]<990_000_000
        limits(meta)
        assert meta["frozen"]=={str(m):layout_digest(s) for m,s in scorers.items()}
        line = [label,meta["calls"],meta["updates"],meta["forwards"],round(meta["seconds"],2)]
        meta["progress"].append(line)
        save(ROOT/"manifest.json",meta)
        print(*line,flush=True)

    progress("start")
    with ThreadPoolExecutor(max_workers=15) as pool:
        verify(pool,dll,equal,actors,scorers,models,meta)
        progress("verified")
        dev = [joint.prepare(dll,equal,s,meta) for s in DEV]
        probes = {a:[] for a in ARMS}
        develop(pool,dll,dev,models,scorers,meta,0,probes)
        progress("dev-0")
        for k in range(1,97):
            cases = [joint.prepare(dll,equal,s,meta) for s in TRAIN[8*(k-1):8*k]]
            train(pool,dll,cases,models,opts,scorers,meta,k)
            progress(f"train-{k:03}")
            if k in STEPS:
                develop(pool,dll,dev,models,scorers,meta,k,probes)
                progress(f"dev-{k}")
        test(pool,dll,equal,actors,models,uniform,scorers,meta,progress)
    meta["done"] = True
    meta["digest"] = digest(ROOT)
    progress("done")
    guard.cancel()
