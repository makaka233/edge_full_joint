"""REBUILD143: compare whole-trajectory and single-decision acceptance gradients."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic,time

import numpy as np
import torch
from torch import nn

from training import placement_proposal as old
from training.placement_proposal import (q,joint,prev,layout_digest,save,check,packed,SEEDS,STEPS,
                                         ORDER,count_draws,Equal,compare)

FIRST = old.ROOT.parent/"REBUILD143"
ROOT = FIRST/"paired"
PRIOR = "abadcc424f5c169cade4c676a6b460fabe48b2f08fc40d3778f898b92d2030ff"
TRAIN = list(range(143790001,143790769))
DEV = list(range(143791001,143791017))
TEST = list(range(143792001,143792129))
ARMS = [f"{m}-{kind}" for m in SEEDS for kind in ("whole","branch")]
# All rejected offers to increase the largest contributing stage in the 142 CPU failures.
REJECTED = [(72,"12401-count",5),(72,"12402-count",5),(72,"12401-flow",5),
            (72,"12401-flow",36),(72,"12401-flow",43),(72,"12402-flow",5),
            (114,"12402-count",103)]


def archive():
    old.archive()
    assert prev.read(old.ROOT/"manifest.json")["digest"]==PRIOR==old.digest(old.ROOT)
    assert len(set(TRAIN+DEV+TEST))==912 and not set(TRAIN+DEV+TEST)&set(old.TRAIN+old.DEV+old.TEST)


def limits(meta):
    assert meta["calls"]<=9000 and meta["updates"]<=384 and meta["forwards"]<=3500000


def fork(seed):
    # Independent of the state, candidate, action and reward, including empty steps.
    return int(np.random.default_rng([143,seed]).integers(32))


def restore(m,kind):
    key = f"{m}-{kind}"
    p = old.ROOT/f"models/{key}-096.pt"
    saved = prev.read(old.ROOT/"dev/probe-096.json")[key]
    assert prev.sha(p)==saved["file"]
    net = old.Proposal(m,kind=="flow")
    net.load_state_dict(torch.load(p,map_location="cpu",weights_only=True)["state"])
    assert layout_digest(net)==saved["digest"]
    return net.eval().requires_grad_(False)


class Acceptance(nn.Module):
    def __init__(self,seed):
        super().__init__()
        torch.manual_seed(143000+seed)
        self.net = nn.Sequential(nn.Linear(20,32),nn.Tanh(),nn.Linear(32,1,bias=False))
        nn.init.zeros_(self.net[-1].weight)

    def forward(self,z,base):
        assert torch.isfinite(z).all()
        offset = self.net(z).squeeze(-1).double()
        p = (base+8*torch.tanh(offset/8)).sigmoid()
        assert ((p>0)&(p<1)).all()
        return p


def inputs(feat,pick,host,k,base,load,rate,cpu,work):
    # GAT predictions for the two internal graphs only; no future measurements.
    j = torch.arange(len(pick))
    pressure = rate[j,1,pick]*work[j,pick,0,None]/cpu
    cpu_peak = load[:,:,:32].amax(-1)
    link_peak = load[:,:,32:].amax(-1)
    more = torch.stack([base.float()/6,torch.full_like(cpu_peak[:,0],k/31),
                        load[j,1,host],pressure.amax(-1),cpu_peak[:,0],cpu_peak[:,1],
                        link_peak[:,0],link_peak[:,1]],-1)
    return torch.cat([feat[j,pick],more],-1)


@torch.no_grad()
def generate(net,prop,scorer,cases,reps,invert,meta,linked=False,diagnose=None):
    """invert[i] is a quantity-step index, -1 for natural trajectories.

    Each active quantity step stores its actual conditional proposal distribution,
    its original acceptance probability and its natural (unforced) action.
    """
    assert len(cases)==len(reps)==len(invert)
    cpu,work = joint.inputs(cases)
    plans = [joint.draws(c.info["seed"],r) for c,r in zip(cases,reps)]
    nodes,w = map(np.stack,zip(*(count_draws(c.info["seed"],r) for c,r in zip(cases,reps))))
    caps = np.stack([c.caps for c in cases])
    x = np.stack([c.base for c in cases])
    traces = [dict(rep=r,invert=k,steps=[],lp=0.,layers=[]) for r,k in zip(reps,invert)]
    tape = []
    cost = q.counter()
    # A pair is a single sample until the selected quantity step, inclusive.
    # The alternate path becomes active only after the opposite action is applied.
    live = np.ones(len(x),bool)
    if linked:
        live[1::2] = False
        for i in range(1,len(x),2):
            assert cases[i] is cases[i-1] and reps[i]==reps[i-1]
            assert invert[i-1]==-1 and 0<=invert[i]<32
    for kind,k in ORDER:
        shared = np.flatnonzero(~live)
        if len(shared):
            assert np.array_equal(x[shared],x[shared-1])
        y = x.copy()
        for t in traces:
            t["steps"].append([1,0])
        if kind=="count":
            host = nodes[:,k]
            here,valid = old.support(x,host,caps)
            ids = np.flatnonzero(valid.any(1)&live)
            if not len(ids):
                continue
            feat = old.features(prop,scorer,x[ids],host[ids],here[ids],cpu[ids],work[ids],cost)
            cost["forwards"] += len(ids)
            lp = prop(feat,torch.from_numpy(valid[ids]))
            probs = lp.exp().numpy()
            if diagnose is not None:
                for j,i in enumerate(ids):
                    if i%2 and k<=invert[i]:
                        assert ids[j-1]==i-1 and np.array_equal(x[i-1],x[i])
                        assert np.array_equal(valid[i-1],valid[i])
                        diagnose.append([int(i//2),k,float((feat[j]-feat[j-1]).abs().max()),
                                         float(abs(probs[j]-probs[j-1]).max())])
            pick = old.draw(probs,w[ids,k,0])
            y[ids,pick,host[ids]] ^= 1
            coin = w[ids,k,1]
            for j,i in enumerate(ids):
                a = int(pick[j])
                check(y[i],y[i],caps[i])
                step = [1+int(valid[i].sum()),(a+1)*(-1 if here[i,a] else 1)]
                traces[i]["steps"][-1] = step
                traces[i]["lp"] += float(lp[j,a])
        else:
            active = []
            for i,(pairs,u) in enumerate(plans):
                if not live[i]:
                    continue
                n,y[i] = joint.proposal(x[i],caps[i],pairs[k],u[k,0])
                if n>1:
                    active.append(i)
                    traces[i]["steps"][-1][0] = n
                    traces[i]["lp"] -= float(np.log(n-1))
            ids = np.asarray(active,dtype=int)
            coin = np.array([plans[i][1][k,1] for i in ids])
        if len(ids):
            pair = torch.from_numpy(np.stack([x[ids],y[ids]],1).astype(bool))
            scores,rate,load,_,_ = joint.batch(scorer,pair,cpu[ids],work[ids])
            cost["forwards"] += 2*len(ids)
            base,p0 = joint.probability(scores)
            p = p0.flatten()
            if kind=="count":
                z = inputs(feat,pick,host[ids],k,base.flatten(),load,rate,cpu[ids],work[ids])
                p = net(z,base.flatten())
                cost["forwards"] += len(ids)
                tape.append((k,torch.from_numpy(ids),z,base.flatten(),p,torch.from_numpy(coin)<p))
            for j,i in enumerate(ids):
                natural = int(coin[j]<float(p[j]))
                a = 1-natural if kind=="count" and invert[i]==k else natural
                step = traces[i]["steps"][-1]
                step.extend([float(p[j]),a])
                if kind=="count":
                    step.extend([probs[j,valid[i]].tolist(),float(p0[j,0]),natural])
                # Likelihood of the realized path under the policy without forcing.
                traces[i]["lp"] += float(torch.log(p[j]) if a else torch.log1p(-p[j]))
                if a:
                    x[i] = y[i]
        for i in shared:
            src,dst = traces[i-1],traces[i]
            step = src["steps"][-1].copy()
            dst["steps"][-1] = step
            dst["lp"] = src["lp"]
            if kind=="count" and invert[i]==k and step[0]>1:
                live[i] = True
                p1 = step[2]
                step[3] = 1-step[3]
                dst["lp"] += (2*step[3]-1)*(np.log(p1)-np.log1p(-p1))
                if step[3]:
                    x[i] = y[i-1]
            else:
                x[i] = x[i-1]
        if kind=="position" and k%16==15:
            for t,v in zip(traces,x):
                t["layers"].append(packed(v))
    for t,v,c in zip(traces,x,cases):
        check(v,v,c.caps)
        assert packed(v)==t["layers"][-1] and np.isfinite(t["lp"]) and t["lp"]<=0
    q.account(meta,cost)
    limits(meta)
    return list(x),traces,tape


def paired(a,b,k):
    assert a["rep"]==b["rep"] and a["invert"]==-1 and b["invert"]==k
    pos = ORDER.index(("count",k))
    for sa,sb in zip(a["steps"][:pos],b["steps"][:pos]):
        assert sa[:2]==sb[:2] and sa[3:4]==sb[3:4]
        if sa[0]>1:
            assert abs(sa[2]-sb[2])<1e-10
            if sa[1]:
                assert np.allclose(sa[4],sb[4],atol=1e-10,rtol=0)
    u,v = a["steps"][pos],b["steps"][pos]
    if u[0]==1:
        assert u==v and a["layers"]==b["layers"]
        return False
    assert u[:2]==v[:2] and abs(u[2]-v[2])<1e-10 and u[6]==v[6] and u[3]+v[3]==1
    assert np.allclose(u[4],v[4],atol=1e-10,rtol=0)
    return True


def objective(p,actions,idx,k,forks,gap):
    if forks is None:
        return -(gap[idx]*joint.log_action(p,actions)).sum()/len(gap)
    # Only the natural member of each pair at the preselected step contributes.
    select = ((idx%2)==0)&(forks[idx//2]==k)
    sign = 2*actions[select].double()-1
    return -32*(p[select]*sign*gap[idx[select]]).sum()/len(forks)


def update(net,opt,rows,tape,forks,meta):
    reward = torch.tensor([joint.reward(r) for r in rows],dtype=torch.double)
    gap = reward-reward.reshape(-1,2).flip(1).flatten()
    opt.zero_grad(set_to_none=True)
    terms = []
    for k,idx,z,base,p,a in tape:
        meta["forwards"] += len(idx)
        prob = net(z,base)
        torch.testing.assert_close(prob.detach(),p,rtol=0,atol=1e-12)
        terms.append(objective(prob,a,idx,k,forks,gap))
    loss = sum(terms)
    loss.backward()
    norm = float(nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True))
    changed = norm>0
    if changed:
        assert meta["updates"]<384
        opt.step()
        meta["updates"] += 1
    limits(meta)
    return dict(reward=float(reward[::2].mean()),gap=float(gap.abs().mean()),grad=norm,
                loss=float(loss.detach()),updated=changed,digest=layout_digest(net))

def verify(pool,dll,equal,actors,scorers,props,initial,meta):
    local = q.counter()
    q.replay(pool,dll,actors,{f"{m}-warm":s for m,s in scorers.items()},local)
    assert local["joint_replay"] and local["reproduced"]
    q.account(meta,local)
    cache,records,obs = {},[],[]
    for no,arm,step in REJECTED:
        m,kind = arm.split("-")
        m = int(m)
        j,i = divmod(no-1,8)
        file = old.ROOT/f"test/{j*8:03}.json"
        if (j,arm) not in cache:
            d = prev.read(file)
            src = [joint.prepare(dll,equal,s,meta) for s in old.TEST[j*8:j*8+8]]
            assert [c.info for c in src]==d["inputs"]
            prop = props[m] if kind=="flow" else restore(m,kind)
            ends,paths,_ = generate(initial[m],prop,scorers[m],src,[2]*8,[-1]*8,meta)
            for tr,ref in zip(paths,d["paths"][arm],strict=True):
                assert tr["layers"]==ref["layers"] and abs(tr["lp"]-ref["lp"])<1e-9
                assert [s[:5] for s in tr["steps"]]==ref["steps"]
            r,counters = joint.result(src[i],old.submit(pool,dll,src[i],ends[i],meta))
            assert r==d["rows"][arm][i]
            ix = d["unique"].index([r["seed"],paths[i]["layers"][-1]])
            with np.load(file.with_suffix(".npz")) as z:
                for key,v in counters.items():
                    np.testing.assert_array_equal(z[key][ix],v)
            cache[j,arm] = src,prop,paths,r
        src,prop,paths,before = cache[j,arm]
        what,k = ORDER[step]
        assert what=="count" and paths[i]["steps"][step][1:4:2]==[14,0]
        flip = [-1]*8
        flip[i] = k
        ends,tr,_ = generate(initial[m],prop,scorers[m],src,[2]*8,flip,meta)
        assert paired(paths[i],tr[i],k)
        r,counters = joint.result(src[i],old.submit(pool,dll,src[i],ends[i],meta))
        prev.match([before],[r])
        records.append(dict(info=src[i].info,arm=arm,step=step,base=before,after=r,
                            original=paths[i],changed=tr[i]))
        obs.append(counters)
    save(ROOT/"replay.json",records)
    q.save_counts(ROOT/"replay.npz",obs)
    meta["verified"] = True


def train(pool,dll,cases,models,opts,props,scorers,meta,batch):
    expanded = [c for c in cases for _ in range(2)]
    forks = [fork(c.info["seed"]) for c in cases]
    pending = {}
    for name,net in models.items():
        m = int(name.split("-")[0])
        paired_mode = name.endswith("branch")
        reps = [0,0 if paired_mode else 1]*8
        flip = [i for k in forks for i in (-1,k)] if paired_mode else [-1]*16
        ends,tr,tape = generate(net,props[m],scorers[m],expanded,reps,flip,meta,linked=paired_mode)
        if paired_mode:
            for j,k in enumerate(forks):
                paired(tr[2*j],tr[2*j+1],k)
        jobs = [old.submit(pool,dll,c,x,meta) for c,x in zip(expanded,ends)]
        pending[name] = tr,tape,jobs
    runs,counts = {},[]
    for name,(tr,tape,jobs) in pending.items():
        rows,obs = zip(*(joint.result(c,h) for c,h in zip(expanded,jobs)))
        prev.match(rows[::2],rows[1::2])
        if runs:
            prev.match(rows,runs[ARMS[0]]["rows"])
        assert all(t["layers"][-1]==r["steps"][0]["packed"] for t,r in zip(tr,rows))
        choices = torch.tensor(forks) if name.endswith("branch") else None
        learning = update(models[name],opts[name],rows,tape,choices,meta)
        runs[name] = dict(rows=rows,paths=tr,learning=learning)
        counts.extend(obs)
    q.save_counts(ROOT/f"train/{batch:03}.npz",counts)
    save(ROOT/f"train/{batch:03}.json",dict(inputs=[c.info for c in cases],runs=runs))


@torch.no_grad()
def evaluate(pool,dll,cases,reps,jobs,props,scorers,meta,path,probes=None,models=None):
    pending,keys,traces,diagnostic = {},{},{},{}
    opposite = {}
    for name,source,net in jobs:
        m,kind = name.split("-")
        m = int(m)
        if net is None:
            ends,paths = q.fixed(scorers[m],source,reps,meta)
        elif kind=="other":
            ends,paths = opposite[m]
            for a,b,c in zip(traces[f"{m}-base"],paths,source):
                paired(a,b,fork(c.info["seed"]))
        else:
            if kind=="base":
                expanded = [c for c in source for _ in range(2)]
                flip = [v for c in source for v in (-1,fork(c.info["seed"]))]
                ee,tt,tape = generate(net,props[m],scorers[m],expanded,np.repeat(reps,2).tolist(),
                                      flip,meta,linked=True)
                ends,paths = ee[::2],tt[::2]
                opposite[m] = ee[1::2],tt[1::2]
            else:
                ends,paths,tape = generate(net,props[m],scorers[m],source,reps,[-1]*len(source),meta)
            if probes is not None:
                probes[name].extend([(z,b) for _,_,z,b,_,_ in tape])
            if kind=="base":
                for tag in ("whole","branch"):
                    key = f"{m}-{tag}"
                    values = [None]*len(source)
                    for k,ids,z,b,p,_ in tape:
                        assert (b.sigmoid()==p).all()
                        prob = models[key](z,b)
                        meta["forwards"] += len(ids)
                        for j,index in enumerate(ids.tolist()):
                            i = index//2
                            if index%2==0 and fork(source[i].info["seed"])==k:
                                values[i] = float(prob[j])
                    diagnostic[key] = values
        traces[name] = paths
        keys[name] = []
        for c,x in zip(source,ends,strict=True):
            key = (c.info["seed"],packed(x))
            if key not in pending:
                pending[key] = c,old.submit(pool,dll,c,x,meta)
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
            assert rows[f"{m}-whole"]==rows[f"{m}-branch"]
    q.save_counts(path.with_suffix(".npz"),[o for _,o in results.values()])
    save(path.with_suffix(".json"),dict(inputs=[c.info for c in cases],reps=reps,
         rows=rows,paths=traces,unique=list(results),diagnostic=diagnostic))
    limits(meta)


@torch.no_grad()
def develop(pool,dll,dev,models,props,scorers,meta,k,probes):
    for j in (0,8):
        cases = [c for c in dev[j:j+8] for _ in range(2)]
        jobs = [(name,cases,net) for name,net in models.items()]
        evaluate(pool,dll,cases,[2,3]*8,jobs,props,scorers,meta,ROOT/f"dev/{k:03}-{j}",
                 probes if not k else None)
    scores = {}
    for name,net in models.items():
        z,b = (torch.cat(v) for v in zip(*probes[name]))
        law = net(z,b)
        meta["forwards"] += len(z)
        if not k:
            assert torch.equal(law,b.sigmoid())
            np.savez_compressed(ROOT/f"dev/{name}.npz",z=z.numpy(),b=b.numpy())
        file = ROOT/f"models/{name}-{k:03}.pt"
        digest = layout_digest(net)
        torch.save(dict(state=net.state_dict(),digest=digest),file)
        scores[name] = dict(digest=digest,file=prev.sha(file),p=law.tolist())
    save(ROOT/f"dev/probe-{k:03}.json",scores)


def test(pool,dll,equal,actors,models,initial,props,scorers,meta,progress):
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
            jobs.extend([(f"{m}-base",cases,initial[m]),(f"{m}-other",cases,initial[m]),
                         (f"{m}-ref",refs,None)])
        evaluate(pool,dll,cases,[2]*8,jobs,props,scorers,meta,ROOT/f"test/{j:03}",models=models)
        progress(f"test-{j+8}")


def main(args):
    if not __debug__ or args!=["paired"]:
        raise ValueError("use rebuild143 paired with assertions")
    first = prev.read(FIRST/"manifest.json")
    assert first["progress"][-1][0]=="dev-0" and first["calls"]==91 and not first["updates"]
    assert not list((FIRST/"train").iterdir())
    elapsed = time()-(FIRST/"manifest.json").stat().st_mtime+first["seconds"]+5
    start = monotonic()-elapsed
    assert 0<elapsed<8700
    guard = prev.watchdog(8700-elapsed)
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
    props = {m:restore(m,"flow") for m in SEEDS}
    models = {f"{m}-{a}":Acceptance(m) for m in SEEDS for a in ("whole","branch")}
    initial = {m:Acceptance(m).requires_grad_(False) for m in SEEDS}
    opts = {name:torch.optim.Adam(net.parameters(),lr=.01) for name,net in models.items()}

    def frozen():
        return {str(m):[layout_digest(scorers[m]),layout_digest(props[m])] for m in SEEDS}

    meta = dict(sha=prev.version(),source=prev.sha(Path(__file__)),engine=prev.sha(prev.LIB),
                parent=prev.sha(Path(old.__file__)),prior=PRIOR,software=prev.software(),
                frozen=frozen(),verified=False,progress=[],done=False,**q.counter())

    def progress(label):
        meta.update(seconds=monotonic()-start,
                    size=sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file()))
        assert meta["seconds"]<8700 and meta["size"]<990_000_000
        limits(meta)
        assert meta["frozen"]==frozen()
        line = [label,meta["calls"],meta["updates"],meta["forwards"],round(meta["seconds"],2)]
        meta["progress"].append(line)
        save(ROOT/"manifest.json",meta)
        print(*line,flush=True)

    # The first arm had submitted 16 jobs. Both generation passes are charged
    # at their maximum possible number of calls (80*2 + 32*5 per trajectory).
    meta.update(first=first["sha"],calls=first["calls"]+16,
                forwards=first["forwards"]+8+32*320)
    progress("start")
    cases = [joint.prepare(dll,equal,s,meta) for s in TRAIN[:8]]
    expanded = [c for c in cases for _ in range(2)]
    flip = [v for c in cases for v in (-1,fork(c.info["seed"]))]
    audit = []
    _,tr,_ = generate(initial[SEEDS[0]],props[SEEDS[0]],scorers[SEEDS[0]],expanded,
                      [0]*16,flip,meta,diagnose=audit)
    save(ROOT/"roundoff.json",audit)
    high = max(r[-1] for r in audit)
    assert 1e-10<high<1e-4
    _,tr,_ = generate(initial[SEEDS[0]],props[SEEDS[0]],scorers[SEEDS[0]],expanded,
                      [0]*16,flip,meta,linked=True)
    for i in range(0,len(tr),2):
        paired(tr[i],tr[i+1],flip[i+1])
    progress("diagnosed")
    with ThreadPoolExecutor(max_workers=15) as pool:
        verify(pool,dll,equal,actors,scorers,props,initial,meta)
        progress("verified")
        dev = [joint.prepare(dll,equal,s,meta) for s in DEV]
        probes = {a:[] for a in ARMS}
        develop(pool,dll,dev,models,props,scorers,meta,0,probes)
        for j in (0,8):
            assert prev.read(ROOT/f"dev/000-{j}.json")==prev.read(FIRST/f"dev/000-{j}.json")
        progress("dev-0")
        for k in range(1,97):
            cases = [joint.prepare(dll,equal,s,meta) for s in TRAIN[8*(k-1):8*k]]
            train(pool,dll,cases,models,opts,props,scorers,meta,k)
            progress(f"train-{k:03}")
            if k in STEPS:
                develop(pool,dll,dev,models,props,scorers,meta,k,probes)
                progress(f"dev-{k}")
        test(pool,dll,equal,actors,models,initial,props,scorers,meta,progress)
    meta["done"] = True
    meta["digest"] = old.digest(ROOT)
    progress("done")
    guard.cancel()
