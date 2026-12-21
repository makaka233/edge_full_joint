"""REBUILD120. Repeat an on-policy update at fixed second-period boundaries."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from threading import Timer
from time import monotonic
import os
import shutil
import subprocess
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import report_rebuild119 as audit
import verify_rebuild119 as prev
from verify_rebuild119 import prior, base, v, read_catalog, load_library, Environment

OUT = Path("runs/results/REBUILD120/r1")
HASH = "7956a72fdb50baa3a20370312352f82bad557e73be1a6ecb625f6973572bcdc0"
SOURCES = ("old", "one", "raw", "ppo", "fresh")
TARGETS = (*SOURCES, "step2", "step3")


def init(seed):
    torch.manual_seed(int(seed))
    return v.Sites().eval()


def flat(net):
    return torch.nn.utils.parameters_to_vector(net.parameters()).detach().numpy().copy()


def run(sha):
    start = monotonic()
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    saved = prior.load(prev.ROOT/"end.json", HASH)
    design, rows = audit.records()
    assert saved["sha"] == design["sha"] and design["source"] == prev.SOURCE
    manifest = prior.load(base.OUT/"end.json", prev.SOURCE)
    hashes = manifest["files"]
    old = prior.load(base.OUT/"design.json", hashes["design.json"])
    assert old["torch"] == str(torch.__version__) and old["numpy"] == np.__version__
    assert sha256((base.OUT/"scores.npz").read_bytes()).hexdigest() == hashes["scores.npz"]
    with np.load(base.OUT/"scores.npz") as f:
        keys = f["keys"].tolist()
        scores = dict(zip(keys, f["scores"]))
        grads = dict(zip(keys, f["param"].reshape(96,4,-1)))
    _, man, files = prior.source()
    dll = load_library()
    cat, code = read_catalog(dll), v.codes()
    opts = {c:v.options(c) for c in v.CAP}
    data, plans, refs = {}, {}, {}
    counts = dict(forward=0, backward=0, updates=0, steps=0)
    OUT.mkdir(parents=True, exist_ok=False)

    def forward(model, k):
        counts["forward"] += 1
        assert counts["forward"] <= 900
        return model(data[k]["obs"])

    def reference(seed, t):
        ident = [t["audit"][n] for n in ("counts", "marks", "fingerprint")]
        if not t["risk"]["reason"]:
            ident.extend([t["arrivals"], t["frame"]])
        assert refs.setdefault((seed, t["report"]["time"]), ident) == ident

    for k in keys:
        sid, seed, rev, mode, idx = k.split("-")
        samples = [r for r in rows if r["key"] == k]
        assert [r["i"] for r in samples] == list(range(4))
        name = k+".json"
        t = prior.load(prior.OLD/name,files[name])["end"]
        tree = mode=="tree"
        order = list(range(32))[::1-2*int(rev)]
        caps = list(map(tuple, np.array(t["frame"][32:96]).reshape(2,32).T.astype(int)))
        ck = (tuple(caps), rev, mode)
        if ck not in plans:
            plans[ck] = v.tree_plan(order,caps) if tree else v.column_plan(order,caps,opts)
        data[k] = dict(seed=int(sid), group=seed+"-"+mode, test=int(sid)>=116790003,
                       stream=[11803,int(sid),int(seed),int(rev),int(tree),int(idx)],
                       plan=plans[ck], tree=tree, order=order, caps=caps, first=t,
                       obs=base.obs(cat,caps,t,prior.matrix(man,k)), samples=samples)
        for i in range(4):
            name = k+f"-next{i}.json"
            reference(int(sid),prior.load(base.OUT/name,hashes[name])["end"])
    groups = sorted(set(it["group"] for it in data.values()))
    train = [k for k in keys if not data[k]["test"]]
    test = [k for k in keys if data[k]["test"]]
    assert (len(groups),len(train),len(test)) == (8,54,42)
    members = {g:[k for k in train if data[k]["group"]==g] for g in groups}

    def checkpoint(g, tag):
        net = init(g.split("-")[0])
        net.load_state_dict(torch.load(prev.ROOT/(g+"-"+tag+".pt"), weights_only=True))
        return net

    def logp(k, u, c):
        val = prev.parts(prev.unpack(c), u, data[k], code).sum()
        assert torch.isfinite(val)
        return val

    models = {g:checkpoint(g,"one") for g in groups}
    trajectory = {}
    with torch.no_grad():
        for g in groups:
            net = init(g.split("-")[0])
            first = models[g]
            a = {k:np.array([r["a"] for r in data[k]["samples"]])@grads[k]/4 for k in members[g]}
            mean = np.stack(list(a.values())).mean(0)
            delta = .01*mean*min(1.,1.5/max(1.e-16,np.linalg.norm(mean)))
            np.testing.assert_allclose(flat(first)-flat(net),delta,atol=1e-10,rtol=1e-8)
            trajectory[g] = [flat(net),flat(first)]
            for k in keys:
                if data[k]["group"] != g:
                    continue
                it = data[k]
                u = forward(net,k)
                np.testing.assert_array_equal(u.numpy(), scores[k])
                choices = old["actions"][k]["choices"]
                assert prev.sample(it,u,code) == choices
                w = forward(first,k)
                for r,c in zip(it["samples"],choices):
                    np.testing.assert_allclose(logp(k,w,c).item()+c["bits"]*np.log(2),
                                               r["log"]["one"].sum(), atol=1e-9, rtol=0)
                if it["test"]:
                    assert prev.sample(it,w,code) == design["actions"][k]["one"]

    def replay(k, choice):
        it = data[k]
        with Environment(dll,it["seed"],168,occupancy=True) as env:
            assert prior.snapshot(env) == man["initial"][str(it["seed"])]
            y = prior.matrix(man,k)
            env.validate_layout(y)
            assert not env.step(y)
            assert prior.snapshot(env)==it["first"]
            return prev.check_step(env,it["first"],prev.unpack(choice))

    pilots = []
    for sid in sorted(set(it["seed"] for it in data.values())):
        k = next(k for k in keys if data[k]["seed"]==sid)
        name = k+"-next0.json"
        counts["steps"] += 2
        assert replay(k,old["actions"][k]["choices"][0]) == prior.load(base.OUT/name,hashes[name])["end"]
        pilots.append(k)
    print("preflight",counts,round(monotonic()-start,1),flush=True)
    prior.save(OUT/"config.json",dict(sha=sha,source=HASH,engine=prior.ENGINE,pilots=pilots,
               train=train,test=test,groups=groups,targets=TARGETS,sources=SOURCES))

    def collect(tag, choices):
        prior.save(OUT/(tag+".json"),dict(sha=sha,choices=choices))
        tasks = [(k,i) for k in choices for i in range(4)]
        results = {k:np.zeros(4) for k in choices}
        with ThreadPoolExecutor(8) as pool:
            for j in range(0,len(tasks),8):
                batch = tasks[j:j+8]
                counts["steps"] += 2*len(batch)
                assert counts["steps"] <= 1650
                jobs = [pool.submit(replay,k,choices[k][i]) for k,i in batch]
                for (k,i),job in zip(batch,jobs):
                    t = job.result()
                    reference(data[k]["seed"],t)
                    results[k][i] = int(t["risk"]["reason"] != 0)
                    prior.save(OUT/(tag+"-"+k+f"-{i}.json"),dict(key=k,i=i,tag=tag,end=t,sha=sha))
                if j==0:
                    assert sum(f.stat().st_size for f in OUT.iterdir()) < 150_000_000
                print(tag,j+len(batch),counts["steps"],round(monotonic()-start,1),flush=True)
        return results

    stages = {}
    for step in (2,3,4):
        tag = f"batch{step}"
        choices = {}
        with torch.no_grad():
            for k in train:
                it = data[k]
                item = dict(it, stream=[12003,step,*it["stream"][1:]])
                choices[k] = prev.sample(item,forward(models[it["group"]],k),code)
        flags = collect(tag,choices)
        by_state = {}
        for g,net in models.items():
            for k in members[g]:
                net.zero_grad(set_to_none=True)
                u = forward(net,k)
                lp = torch.stack([logp(k,u,c) for c in choices[k]])
                np.testing.assert_allclose(-lp.detach().numpy()/np.log(2),
                                           [c["bits"] for c in choices[k]],rtol=0,atol=1e-8)
                adv = torch.tensor((flags[k].sum()-4*flags[k])/3)
                counts["backward"] += 4
                assert counts["backward"] <= 960
                (lp@adv/4).backward()
                by_state[k] = torch.cat([p.grad.flatten() for p in net.parameters()]).numpy()
            mean = np.stack([by_state[k] for k in members[g]]).mean(0)
            norm = np.linalg.norm(mean)
            assert np.isfinite(norm)
            counts["updates"] += 1
            assert counts["updates"] <= 32
            with torch.no_grad():
                alpha = .01*min(1.,1.5/max(1.e-16,norm))
                for p,d in zip(net.parameters(), torch.tensor(mean).split([p.numel() for p in net.parameters()])):
                    p.add_(d.reshape_as(p),alpha=alpha)
            trajectory[g].append(flat(net))
            torch.save(net.state_dict(), OUT/(g+"-"+tag+".pt"))
        np.savez(OUT/(tag+".npz"), **by_state)
        stages[step] = deepcopy(models)
        print("updated",step,counts,round(monotonic()-start,1),flush=True)
    np.savez(OUT/"trajectory.npz", **{g:np.stack(vs) for g,vs in trajectory.items()})

    # The four old probabilities and all intermediate policies use the SAME
    # executed layouts. Intermediate policies have no new physical outcomes.
    cross, choices = {}, {}
    with torch.no_grad():
        for g in groups:
            nets = [init(g.split("-")[0]), *[checkpoint(g,a) for a in ("one","raw","ppo")],
                    stages[4][g], stages[2][g], stages[3][g]]
            for k in test:
                it = data[k]
                if it["group"] != g:
                    continue
                u = [forward(net,k) for net in nets]
                choices[k] = prev.sample(it,u[4],code)
                sources = [old["actions"][k]["choices"], *[design["actions"][k][a] for a in prev.ARMS],
                           choices[k]]
                z = np.array([[[logp(k,s,c).item() for c in cs] for cs in sources] for s in u])
                for j,cs in enumerate(sources):
                    np.testing.assert_allclose(-z[j,j]/np.log(2),[c["bits"] for c in cs],rtol=0,atol=1e-8)
                for j,tag in enumerate(prev.ARMS,1):
                    np.testing.assert_allclose(z[j,0]-z[0,0],[r["log"][tag].sum() for r in it["samples"]],
                                               rtol=0,atol=1.e-9)
                cross[k] = z
    assert len(choices) == 42
    np.savez(OUT/"cross.npz", **cross)
    collect("test",choices)
    assert counts == dict(forward=810, backward=648, steps=1640, updates=24)
    hashes = {f.name:sha256(f.read_bytes()).hexdigest() for f in OUT.iterdir()}
    assert sum(f.stat().st_size for f in OUT.iterdir()) < 450_000_000
    prior.save(OUT/"end.json",dict(sha=sha,counts=counts,seconds=monotonic()-start,files=hashes))


def diagnose(sha, kind):
    """Replay exactly the failed input. Never supply a replacement training label."""
    import ctypes as ct
    folder = OUT.parent/"diagnosis"
    folder.mkdir(exist_ok=True)
    save = folder/(kind+".json")
    assert not save.exists()
    fixed = prior.load(OUT/"batch4.json","6e807ddc257473f9b28e25e460d33ddab0e629ba24dfee42129229855bdb49ef")
    k = audit.read(OUT/"config.json")["train"][24]
    assert k=="116790001-11504-1-column-3"
    _,man,files = prior.source()
    first = prior.load(prior.OLD/(k+".json"),files[k+".json"])["end"]
    x = prev.unpack(fixed["choices"][k][0])
    path = prior.CURRENT_ENGINE if kind=="original" else folder/("detail.dll" if kind=="detail" else "engine.dll")
    if kind!="original":
        assert audit.read(folder/"original.json")["key"]==k
    dll = load_library(path)
    record = dict(sha=sha,source=fixed["sha"],key=k,i=0,engine=sha256(path.read_bytes()).hexdigest(),
                  action=sha256(x.tobytes()).hexdigest(),steps=2)
    with Environment(dll,116790001,168,occupancy=True) as env:
        assert prior.snapshot(env)==man["initial"]["116790001"]
        y = prior.matrix(man,k)
        env.validate_layout(y)
        assert not env.step(y)
        assert prior.snapshot(env)==first
        env.validate_layout(x)
        try:
            t = prev.check_step(env,first,x)
        except RuntimeError as exc:
            if str(exc)!="simulation DLL error -2":
                raise
            record["error"]=str(exc)
            if kind!="original":
                dll.rebuild120_exception.restype = ct.c_char_p
                record["message"] = dll.rebuild120_exception().decode()
            # The partially advanced clock is only a locator, never a label.
            record["partial_time"]=env.risk()["time"]
        else:
            record["complete"]=t
    prior.save(save,record)
    print({k:v for k,v in record.items() if k!="complete"})


if __name__=="__main__":
    args = sys.argv[1:]
    if not __debug__ or args not in (["rebuild120"],["rebuild120","original"],["rebuild120","diagnostic"],["rebuild120","detail"]):
        raise ValueError("requires rebuild120")
    timer = Timer(2280, lambda: os._exit(124))
    timer.daemon = True
    timer.start()
    try:
        git = shutil.which("git") or r"C:\tool\Git\Git\cmd\git.exe"
        subprocess.run([git,"diff","--quiet","HEAD","--","training","simulation/native",
                        "tests/verify_rebuild*.py","tests/gradient_rebuild117.py",
                        "tests/report_rebuild119.py","research/REBUILD120/PROTOCOL.md"],check=True)
        sha = subprocess.check_output([git,"rev-parse","HEAD"],text=True).strip()
        if len(args)==2:
            diagnose(sha,args[1])
        else:
            run(sha)
    finally:
        timer.cancel()
