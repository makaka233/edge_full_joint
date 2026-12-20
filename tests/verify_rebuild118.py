"""REBUILD118. Paired second actions with a fixed policy. No policy update."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from threading import Timer
from time import monotonic
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_rebuild115 as v
import verify_rebuild117 as prior
from gradient_rebuild117 import tree_logp, column_logp
from training.environment import read_catalog, load_library, Environment

ROOT = Path("runs/results/REBUILD118")
OUT = ROOT/"r1"


def select(rows):
    rng = np.random.default_rng(11801)
    result = {}
    for seed in sorted({r["seed"] for r in rows.values()}):
        for mode in ["tree", "column"]:
            avail = sorted(k for k,r in rows.items() if r["seed"] == seed and
                           r["mode"] == mode and not r["risk"])
            high = [k for k in avail if rows[k]["pending"] >= 73350]
            other = [k for k in avail if k not in high]
            for k in high:
                result[k] = "high"
            for hit, n in [(True, 3), (False, 4)]:
                pool = [k for k in other if rows[k]["hit"] == hit]
                for k in rng.choice(pool, n, replace=False):
                    result[str(k)] = "low" if hit else "middle"
    assert len(result) == 96 and list(result.values()).count("high") == 40
    return result


def obs(cat, caps, t, old):
    frame = np.array(t["frame"])
    nodes, stages = cat.nodes.copy(), cat.stages.copy()
    nodes[:, 0] = frame[:32]
    stages[:, 3:5] = frame[112:156].reshape(2,22).T
    a = v.observation(type(cat)(nodes, cat.links, stages), caps).numpy()
    hist = np.zeros((24,32,8,3))
    hist[:8,:,:,0] = np.array(t["arrivals"]).reshape(8,32,8)
    hist[:8,:,:,1] = np.log1p(np.array(t["occupancy"]).reshape(8,32,8))/10
    hist[:8,:,:,2] = 1.
    tags = stages[:,0].astype(int)
    a[:,:,:72] = hist.transpose(2,1,0,3).reshape(8,32,72)[tags]
    remaining = np.log1p(np.maximum(0, t["residual"][:64])).reshape(2,32)/10
    a[:,:,81] = remaining[0]
    a[:,:,82] = old
    a[:,:,83] = 1.
    a[:,:,85] = remaining[1]
    assert np.isfinite(a).all()
    return torch.from_numpy(a)


def design(dll, rows, man, files, sha):
    chosen = select(rows)
    code = v.codes()
    assert v.check_small(code) == [24, 11]
    opts = {c:v.options(c) for c in v.CAP}
    cat = read_catalog(dll)
    nets, plans, firsts, plans_out = {}, {}, {}, {}
    for init in (11501, 11502, 11503, 11504):
        torch.manual_seed(init)
        nets[init] = v.Sites().eval()
    calls = backs = 0
    errors, params, positions, scores = [], [], [], []
    rng = np.random.default_rng(11802)
    for key, level in chosen.items():
        seed, init, rev, mode, j = key.split("-")
        order = list(range(32))[::1-2*int(rev)]
        label = key+".json"
        t = firsts[key] = prior.load(prior.OLD/label, files[label])["end"]
        old = prior.matrix(man, key)
        frame = np.array(t["frame"])
        caps = list(map(tuple, frame[32:96].reshape(2, 32).T.astype(int)))
        ck = (tuple(caps),rev,mode)
        if ck not in plans:
            plans[ck] = (v.tree_plan(order, caps) if mode=="tree" else v.column_plan(order,caps,opts))
        plan = plans[ck]
        net = nets[int(init)]
        calls += 1
        assert calls <= 96
        u = net(obs(cat, caps, t, old))
        raw = u.detach().numpy()
        scores.append(raw)
        draw = v.tree_sampler(order,plan,raw) if mode=="tree" else v.column_sampler(plan,raw,code)
        def lp(x, s):
            return tree_logp(x,s,plan) if mode=="tree" else column_logp(x,s,plan,code)
        stream = np.random.default_rng([11803,int(seed),int(init),int(rev),int(mode=="tree"),int(j)])
        choices = []
        for _ in range(4):
            x,bits = draw(stream)
            x = np.ascontiguousarray(x, dtype=np.uint8)
            assert x.any(1).all() and (x.T @ v.NEED <= caps).all()
            p = lp(x, u)
            err = abs(-p.item()/np.log(2)-bits)
            assert err < 1e-8
            backs += 1
            assert backs <= 384
            du,*d = torch.autograd.grad(p,(u,*net.parameters()),retain_graph=True)
            a, b = du.numpy().ravel(), torch.cat([z.flatten() for z in d]).numpy()
            assert np.isfinite(a).all() and np.isfinite(b).all() and abs(a.sum()-b[-1])<1e-9
            with torch.no_grad():
                direction = torch.tensor(rng.normal(size=u.shape))
                delta = 1.e-5*direction
                approx = (lp(x,u+delta)-lp(x,u-delta)).item()/2.e-5
                fd = abs(approx-(du*direction).sum().item())
                assert fd < 1.e-6
            params.append(b)
            positions.append(a)
            errors.append((err,fd))
            choices.append(dict(bits=bits, packed=np.packbits(x).tobytes().hex()))
        plans_out[key] = dict(level=level, choices=choices)
    assert (calls,backs) == (96,384)
    with (OUT/"scores.npz").open("xb") as f:
        np.savez(f, sha=sha, keys=list(chosen), param=params, positions=positions,
                 scores=scores, errors=errors)
    prior.save(OUT/"design.json", dict(sha=sha, source=prior.HASH, engine=prior.ENGINE,
               torch=str(torch.__version__), numpy=np.__version__, actions=plans_out,
               forward=calls, backward=backs, errors=np.max(errors,0).tolist()))
    return firsts, plans_out


def collect(sha):
    start = monotonic()
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    rows, man, files = prior.source()
    assert str(torch.__version__) == man["torch"] and np.__version__ == man["numpy"]
    dll = load_library()
    OUT.mkdir(parents=True, exist_ok=False)
    firsts, plan = design(dll, rows, man, files, sha)
    print("frozen",len(plan),round(monotonic()-start,1),flush=True)
    tasks = [(k,i) for k in plan for i in range(4)]
    assert len(tasks)*2 == 768

    def replay(index):
        k, i = tasks[index]
        seed = rows[k]["seed"]
        b = plan[k]["choices"][i]["packed"]
        x = np.unpackbits(np.frombuffer(bytes.fromhex(b),np.uint8)).reshape(22,32)
        first = firsts[k]
        with Environment(dll, seed, 168, occupancy=True) as env:
            assert prior.snapshot(env) == man["initial"][str(seed)]
            y = prior.matrix(man,k)
            env.validate_layout(y)
            assert not env.step(y)
            assert prior.snapshot(env) == first
            env.validate_layout(x)
            assert not env.step(x)
            t = prior.snapshot(env)
            r, risk = t["report"],t["risk"]
            assert not r["done"] and 7200 < r["time"] <= 14400 and risk["reason"] in (0,1,2,3)
            assert risk["area"] >= first["risk"]["area"]
            if risk["reason"] & 1:
                np.testing.assert_allclose(risk["area"],4436208000,rtol=1e-8)
            if risk["reason"] & 2:
                np.testing.assert_allclose(risk["high"],3600,atol=.00001)
            if not risk["reason"]:
                assert r["time"] == 14400
                np.testing.assert_array_equal(env.observe()[0][6144:6848].reshape(22,32),x)
                assert round(900*sum(t["arrivals"])) == r["arrived"]-first["report"]["arrived"]
                np.testing.assert_allclose(900*sum(t["occupancy"]),
                     risk["area"]-first["risk"]["area"],rtol=1e-7,atol=.001)
        return dict(key=k, i=i, sha=sha, first=files[k+".json"], end=t)

    refs = {}
    with ThreadPoolExecutor(8) as pool:
        for lo in [0]+list(range(4,len(tasks),8)):
            ix = range(lo,min(len(tasks),4 if not lo else lo+8))
            for j, rec in zip(ix,pool.map(replay,ix)):
                t = rec["end"]
                key = (rows[rec["key"]]["seed"],t["report"]["time"])
                ident = [t["audit"][f] for f in ("counts","marks","fingerprint")]
                if not t["risk"]["reason"]:
                    ident.extend([t["arrivals"],t["frame"]])
                assert refs.setdefault(key,ident) == ident
                prior.save(OUT/(rec["key"]+"-next"+str(rec["i"])+".json"),rec)
            if not lo:
                assert sum(f.stat().st_size for f in OUT.iterdir()) < 15_000_000
            print("pairs",j+1,round(monotonic()-start,1),flush=True)
    hashes={f.name:sha256(f.read_bytes()).hexdigest() for f in OUT.iterdir()}
    assert len(hashes)==386
    prior.save(OUT/"end.json",dict(sha=sha,files=hashes,seconds=monotonic()-start,steps=768))


def main():
    if not __debug__ or len(sys.argv)!=3 or sys.argv[1]!="rebuild118":
        raise ValueError("requires rebuild118 and a phase")
    git = shutil.which("git") or r"C:\tool\Git\Git\cmd\git.exe"
    sha = subprocess.check_output([git,"rev-parse","HEAD"],text=True).strip()
    subprocess.run([git,"diff","--quiet","HEAD","--","training","simulation/native",__file__,
                    "tests/verify_rebuild*.py","tests/gradient_rebuild117.py",
                    "tests/value_rebuild118.py","research/REBUILD118/PROTOCOL.md"],check=True)
    if sys.argv[2]=="collect":
        collect(sha)
    elif sys.argv[2]=="value":
        from value_rebuild118 import fit
        fit(sha)
    else:
        raise ValueError("unknown phase")


if __name__=="__main__":
    watchdog = Timer(1550 if sys.argv[-1]=="collect" else 210,lambda:os._exit(124))
    watchdog.daemon = True
    watchdog.start()
    try:
        main()
    finally:
        watchdog.cancel()
