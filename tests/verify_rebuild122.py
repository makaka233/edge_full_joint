"""One isolated, paired graph-policy comparison through training.deployment."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from threading import Timer
from time import monotonic

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_rebuild119 import base, prior, v, Environment, read_catalog, load_library
from training.environment import read_routes
from training.graph_attention import Actor, state

ROOT = Path("runs/results/REBUILD122")
DLL = ROOT.parent/"REBUILD121/exact.dll"
START = monotonic()
WIDTHS = (32, 16, 8, 4, 2)
PAIRS = {}
COUNT = 0


def write(name, obj):
    (ROOT/name).write_text(json.dumps(obj, allow_nan=False), encoding="utf8")
    assert sum(p.stat().st_size for p in ROOT.iterdir() if p.is_file()) < 490000000


@lru_cache(16)
def plans(caps):
    plan = v.tree_plan(list(range(32)), caps)
    return [{key: x for key, x in plan.items() if key[1] == w} for w in WIDTHS]


def split(active, layer, u, rng):
    mask = np.zeros_like(active)
    bits = 0.
    for kids, fl, fr in layer.values():
        rows = active[:, kids[0][0]]
        if not rows.any():
            continue
        groups = [tuple(k for k in g if rows[k]) for g in v.GROUPS]
        ix = tuple(slice(len(g)+1) if g else 0 for g in groups)
        scores = np.stack([u[:, part].mean(1) for part in kids])
        factors = [v.factor(g, scores) for g in groups if g]
        mats = [f[0] for f in factors]
        a, b = fl[ix], fr[ix]
        flat, part = v.draw(a*v.split_weights(mats, b), rng)
        bits += part
        lc = np.unravel_index(flat, a.shape)
        flat, part = v.draw(v.given_left(mats, lc, b), rng)
        bits += part
        rc = np.unravel_index(flat, b.shape)
        for g, factor, l, r in zip(filter(bool, groups), factors, lc, rc):
            mat, weights, lookup, states = factor
            ids = lookup[l*len(mat)+r]
            j, part = v.draw(weights[ids], rng)
            bits += part
            for cols, chosen in zip(kids, states[ids[j]].reshape(2, -1)):
                mask[np.ix_(g, cols)] = chosen[:, None]
    return mask, bits


def decision(net, ctx, caps, rng=None, action=None):
    encoded = net.encode(ctx)
    active = np.ones((22, 32), bool)
    logps, components, errors = [], [], []
    for width, layer in zip(WIDTHS, plans(caps)):
        u, gate = net(encoded, torch.from_numpy(active), width)
        if action is None:
            m, _ = v.draw(gate.softmax(0).detach().numpy(), rng)
            active, bits = split(active, layer, u[m].detach().numpy(), rng)
            components.append(m)
        else:
            active = action.reshape(22, -1, width//2).any(2).repeat(width//2, 1)
        assert active.any(1).all()
        lp = torch.stack([base.tree_logp(active, scores, layer) for scores in u])
        if action is None:
            errors.append(abs(lp[m].item()+bits*np.log(2)))
            assert errors[-1] < 1e-8
        logps.append(torch.logsumexp(gate.log_softmax(0)+lp, 0))
    x = np.ascontiguousarray(active, np.uint8)
    assert (x.T @ v.NEED <= caps).all()
    total = torch.stack(logps).sum()
    assert torch.isfinite(total) and total <= 1e-9
    return x, total, dict(mix=components, error=max(errors, default=0.),
                          layers=[float(t.detach()) for t in logps])


def counterexample(net, cat, routes):
    """Condition on one of two sites per row. Swap only the overlap incidence."""
    import verify_rebuild113 as ex
    caps, fixed, old, _, _ = ex.example(cat, routes)
    fixed[0, 26] = fixed[20, 30] = 1
    opts = [[29, 31], [25, 27]]
    for i in opts[0]:
        for j in opts[1]:
            x = fixed.copy()
            x[1, i] = x[21, j] = 1
            assert (x.T @ v.NEED <= caps).all()
    ids = [26*32+29, 26*32+31, 30*32+25, 30*32+27]
    r = net.route
    torch.testing.assert_close(r[ids[:2]] @ r[ids[2:]].T, torch.eye(2))
    rewired = r.clone()
    rewired[ids[2:]] = r[ids[:1:-1]]
    frame = np.zeros(157)
    frame[:32] = cat.nodes[:, 0]
    frame[32:96] = caps.T.ravel()
    frame[112:156] = cat.stages[:, 3:5].T.ravel()
    obs = np.zeros(13160)
    obs[6144:6848] = old.ravel()
    ctx = state(obs, 8, frame, 1)
    ctx[4].requires_grad_()
    encoded = net.encode(ctx)
    # Real first level reads remote links, before any position is excluded.
    logits, _ = net(encoded, torch.ones(22, 32, dtype=torch.bool), 32)
    contrast = logits[0, 1, :16].mean()-logits[0, 1, 16:].mean()
    grad, = torch.autograd.grad(contrast, ctx[4], retain_graph=True)
    active = torch.tensor(fixed, dtype=torch.bool)
    active[1, opts[0]] = active[21, opts[1]] = True
    out = []
    for incidence in (r, rewired):
        u, gate = net(encoded, active, 4, incidence)
        # Restricted categorical splits, two parents, one shared latent.
        a = u[:, 1, opts[0]].softmax(1)
        b = u[:, 21, opts[1]].softmax(1)
        p = torch.einsum("m,mi,mj->ij", gate.softmax(0), a, b)
        torch.testing.assert_close(p.sum(), torch.tensor(1.))
        out.append(p.detach().numpy())
    delta = np.abs(out[1]-out[0]).sum()/2
    assert (delta == 0) == (net.kind == "cut")
    # Reverse the storage order of the physical links, together with attributes.
    torch.testing.assert_close(net.shared(torch.ones(22, 32, 32), r),
                               net.shared(torch.ones(22, 32, 32), r.flip(1)))
    return dict(tables=[a.tolist() for a in out], tv=delta, covariance=np.linalg.det(out[0]),
                root_link_grad=grad.tolist(), root_seen=int((grad.abs() > 1e-12).sum()))


def check(env, x, t, prev, seed):
    env.validate_layout(x)
    assert not env.step(x)
    s = prior.snapshot(env)
    r, f = s["report"], s["risk"]
    assert not r["done"] and t*7200 < r["time"] <= (t+1)*7200
    assert f["reason"] in (0, 1, 2, 3) and f["area"] >= prev
    if f["reason"] & 1:
        np.testing.assert_allclose(f["area"], 4436208000, rtol=1e-8)
    if f["reason"] & 2:
        np.testing.assert_allclose(f["high"], 3600, atol=1e-5)
    if not f["reason"]:
        assert r["time"] == (t+1)*7200
        np.testing.assert_array_equal(env.observe()[0][6144:6848].reshape(22, 32), x)
        np.testing.assert_allclose(900*sum(s["occupancy"]), f["area"]-prev, rtol=1e-7, atol=.001)
        paired((seed, t, "full"), [s["frame"], s["arrivals"], s["audit"]["fingerprint"]])
    return dict(risk=f, report=r, fingerprint=s["audit"]["fingerprint"], parts=s["parts"],
                peak=s["peak"], shared=s["shared"])


def paired(key, values):
    digest = sha256(json.dumps(values).encode()).hexdigest()
    assert PAIRS.setdefault(key, digest) == digest


def batch(dll, pool, net, init, seeds):
    global COUNT
    rows, traces = [], []
    start = monotonic()
    with ExitStack() as stack:
        envs = [stack.enter_context(Environment(dll, seed, 168, occupancy=True)) for seed in seeds]
        for seed in seeds:
            rows.append(dict(seed=seed, steps=[]))
            traces.append([])
        for t in range(2):
            jobs = []
            for env, seed, row, trace in zip(envs, seeds, rows, traces):
                if t and row["steps"][0]["risk"]["reason"]:
                    continue
                obs, valid = env.observe()
                frame = env.resources()
                paired((seed, t, "start"), [frame.tolist(), obs[:valid*256].tolist()])
                ctx = state(obs, valid, frame, t)
                caps = tuple(map(tuple, frame[32:96].reshape(2, 32).T.astype(int)))
                with torch.no_grad():
                    rng = np.random.default_rng([122, init, seed, t])
                    x, lp, info = decision(net, ctx, caps, rng)
                trace.append((ctx, caps, x, lp.item()))
                prev = row["steps"][-1]["risk"]["area"] if t else 0.
                COUNT += 1
                assert COUNT <= 580
                fut = pool.submit(check, env, x, t, prev, seed)
                stack.callback(fut.result)
                jobs.append((row, fut, dict(info, packed=np.packbits(x).tobytes().hex(),
                                           counts=x.sum(1).tolist(), lp=lp.item())))
            for row, fut, details in jobs:
                row["steps"].append(dict(details, **fut.result()))
    for row in rows:
        row["F"] = int(bool(row["steps"][-1]["risk"]["reason"]))
    print(net.kind, init, seeds[0], "F", sum(r["F"] for r in rows), "calls", COUNT,
          "seconds", round(monotonic()-START, 2), "batch", round(monotonic()-start, 2), flush=True)
    return rows, traces


def update(net, opt, rows, traces):
    # Other independent trajectories provide a constant baseline.
    failure = np.array([r["F"] for r in rows])
    gradients = []
    params = list(net.parameters())
    errors = []
    for f, path in zip(failure, traces):
        net.zero_grad(set_to_none=True)
        for ctx, caps, x, ref in path:
            _, lp, _ = decision(net, ctx, caps, action=x)
            errors.append(abs(lp.item()-ref))
            assert errors[-1] < 1e-8
            lp.backward()
        gradients.append(torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).flatten()
                                    for p in params]))
    g = torch.stack(gradients)
    def direction(y, z):
        return (torch.as_tensor((y-y.mean())/(len(y)-1)) @ z)
    d = direction(failure, g)
    assert torch.isfinite(g).all()
    norm = d.norm().item()
    a, b = direction(failure[::2], g[::2]), direction(failure[1::2], g[1::2])
    cos = float(a @ b/(a.norm()*b.norm())) if a.norm()*b.norm() > 0 else None
    opt.zero_grad(set_to_none=True)
    if norm:
        for p, chunk in zip(params, d.split([p.numel() for p in params])):
            p.grad = chunk.view_as(p)
        torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        opt.step()
    delta = []
    with torch.no_grad():
        for path in traces:
            for ctx, caps, x, ref in path:
                _, lp, _ = decision(net, ctx, caps, action=x)
                delta.append(lp.item()-ref)
    return dict(norm=norm, cosine=cos, delta=delta, error=max(errors),
                score_norm=g.norm(dim=1).tolist())


def main():
    assert __debug__ and sys.argv[1:] == ["rebuild122"]
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    torch.use_deterministic_algorithms(True)
    git = shutil.which("git") or r"C:\tool\Git\Git\cmd\git.exe"
    sha = subprocess.check_output([git, "rev-parse", "HEAD"], text=True).strip()
    digest = sha256(DLL.read_bytes()).hexdigest()
    assert digest == "21a3d0924df34234f5c147efacd2aed5795c61ac2ffa0a792c8b1e977591af2f"
    dll = load_library(DLL)
    cat, routes = read_catalog(dll), read_routes(dll)
    np.testing.assert_array_equal(cat.stages[:, 6:], v.NEED)
    assert v.check_small(v.codes()) == [24, 11]
    manifest = dict(sha=sha, dll=digest, torch=torch.__version__, numpy=np.__version__, runs={})
    assert not (ROOT/"manifest.json").exists()
    write("manifest.json", manifest)
    test = list(range(122790101, 122790109))
    with ThreadPoolExecutor(max_workers=8) as pool:
        for init in (12201, 12202):
            for arm in ("gat", "cut", "dot"):
                key = f"{arm}-{init}"
                torch.manual_seed(init)
                net = Actor(cat, routes, arm)
                opt = torch.optim.Adam(net.parameters(), lr=.0003)
                stats = dict(params=sum(p.numel() for p in net.parameters()),
                             before=counterexample(net, cat, routes), updates=[])
                manifest["runs"][key] = stats
                write("manifest.json", manifest)
                before, _ = batch(dll, pool, net, init, test)
                write(key+"-pre.json", before)
                if arm == "gat" and init == 12201:
                    repeat, _ = batch(dll, pool, net, init, test[:2])
                    assert repeat == before[:2]
                    write("repeat.json", repeat)
                    spread = np.std([r["steps"][-1]["risk"]["area"] for r in before])
                    assert spread > 0 and (ROOT/(key+"-pre.json")).stat().st_size < 5000000
                    print("repeat OK", spread, flush=True)
                for step in range(4):
                    seeds = list(range(122790001+8*step, 122790009+8*step))
                    rows, traces = batch(dll, pool, net, init, seeds)
                    write(f"{key}-train{step}.json", rows)
                    stats["updates"].append(update(net, opt, rows, traces))
                    write("manifest.json", manifest)
                torch.save(net.state_dict(), ROOT/(key+".pt"))
                stats["after"] = counterexample(net, cat, routes)
                after, _ = batch(dll, pool, net, init, test)
                write(key+"-post.json", after)
                manifest.update(seconds=monotonic()-START, calls=COUNT)
                write("manifest.json", manifest)
    write("pairs.json", {str(k): v for k, v in PAIRS.items()})
    print("complete", COUNT, monotonic()-START, flush=True)


if __name__ == "__main__":
    guard = Timer(3600, lambda: os._exit(124))
    guard.start()
    try:
        main()
    finally:
        guard.cancel()
