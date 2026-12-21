"""REBUILD119: single-boundary, paired updates of disposable policy copies."""
from collections import defaultdict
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
import verify_rebuild118 as base
from verify_rebuild118 import prior, v, Environment, read_catalog, load_library

ROOT = Path("runs/results/REBUILD119/r1")
SOURCE = "bc4465bdf9d3e81aafbf33a5247e01047023c60a1cac5e7eeeb8f929adb031c1"
ARMS = ("one", "raw", "ppo")


def unpack(choice):
    return np.unpackbits(np.frombuffer(bytes.fromhex(choice["packed"]), np.uint8)).reshape(22, 32)


def parts(x, u, item, code):
    plan = item["plan"]
    if item["tree"]:
        return torch.stack([base.tree_logp(x, u, {k: split}) for k, split in plan.items()])
    left = v.ALL
    logs = []
    for n, masks, subsets, future in plan:
        allowed = subsets if future[-1] else subsets[future[code[left & ~masks]]]
        z = torch.as_tensor(allowed) @ u[:, n]
        logs.append(torch.as_tensor(x[:, n], dtype=u.dtype) @ u[:, n] - torch.logsumexp(z, 0))
        left &= ~int(x[:, n] @ v.BITS)
        assert future[code[left]]
    assert not left
    return torch.stack(logs)


def sample(item, u, code):
    raw = u.detach().numpy()
    plan, order = item["plan"], item["order"]
    draw = (v.tree_sampler(order, plan, raw) if item["tree"]
            else v.column_sampler(plan, raw, code))
    stream = np.random.default_rng(item["stream"])
    result = []
    for _ in range(4):
        a, bits = draw(stream)
        x = np.ascontiguousarray(a, dtype=np.uint8)
        assert x.any(1).all() and (x.T @ v.NEED <= item["caps"]).all()
        assert abs(bits + parts(x, u, item, code).sum().item()/np.log(2)) < 1e-8
        result.append(dict(packed=np.packbits(x).tobytes().hex(), bits=bits))
    return result


def check_step(env, first, x):
    env.validate_layout(x)
    assert not env.step(x)
    t = prior.snapshot(env)
    r, risk = t["report"], t["risk"]
    assert not r["done"] and 7200 < r["time"] <= 14400 and risk["reason"] in (0, 1, 2, 3)
    assert risk["area"] >= first["risk"]["area"]
    if risk["reason"] & 1:
        np.testing.assert_allclose(risk["area"], 4436208000, rtol=1e-8)
    if risk["reason"] & 2:
        np.testing.assert_allclose(risk["high"], 3600, atol=.00001)
    if not risk["reason"]:
        assert r["time"] == 14400
        np.testing.assert_array_equal(env.observe()[0][6144:6848].reshape(22, 32), x)
        assert round(900*sum(t["arrivals"])) == r["arrived"]-first["report"]["arrived"]
        np.testing.assert_allclose(900*sum(t["occupancy"]), risk["area"]-first["risk"]["area"],
                                   rtol=1e-7, atol=.001)
    return t


def run(sha):
    start = monotonic()
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    end = prior.load(base.OUT/"end.json", SOURCE)
    files = end["files"]
    old = prior.load(base.OUT/"design.json", files["design.json"])
    assert old["torch"] == str(torch.__version__) and old["numpy"] == np.__version__
    rows, man, first_hash = prior.source()
    assert old["engine"] == prior.ENGINE
    path = base.OUT/"scores.npz"
    assert sha256(path.read_bytes()).hexdigest() == files[path.name]
    with np.load(path) as f:
        keys, scores, gradients = f["keys"].tolist(), f["scores"], f["param"]
    assert keys == list(base.select(rows))
    gradients = gradients.reshape(96, 4, -1)
    dll = load_library()
    cat, code = read_catalog(dll), v.codes()
    opts = {c: v.options(c) for c in v.CAP}
    plans, data, groups, refs = {}, {}, defaultdict(list), {}
    pilots = {}
    count = dict(forward=0, backward=0, updates=0)
    ROOT.mkdir(parents=True, exist_ok=False)

    def forward(net, item):
        count["forward"] += 1
        assert count["forward"] <= 1200
        return net(item["obs"])

    def reference(seed, t):
        ident = [t["audit"][n] for n in ("counts", "marks", "fingerprint")]
        if not t["risk"]["reason"]:
            ident.extend([t["arrivals"], t["frame"]])
        assert refs.setdefault((seed, t["report"]["time"]), ident) == ident

    for j, k in enumerate(keys):
        sid, init, rev, mode, idx = k.split("-")
        seed, tree = int(sid), mode == "tree"
        test = seed >= 116790003
        if test:
            pilots.setdefault((seed, mode), k)
        g = init + "-" + mode
        groups[g].append(k)
        name = k + ".json"
        t = prior.load(prior.OLD/name, first_hash[name])["end"]
        caps = list(map(tuple, np.array(t["frame"][32:96]).reshape(2, 32).T.astype(int)))
        order = list(range(32))[::1-2*int(rev)]
        pkey = (tuple(caps), rev, mode)
        if pkey not in plans:
            plans[pkey] = v.tree_plan(order, caps) if tree else v.column_plan(order, caps, opts)
        choices = old["actions"][k]["choices"]
        flags = []
        for i in range(4):
            label = k + f"-next{i}.json"
            rec = prior.load(base.OUT/label, files[label])
            assert rec["key"] == k and rec["i"] == i and rec["first"] == first_hash[name]
            reference(seed, rec["end"])
            flags.append(int(bool(rec["end"]["risk"]["reason"])))
        a = np.array(flags, float)
        item = data[k] = dict(test=test, tree=tree, seed=seed, caps=caps, first=t, order=order,
                              stream=[11803, seed, int(init), int(rev), int(tree is False), int(idx)],
                              plan=plans[pkey], obs=base.obs(cat, caps, t, prior.matrix(man, k)),
                              matrices=[unpack(c) for c in choices], grad=gradients[j])
        if not test:
            item["adv"] = torch.tensor((a.sum()-4*a)/3)
        torch.manual_seed(int(init))
        with torch.no_grad():
            u = forward(v.Sites().eval(), item)
            np.testing.assert_array_equal(u.numpy(), scores[j])
            assert sample(item, u, code) == choices
            item["logs"] = torch.stack([parts(x, u, item, code) for x in item["matrices"]])
    assert len(groups) == 8 and len(pilots) == 4 and sum(e["test"] for e in data.values()) == 42

    def replay(task):
        k, arm, i = task
        item = data[k]
        x = item["matrices"][i] if arm == "old" else unpack(actions[k][arm][i])
        with Environment(dll, item["seed"], 168, occupancy=True) as env:
            assert prior.snapshot(env) == man["initial"][str(item["seed"])]
            y = prior.matrix(man, k)
            env.validate_layout(y)
            assert not env.step(y)
            assert prior.snapshot(env) == item["first"]
            return check_step(env, item["first"], x)

    actions = defaultdict(dict)
    for k in pilots.values():
        name = k + "-next0.json"
        assert replay((k, "old", 0)) == prior.load(base.OUT/name, files[name])["end"]
    print("preflight", list(pilots.values()), monotonic()-start, flush=True)

    history, logs = {}, {}
    for g, members in sorted(groups.items()):
        train = [k for k in members if not data[k]["test"]]
        assert train and len(train) < len(members)
        torch.manual_seed(int(g.split("-")[0]))
        initial = v.Sites().eval()

        def update(net, arm):
            net.zero_grad(set_to_none=True)
            size = 4*len(train)
            objective = 0.
            for k in train:
                it = data[k]
                u = forward(net, it)
                count["backward"] += 4
                assert count["backward"] <= 2400
                score = torch.stack([parts(x, u, it, code) for x in it["matrices"]])
                ratio = (score-it["logs"]).sum(1).exp()
                terms = ratio*it["adv"]
                if arm == "ppo":
                    terms = torch.minimum(terms, ratio.clamp(.8, 1.2)*it["adv"])
                loss = terms.sum()/size
                assert torch.isfinite(loss)
                objective += loss.item()
                loss.backward()
            grad = torch.cat([p.grad.flatten() for p in net.parameters()])
            if arm == "one":
                reference_grad = sum(data[k]["adv"].numpy() @ data[k]["grad"] for k in train)/size
                np.testing.assert_allclose(grad.numpy(), reference_grad, atol=1e-9, rtol=1e-8)
            norm = grad.norm().item()
            assert np.isfinite(norm)
            count["updates"] += 1
            assert count["updates"] <= 128
            with torch.no_grad():
                for p in net.parameters():
                    p.add_(p.grad, alpha=.01*min(1., 1.5/max(norm, 1e-16)))
            return dict(obj=objective, norm=norm)

        one = deepcopy(initial)
        trace = history[g] = {"one": [update(one, "one")]}
        models = {"one": one}
        for arm in ARMS[1:]:
            models[arm] = net = deepcopy(one)
            trace[arm] = [update(net, arm) for _ in range(3)]
        with torch.no_grad():
            for arm, net in models.items():
                torch.save(net.state_dict(), ROOT/(g+"-"+arm+".pt"))
                for k in members:
                    it = data[k]
                    u = forward(net, it)
                    changes = torch.stack([parts(x, u, it, code) for x in it["matrices"]])-it["logs"]
                    assert torch.isfinite(changes).all()
                    logs[k+"-"+arm] = changes.numpy()
                    if it["test"]:
                        actions[k][arm] = sample(it, u, code)
        print("fit", g, count, monotonic()-start, flush=True)
    assert count == dict(forward=762, backward=1512, updates=56)
    np.savez(ROOT/"changes.npz", **logs)
    tasks = [(k, arm, i) for k in keys if k in actions for i in range(4) for arm in ARMS]
    assert len(tasks) == 504
    prior.save(ROOT/"design.json", dict(sha=sha, source=SOURCE, engine=old["engine"],
               pilots=list(pilots.values()), count=count, history=history, actions=actions))
    with ThreadPoolExecutor(8) as pool:
        for i in range(0, len(tasks), 8):
            batch = tasks[i:i+8]
            for (k, arm, j), t in zip(batch, pool.map(replay, batch)):
                reference(data[k]["seed"], t)
                prior.save(ROOT/(k+f"-{arm}{j}.json"), dict(key=k, arm=arm, i=j, end=t, sha=sha))
            if i == 0:
                assert sum(f.stat().st_size for f in ROOT.iterdir()) < 7_000_000
            print("paired", i+8, round(monotonic()-start, 1), flush=True)
    files = {f.name: sha256(f.read_bytes()).hexdigest() for f in ROOT.iterdir()}
    assert len(files) == 530
    prior.save(ROOT/"end.json", dict(sha=sha, count=count, files=files, steps=1016,
                                    seconds=monotonic()-start))


if __name__ == "__main__":
    if not __debug__ or sys.argv[1:] != ["rebuild119"]:
        raise ValueError("requires rebuild119")
    timer = Timer(1770, lambda: os._exit(124))
    timer.daemon = True
    timer.start()
    try:
        git = shutil.which("git") or r"C:\tool\Git\Git\cmd\git.exe"
        subprocess.run([git, "diff", "--quiet", "HEAD", "--", "training", "simulation/native",
                        "tests/verify_rebuild*.py", "tests/gradient_rebuild117.py",
                        "research/REBUILD119/PROTOCOL.md"], check=True)
        run(subprocess.check_output([git, "rev-parse", "HEAD"], text=True).strip())
    finally:
        timer.cancel()
