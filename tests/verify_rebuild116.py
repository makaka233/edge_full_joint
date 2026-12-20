"""REBUILD116. Frozen first-action samples and two-hour physical observations."""
from collections import Counter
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

from training.environment import Environment, load_library, read_catalog, CURRENT_ENGINE
sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_rebuild115 as v
from verify_rebuild90 import snapshot

ROOT = Path("runs/results/REBUILD116/r1")
SEEDS = tuple(range(116790001, 116790005))
NETS = (11501, 11502, 11503, 11504)
METHODS = ("tree", "column")
ENGINE = "3b6c3633dd11c191914e28bfaea718643b6d1845c8042b4791f82059b57e072d"


def save(name, obj):
    raw = json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    assert len(raw) < 980_000
    with (ROOT/name).open("xb") as f:
        f.write(raw)


def design(dll):
    cat = read_catalog(dll)
    np.testing.assert_array_equal(cat.stages[:, 6:], v.NEED)
    opts, code = {cap: v.options(cap) for cap in v.CAP}, v.codes()
    nets = {}
    for key in NETS:
        torch.manual_seed(key)
        nets[key] = v.Sites().eval()
    initial, actions, scores = {}, {}, {}
    calls = 0
    for seed in SEEDS:
        with Environment(dll, seed, 168, occupancy=True) as env:
            start = initial[seed] = snapshot(env)
            assert not start["report"]["arrived"] and not start["report"]["time"]
            frame = np.array(start["frame"])
            caps = list(map(tuple, frame[32:96].reshape(2, 32).T.astype(int)))
            assert Counter(caps) == v.CAP
            nodes, stages = cat.nodes.copy(), cat.stages.copy()
            nodes[:, 0] = frame[:32]
            stages[:, 3:5] = frame[112:156].reshape(2, 22).T
            obs = v.observation(type(cat)(nodes, cat.links, stages), caps)
            scores[seed] = {}
            for net, model in nets.items():
                calls += 1
                assert calls <= 16
                with torch.no_grad():
                    u = model(obs).numpy()
                assert np.isfinite(u).all()
                scores[seed][net] = u.tolist()
            for rev in (0, 1):
                order = list(range(32))[::1-2*rev]
                tp, cp = v.tree_plan(order, caps), v.column_plan(order, caps, opts)
                for net in NETS:
                    u = np.array(scores[seed][net])
                    for m, method in enumerate(METHODS):
                        draw = v.tree_sampler(order, tp, u) if not m else v.column_sampler(cp, u, code)
                        rng = np.random.default_rng([seed, rev, m, net])
                        for j in range(6):
                            assert len(actions) < 384
                            x, bits = draw(rng)
                            x = np.ascontiguousarray(x, dtype=np.uint8)
                            env.validate_layout(x)
                            assert x.any(1).all() and (x.T @ v.NEED <= caps).all()
                            assert np.isfinite(bits) and bits > 0
                            actions[seed, net, rev, method, j] = dict(bits=bits,
                                packed=np.packbits(x).tobytes().hex())
            assert start == snapshot(env)
    assert calls == 16 and len(actions) == 384
    return initial, scores, actions


def label(k):
    return "-".join(map(str, k))


def run(dll, initial, key, action):
    x = np.unpackbits(np.frombuffer(bytes.fromhex(action["packed"]), np.uint8)).reshape(22, 32)
    with Environment(dll, key[0], 168, occupancy=True) as env:
        assert snapshot(env) == initial
        env.validate_layout(x)
        done = env.step(x)
        end = snapshot(env)
        r, risk = end["report"], end["risk"]
        assert not done and not r["done"] and 0 < r["time"] <= 7200 and r["arrived"] > 0
        assert risk["reason"] in (0, 1, 2, 3)
        if risk["reason"] & 1:
            np.testing.assert_allclose(risk["area"], 4436208000, rtol=1e-8)
        if risk["reason"] & 2:
            np.testing.assert_allclose(risk["high"], 3600, atol=1e-5)
        if not risk["reason"]:
            assert r["time"] == 7200 and round(900*sum(end["arrivals"])) == r["arrived"]
            np.testing.assert_allclose(900*sum(end["occupancy"]), risk["area"], rtol=1e-7, atol=.001)
            np.testing.assert_array_equal(env.observe()[0][6144:6848].reshape(22, 32), x)
    return end


def main():
    if not __debug__ or sys.argv[1:] != ["rebuild116"]:
        raise ValueError("use python -B -m training.deployment rebuild116")
    start = monotonic()
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    git = shutil.which("git") or r"C:\tool\Git\Git\cmd\git.exe"
    sha = subprocess.check_output([git, "rev-parse", "HEAD"], text=True).strip()
    subprocess.run([git, "diff", "--quiet", "HEAD", "--", "simulation/native", "training",
                    "tests/verify_rebuild90.py", "tests/verify_rebuild115.py", __file__,
                    str(CURRENT_ENGINE), "research/REBUILD116/PROTOCOL.md"], check=True)
    assert sha256(CURRENT_ENGINE.read_bytes()).hexdigest() == ENGINE
    ROOT.mkdir(parents=True, exist_ok=False)
    dll = load_library()
    initial, scores, actions = design(dll)
    save("manifest.json", dict(sha=sha, engine=ENGINE, torch=torch.__version__, numpy=np.__version__,
         initial=initial, scores=scores, actions={label(k): a for k, a in actions.items()}))
    print("design frozen", len(actions), flush=True)
    refs, prior = {}, {}
    count = 0
    with ThreadPoolExecutor(4) as pool:
        def batch(net, rev, method, j, replay=False):
            nonlocal count
            assert count+4 <= 388
            tasks = {}
            for seed in SEEDS:
                key = (seed, net, rev, method, j)
                count += 1
                tasks[key] = count, pool.submit(run, dll, initial[seed], key, actions[key])
            values = []
            for key, (call, future) in tasks.items():
                seed = key[0]
                end = future.result()
                name = label(key) + ("-repeat" if replay else "") + ".json"
                save(name, dict(call=call, sha=sha, key=key, repeat=replay, end=end))
                if replay:
                    assert prior[key] == end
                elif j == 0 and net == NETS[0] and not rev and method == "tree":
                    prior[key] = end
                if end["risk"]["reason"]:
                    values.append("risk"+str(end["risk"]["reason"]))
                else:
                    a = end["audit"]
                    ident = (a["counts"], a["marks"], a["fingerprint"], end["arrivals"], end["frame"])
                    assert refs.setdefault(seed, ident) == ident
                    values.append(round(end["risk"]["area"]/a["marks"], 4))
            print(count, net, rev, method, j, replay, values, round(monotonic()-start, 1), flush=True)
        for j in range(6):
            for net in NETS:
                for rev in (0, 1):
                    for method in METHODS:
                        batch(net, rev, method, j)
                        if count == 4:
                            batch(net, rev, method, j, True)
                        if count == 20:
                            assert len(prior) == 4
                            size = sum(f.stat().st_size for f in ROOT.iterdir())
                            assert size < 20_000_000
                            print("pilot", len(refs), "full-window references", size, "bytes", flush=True)
    assert count == 388
    files = {f.name: sha256(f.read_bytes()).hexdigest() for f in ROOT.iterdir()}
    assert len(files) == 389
    save("end.json", dict(sha=sha, count=count, elapsed=monotonic()-start, files=files))


if __name__ == "__main__":
    timer = Timer(1480, lambda: os._exit(124))
    timer.daemon = True
    timer.start()
    try:
        main()
    finally:
        timer.cancel()
