"""REBUILD123. One paired development comparison with frozen REBUILD122 controls."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from math import fsum
from pathlib import Path
from threading import Timer
from time import monotonic
import os
import json
import shutil
import subprocess
import sys
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_rebuild122 as prev
from training.deployment_feedback import outcome, feedback, NOMINAL

ROOT = prev.ROOT.parent/"REBUILD123"
SOURCES = {}
T0 = monotonic()


def write(name, x):
    (ROOT/name).write_text(json.dumps(x, allow_nan=False), encoding="utf8")
    assert sum(p.stat().st_size for p in ROOT.iterdir()) < 190_000_000


def old(name):
    path = prev.ROOT/name
    digest = sha256(path.read_bytes()).hexdigest()
    evidence = Path("research/REBUILD122/EVIDENCE.md").read_text(encoding="utf8")
    assert any(f"[{name}]" in line and digest in line for line in evidence.splitlines())
    SOURCES[name] = digest
    if name.endswith(".pt"):
        return torch.load(path, weights_only=True)
    return json.loads(path.read_bytes())


def historical():
    root = ROOT.parent/"REBUILD97/r2"
    ref = (root/"end.json").read_bytes()
    assert sha256(ref).hexdigest() == "c272a508d26c9253bf477742f445eae9bcc5ee2ace753c3aad4465c5f148bc5b"
    cases = {}
    for seed in range(90000001, 90000005):
        for arm in "BVX":
            key = f"{seed}-{arm}.jsonl"
            b = (root/key).read_bytes()
            assert sha256(b).hexdigest() == json.loads(ref)["files"][key]
            steps = [json.loads(line)["end"] for line in b.splitlines()]
            z = outcome(steps, 168)
            assert z.status in ("risk", "settled")
            assert len(z.rewards) == min(168, len(steps))
            recovered = -NOMINAL*fsum(z.rewards)
            np.testing.assert_allclose(recovered, z.area, atol=1e-5, rtol=1e-12)
            if z.status == "settled":
                np.testing.assert_allclose(recovered, steps[-1]["report"]["delay"], rtol=1e-8)
                assert outcome(steps[:-1], 168).failure is None
            cases[key] = dict(status=z.status, reason=z.reason, delay=z.delay, n=z.arrivals,
                              obs=z.area, size=len(z.rewards), err=abs(recovered-z.area),
                              tail=z.area-steps[167]["risk"]["area"] if len(steps)>168 else None)
    return cases


def audit122():
    results = {}
    for init in (12201, 12202):
        for kind in ("gat", "cut", "dot"):
            for j in range(4):
                k = f"{kind}-{init}-train{j}.json"
                rows = old(k)
                batch = [outcome(r["steps"], 2) for r in rows]
                for row, z in zip(rows, batch):
                    assert row["F"] == z.failure
                mode, weights = feedback(batch)
                results[k] = dict(mode=mode, weights=weights.tolist(), samples=[
                    dict(seed=r["seed"], f=z.failure, steps=len(z.increments),
                         seconds=z.area/z.arrivals if z.status == "window" else None,
                         elapsed=z.area, pending=z.pending, first=r["steps"][0]["report"]["pending"],
                         rewards=z.rewards)
                    for r, z in zip(rows, batch)])
                if mode == "window":
                    a = np.array([o.area for o in batch])
                    m = np.array([o.arrivals for o in batch], dtype=float)
                    pairs = np.outer(a, m)-np.outer(m, a)
                    np.testing.assert_allclose(weights, pairs.sum(1)/(56*(2*NOMINAL)**2), atol=1e-12)
    return results


def update(model, optimizer, rows, traces):
    outcomes = [outcome(r["steps"], 2) for r in rows]
    mode, w = feedback(outcomes)
    assert all(o.failure == r["F"] for o, r in zip(outcomes, rows))
    if mode == "risk":
        # Preserve the exact arithmetic order and Adam state of the control.
        result = prev.update(model, optimizer, rows, traces)
    elif mode in ("empty", "stop"):
        result = dict(norm=0., error=0.)
    else:
        assert mode == "window"
        err = []
        params = list(model.parameters())
        gradients = []
        for path in traces:
            optimizer.zero_grad(set_to_none=True)
            for ctx, caps, x, ref in path:
                _, lp, _ = prev.decision(model, ctx, caps, action=x)
                err.append(abs(lp.item()-ref))
                assert err[-1] < 1e-8
                lp.backward()
            gradients.append(torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).flatten()
                                        for p in params]))
        g = torch.stack(gradients)
        d = torch.as_tensor(w) @ g
        assert torch.isfinite(g).all() and torch.isfinite(d).all()
        norm = d.norm().item()
        optimizer.zero_grad(set_to_none=True)
        if norm:
            for p, chunk in zip(params, d.split([p.numel() for p in params])):
                p.grad = chunk.view_as(p)
            torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            optimizer.step()
        delta = []
        with torch.no_grad():
            for path in traces:
                for ctx, caps, x, ref in path:
                    _, lp, _ = prev.decision(model, ctx, caps, action=x)
                    delta.append(lp.item()-ref)
        result = dict(norm=norm, error=max(err), delta=delta)
    return dict(mode=mode, weights=w.tolist(), **result)


def collect(dll, pool, net, init, seeds):
    assert prev.COUNT + len(seeds)*2 <= 264
    rows, traces = prev.batch(dll, pool, net, init, seeds)
    for row in rows:
        assert outcome(row["steps"], 2).failure == row["F"]
    return rows, traces


def run():
    assert __debug__ and sys.argv[1:] == ["rebuild123"]
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    torch.use_deterministic_algorithms(True)
    git = shutil.which("git") or r"C:\tool\Git\Git\cmd\git.exe"
    version = subprocess.check_output([git, "rev-parse", "HEAD"], text=True).strip()
    reference = old("manifest.json")
    assert reference["sha"] == "cc0b7a19536a0567867006d376b79f5e8f1d155e"
    assert reference["dll"] == sha256(prev.DLL.read_bytes()).hexdigest()
    results = dict(sha=version, dll=reference["dll"], sources=SOURCES, training={})
    assert not (ROOT/"manifest.json").exists()
    write("historical.json", historical())
    write("feedback122.json", audit122())
    write("manifest.json", results)
    print("historical accounting OK", flush=True)
    dll = prev.load_library(prev.DLL)
    cat, routes = prev.read_catalog(dll), prev.read_routes(dll)
    np.testing.assert_array_equal(cat.stages[:, 6:], prev.v.NEED)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for init in (12201, 12202):
            key = f"gat-{init}"
            ref = prev.Actor(cat, routes, "gat")
            ref.load_state_dict(old(key+".pt"))
            replay, _ = collect(dll, pool, ref, init, [122790101, 122790102])
            assert replay == old(key+"-post.json")[:2]
            write(key+"-replay.json", replay)
            torch.manual_seed(init)
            model = prev.Actor(cat, routes, "gat")
            optimizer = torch.optim.Adam(model.parameters(), lr=.0003)
            training = results["training"][key] = []
            changed = False
            for step in range(4):
                seeds = list(range(122790001+step*8, 122790009+step*8))
                rows, traces = collect(dll, pool, model, init, seeds)
                name = f"{key}-train{step}.json"
                if not changed:
                    assert rows == old(name)
                write(name, rows)
                record = update(model, optimizer, rows, traces)
                record["reproduced"] = not changed
                if not changed and record["mode"] == "risk":
                    prior = reference["runs"][key]["updates"][step]
                    assert all(record[k] == prior[k] for k in prior)
                changed |= record["mode"] == "window"
                training.append(record)
                write("manifest.json", results)
            torch.save(model.state_dict(), ROOT/(key+".pt"))
            for arm, policy in (("risk", ref), ("both", model)):
                rows = []
                for start in (123790001, 123790009):
                    new, _ = collect(dll, pool, policy, init, list(range(start, start+8)))
                    rows.extend(new)
                write(f"{key}-{arm}.json", rows)
            results.update(calls=prev.COUNT, seconds=monotonic()-T0)
            write("manifest.json", results)
    write("pairs.json", {str(k): v for k, v in prev.PAIRS.items()})
    results.update(complete=True, seconds=monotonic()-T0)
    write("manifest.json", results)
    print("complete", prev.COUNT, results["seconds"], flush=True)


if __name__ == "__main__":
    timer = Timer(1200, lambda: os._exit(124))
    timer.start()
    try:
        run()
    finally:
        timer.cancel()
