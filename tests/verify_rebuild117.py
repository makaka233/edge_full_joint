"""REBUILD117. Matched replays and frozen policy checks. Called from training.deployment."""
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_rebuild116 import ROOT as OLD, ENGINE, snapshot, load_library, Environment, CURRENT_ENGINE

OUT = Path("runs/results/REBUILD117")
HASH = "3337522629754a7adfeb970a679df07463e78ec087110d04384f3239a99d4f3f"


def load(f, h):
    raw = f.read_bytes()
    assert sha256(raw).hexdigest() == h
    return json.loads(raw)


def save(f, obj):
    raw = json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    assert len(raw) < 1_000_000
    with f.open("xb") as stream:
        stream.write(raw)


def source():
    data = load(OLD.parent/"r1-summary.json", HASH)
    end = load(OLD/"end.json", data["source"])
    manifest = load(OLD/"manifest.json", end["files"]["manifest.json"])
    assert manifest["engine"] == ENGINE == sha256(CURRENT_ENGINE.read_bytes()).hexdigest()
    assert manifest["sha"] == end["sha"] == data["sha"]
    rows = {"-".join(str(v[k]) for k in ("seed", "init", "rev", "mode", "j")): v
            for v in data["rows"]}
    assert len(rows) == 384 and rows.keys() == manifest["actions"].keys()
    return rows, manifest, end["files"]


def matrix(manifest, key):
    packed = manifest["actions"][key]["packed"]
    return np.unpackbits(np.frombuffer(bytes.fromhex(packed), np.uint8)).reshape(22, 32)


def physical(sha):
    start = monotonic()
    rows, man, files = source()
    dll = load_library()
    pairs = {}
    for a, r in sorted(rows.items()):
        if not r["risk"] and r["pending"] >= 73350:
            prefix = a.rsplit("-", 1)[0]
            pairs[a] = min(k for k, s in rows.items() if k.startswith(prefix+"-") and s["hit"])
    assert len(pairs) == 40 and len(set(pairs.values())) == 28
    tasks = list(dict.fromkeys((x, y) for a, b in pairs.items() for x, y in [(a, a), (a, b), (b, b)]))
    assert 6+2*len(tasks) <= 240
    root = OUT/"r2"
    pilot = sys.argv[2] == "pilot"
    if pilot:
        original = json.loads((OUT/"r1/design.json").read_bytes())
        assert original["tasks"] == list(map(list, tasks)) and original["pairs"] == pairs
        root.mkdir(parents=True, exist_ok=False)
        save(root/"design.json", dict(sha=sha, pairs=pairs, engine=ENGINE, source=HASH, tasks=tasks))
    else:
        assert json.loads((root/"pilot.json").read_bytes())["sha"] == sha

    def branch(i):
        a, b = tasks[i]
        seed = rows[a]["seed"]
        assert seed == rows[b]["seed"]
        baseline = load(OLD/(a+".json"), files[a+".json"])["end"]
        with Environment(dll, seed, 168, occupancy=True) as env:
            assert snapshot(env) == man["initial"][str(seed)]
            for j, label in enumerate([a, b]):
                x = matrix(man, label)
                assert sha256(x.tobytes()).hexdigest() == rows[label]["hash"]
                env.validate_layout(x)
                assert not env.step(x)
                t = snapshot(env)
                r, risk = t["report"], t["risk"]
                assert not r["done"]
                if j == 0:
                    assert t == baseline and not risk["reason"] and r["time"] == 7200
                    continue
                assert 7200 < r["time"] <= 14400
                assert risk["area"] >= baseline["risk"]["area"] and risk["reason"] in (0, 1, 2, 3)
                if risk["reason"] & 1:
                    np.testing.assert_allclose(risk["area"], 4436208000, rtol=1e-8)
                if risk["reason"] & 2:
                    np.testing.assert_allclose(risk["high"], 3600, atol=1e-5)
                if not risk["reason"]:
                    assert r["time"] == 14400
                    np.testing.assert_array_equal(env.observe()[0][6144:6848].reshape(22, 32), x)
                    assert round(900*sum(t["arrivals"])) == r["arrived"]-baseline["report"]["arrived"]
                    np.testing.assert_allclose(900*sum(t["occupancy"]),
                                               risk["area"]-baseline["risk"]["area"], rtol=1e-7, atol=.001)
            return dict(sha=sha, a=a, b=b, first=files[a+".json"], end=t)

    refs = {}
    def check(i, rec):
        t = rec["end"]
        key = (rows[rec["a"]]["seed"], t["report"]["time"])
        a = t["audit"]
        ident = [a[k] for k in ("counts", "marks", "fingerprint")]
        if not t["risk"]["reason"]:
            ident.extend([t["arrivals"], t["frame"]])
        assert refs.setdefault(key, ident) == ident
        f = root/f"{i:03}.json"
        if not pilot and i < 3:
            assert rec["sha"] == sha and rec["end"] == json.loads(f.read_bytes())["end"]
        else:
            save(f, rec)

    if not pilot:
        for i in range(3):
            check(i, json.loads((root/f"{i:03}.json").read_bytes()))
    with ThreadPoolExecutor(max_workers=4) as pool:
        for lo in ([0] if pilot else range(3, len(tasks), 4)):
            idx = range(lo, min(len(tasks), 3 if lo == 0 else lo+4))
            for i, result in zip(idx, pool.map(branch, idx)):
                check(i, result)
            print("matched", i+1, "/", len(tasks), round(monotonic()-start, 1), flush=True)
    if pilot:
        assert json.loads((root/"000.json").read_bytes())["end"] == json.loads((OUT/"r1/000.json").read_bytes())["end"]
        save(root/"pilot.json", dict(sha=sha, seconds=monotonic()-start))
        return
    hashes = {p.name: sha256(p.read_bytes()).hexdigest() for p in root.iterdir()}
    assert len(hashes) == len(tasks)+2
    save(root/"end.json", dict(sha=sha, files=hashes, calls=2*len(tasks), earlier_max=6,
                               seconds=monotonic()-start))


def main():
    if not __debug__ or len(sys.argv) != 3 or sys.argv[1] != "rebuild117":
        raise ValueError("requires rebuild117 and a phase")
    git = shutil.which("git") or r"C:\tool\Git\Git\cmd\git.exe"
    sha = subprocess.check_output([git, "rev-parse", "HEAD"], text=True).strip()
    subprocess.run([git, "diff", "--quiet", "HEAD", "--", "simulation/native", "training",
                    "tests/verify_rebuild90.py", "tests/verify_rebuild115.py", "tests/verify_rebuild116.py",
                    "tests/gradient_rebuild117.py", __file__, str(CURRENT_ENGINE),
                    "research/REBUILD117/PROTOCOL.md"], check=True)
    if sys.argv[2] in ("physical", "pilot"):
        physical(sha)
    elif sys.argv[2] == "gradient":
        from gradient_rebuild117 import verify
        verify(sha)
    else:
        raise ValueError("unknown phase")


if __name__ == "__main__":
    timer = Timer({"pilot": 70, "physical": 875, "gradient": 420}[sys.argv[-1]], lambda: os._exit(124))
    timer.daemon = True
    timer.start()
    try:
        main()
    finally:
        timer.cancel()
