"""Paired environment acceptance. Run from the project root, never train."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agents.deployment.feasibility import Feasibility
from agents.deployment.inference import sample
from agents.deployment.model import AgentD
from training.environment import Environment, load_library, read_catalog

ROOT = Path("runs/results/REBUILD09")
SEEDS = (41, 42, 10072, 10043)
POLICY = (20000, 20001)


def fixtures():
    # Row order is stage 1..22. Node numbers are zero based.
    hosts = [
        [7, 19], [6, 11], [10, 17], [3, 18], [2, 12],
        [22, 29], [5, 21], [22, 29], [2, 12], [4, 13], [10, 17],
        [7, 19], [22, 29], [15, 23], [0, 8, 16], [1, 9, 20],
        [0, 16, 28], [24, 27], [26, 31, 14], [25, 30], [8, 28], [8, 28],
    ]
    base = np.zeros((22, 32), dtype=np.uint8)
    for row, nodes in zip(base, hosts, strict=True):
        row[nodes] = 1
    # Swap locations only between identical machines.
    remote = base.copy()
    for u, v in [(26, 1), (31, 6), (24, 0), (27, 3), (25, 4), (30, 5)]:
        remote[:, [u, v]] = remote[:, [v, u]]
    two = base.copy()
    two[18, 14] = 0
    one = two.copy()
    one[18, 31] = 0
    multi = one.copy()
    for stage in (2, 4, 7, 10, 14, 16):
        row = multi[stage-1]
        row[np.flatnonzero(row)[1:]] = 0
    # All S7 intermediate images from node 5 traverse link 1 (300 Mbps).
    # Move stage 7 away so the origin CPU can handle the nominal 9.6 Gcycles/s.
    link = base.copy()
    link[17, :] = 0
    link[17, 5] = 1
    link[6, 5], link[6, 27] = 0, 1
    return dict(base=base, remote=remote, two=two, one=one, multi=multi, link=link)


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def prepare(folder, dll):
    cat = read_catalog(dll)
    check = Feasibility(cat.nodes[:, 1:], cat.stages[:, 6:])
    assert list(cat.nodes.sum(0)) == [384, 704, 4608]
    np.testing.assert_allclose(cat.stages[:, 6:].sum(0), [156.5, 179.5])
    np.testing.assert_allclose(np.bincount(cat.stages[:, 0].astype(int), cat.stages[:, 3]),
                               [.4, .9, .6, .6, 1.3, 1, 1.3, .05])
    cases = fixtures()
    for layout in cases.values():
        check.validate(layout)
    cases["base"].tofile(folder / "base.bin")
    subprocess.run([ROOT / "verify.exe", folder / "base.bin"], check=True)
    torch.set_num_threads(1)
    torch.manual_seed(20261216)
    model = AgentD(cat, feedback=True, center=True).eval()
    with Environment(dll, SEEDS[0], 2) as env:
        obs = env.observe()
    for seed in POLICY:
        result = sample(obs, model, np.random.default_rng(seed), check)
        cases[f"d{seed}"] = result["decision"]["layout"]
    for name, layout in cases.items():
        check.validate(layout)
        layout.tofile(folder / f"{name}.bin")
    files = [ROOT / name for name in ("engine.exe", "engine.dll", "verify.exe")]
    files.extend(sorted(folder.glob("*.bin")))
    write(folder / "manifest.json", dict(
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        seeds=SEEDS, names=list(cases)))
    return cases


def boundary(dll, folder, layout):
    # Counted as period 1 of base/41. Continue only from the restored state.
    state = folder / "base-41.state"
    with Environment(dll, 41, 2) as live, Environment(dll, 41, 2) as resumed:
        assert not live.step(layout)
        report = live.report()
        assert report.pending > 0 and report.time == 7200
        live.save(state)
        resumed.restore(state)
        assert report == resumed.report()
        a, n = live.observe()
        b, m = resumed.observe()
        assert n == m == 8
        np.testing.assert_equal(a, b)
        assert round(a[:2048].sum()*900) == report.arrived
        write(folder / "boundary.json", asdict(report))
    return state


def check_rows(rows, restored):
    assert rows and len(rows) <= 3-int(restored)
    for row in rows:
        assert sum(row["by_service"]) == row["arrived"]
        assert sum(row["done_by_service"]) == row["completed"]
        assert row["arrived"]-row["completed"] == row["pending"]
        assert row["peak"] >= row["pending"] >= 0
        assert row["marks"] >= row["arrived"]
        assert max(row["cpu_max"], row["link_max"]) <= 1+1e-8
        assert np.isclose(sum(row["delay_by_service"]), row["delay_sum_s"], rtol=1e-9)
        pending = np.subtract(row["by_service"], row["done_by_service"])
        assert np.all(pending >= 0) and np.all(pending[5:] <= [136, 96, 228])
    assert rows[-1]["time_s"] <= 21600
    if rows[-1]["mean_s"] is not None:
        assert rows[-1]["pending"] == 0
        assert rows[-1]["time_s"] >= 14400
    return rows[-1]


def run(folder, dll, cases):
    start = time.monotonic()
    state = boundary(dll, folder, cases["base"])

    def execute(pair):
        name, seed = pair
        if time.monotonic()-start >= 1200:
            return
        path = folder / f"{name}-{seed}.jsonl"
        cmd = [ROOT / "engine.exe", "--seed", str(seed), "--periods", "2",
               "--tail-periods", "1", "--matrix", folder / f"{name}.bin", "--out", path]
        if pair == ("base", 41):
            cmd.extend(["--resume", state])
        with path.with_suffix(".log").open("w") as log:
            code = subprocess.run(cmd, stdout=log, stderr=log).returncode
        if code not in (0, 4):
            raise RuntimeError((pair, code))
        print(name, seed, code, round(time.monotonic()-start, 2), flush=True)

    with ThreadPoolExecutor(max_workers=8) as pool:
        for seed in SEEDS:
            list(pool.map(execute, [(name, seed) for name in cases]))
    write(folder / "elapsed.json", time.monotonic()-start)


def summarize(name, records):
    # Pool sums and cohort sizes, since slower layouts change arrival counts.
    counts = np.sum([r["by_service"] for r in records], axis=0)
    delay = np.sum([r["delay_by_service"] for r in records], axis=0)
    print(name, "requests", counts.sum(), "ms", round(1000*delay.sum()/counts.sum(), 3),
          "requests/s", round(counts.sum()/(14400*len(records)), 3),
          "peak", max(r["peak"] for r in records),
          "service ms", np.round(1000*delay/counts, 2).tolist())


def verify(folder):
    manifest = json.loads((folder / "manifest.json").read_text())
    for name, digest in manifest["sha256"].items():
        p = (folder if name.endswith(".bin") else ROOT) / name
        assert hashlib.sha256(p.read_bytes()).hexdigest() == digest
    assert manifest["seeds"] == list(SEEDS)
    assert manifest["names"] == list(fixtures()) + [f"d{seed}" for seed in POLICY]
    complete = {name: [] for name in manifest["names"]}
    for seed in SEEDS:
        marks = set()
        for name in manifest["names"]:
            path = folder / f"{name}-{seed}.jsonl"
            if not path.exists():
                print(name, seed, "not started")
                continue
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            last = check_rows(rows, (name, seed) == ("base", 41))
            start_area = 0
            if (name, seed) == ("base", 41):
                saved = json.loads((folder / "boundary.json").read_text())
                start_area = saved["delay"]+saved["age"]
            expected = [14400] if start_area else [7200, 14400]
            assert all(row["seed"] == seed for row in rows)
            assert [row["time_s"] for row in rows if row["time_s"] <= 14400] == expected
            assert all(row["marks"] == last["marks"] and row["fingerprint"] == last["fingerprint"]
                       and row["by_service"] == last["by_service"] for row in rows if row["time_s"] >= 14400)
            assert np.isclose(start_area+sum(r["step_area_s"] for r in rows),
                              last["delay_sum_s"]+last["unfinished_age_s"], rtol=1e-10)
            marks.add((last["marks"], last["fingerprint"]))
            if last["mean_s"] is not None:
                complete[name].append(last)
            print(name, seed, last["mean_s"], last["arrived"], last["peak"])
        assert len(marks) <= 1, "external opportunity streams differ"
    for name, records in complete.items():
        if len(records) == len(SEEDS):
            summarize(name, records)
        else:
            print(name, "incomplete", len(records), "of", len(SEEDS))
    if any(len(records) != len(SEEDS) for records in complete.values()):
        raise SystemExit(4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["run", "verify"])
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("checks require assertions")
    if args.mode == "run":
        args.folder.mkdir(exist_ok=False)
        library = load_library(ROOT / "engine.dll")
        run(args.folder, library, prepare(args.folder, library))
    verify(args.folder)
