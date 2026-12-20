"""Read the running engine's static catalog, never create or advance an environment."""
from collections import Counter
import csv
import ctypes as ct
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training.environment import DoublePtr, load_library, read_catalog, read_routes

ENGINE = Path("tests/fixtures/rebuild62/engine.dll")
NATIVE = Path("simulation/native")
SHA = "6e36c06b4cfe6f3526ca449078aacb1c033e13acba779da86e2db7129d10fe3f"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def values(src, tag):
    terms = src.split(tag, 1)[1].split("{", 1)[1].split("};", 1)[0]
    return [float(x) for x in re.findall(r"-?(?:\d+(?:\.\d*)?|\.\d+)", terms)]


def csv_text(rows):
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerows(rows)
    return buf.getvalue()


def audit():
    if not __debug__:
        raise ValueError("enable assertions")
    assert digest(ENGINE) == SHA
    dll = load_library(ENGINE)
    cat = read_catalog(dll)
    incidence = read_routes(dll)
    sec = np.empty((32, 32))
    mbps = np.empty(104)
    dll.fast_paths.restype = None
    dll.fast_paths.argtypes = [DoublePtr, DoublePtr]
    dll.fast_paths(sec.ctypes.data_as(DoublePtr), mbps.ctypes.data_as(DoublePtr))
    src = (NATIVE/"scenario.hpp").read_text(encoding="utf-8")
    np.testing.assert_array_equal(cat.nodes[:, 0], values(src, "double CPU[32]"))
    np.testing.assert_array_equal(cat.links[:, 2], mbps)
    np.testing.assert_array_equal(mbps, np.array(values(src, "mbps ="))*.8)
    for j, tag in enumerate(("WORK", "INPUT", "OUTPUT", "STAGE_RAM", "STAGE_SSD"), 3):
        np.testing.assert_array_equal(cat.stages[:, j], values(src, f"double {tag}[STAGE_COUNT]"))
    assert np.array_equal(cat.stages[:, 0], np.repeat(range(8), [2, 3, 3, 3, 3, 3, 3, 2]))
    for i, (s, p, length, w, b, out, ram, ssd) in enumerate(cat.stages):
        if p:
            assert cat.stages[i-1, 5] == b
        if p+1 == length:
            assert out == .001024
    lens = np.array(values(src, "ROUTE_L[32][32]"), int).reshape(32, 32)
    route = np.array(values(src, "ROUTE[32][32][6]"), int).reshape(32, 32, 6)
    links = [["link_id", "source", "destination", "Mbit_per_second"]]
    for e, triplet in enumerate(cat.links):
        links.append([e, *map(int, triplet)])
    paths = [["source", "destination", "hops", "ordered_nodes", "ordered_link_ids", "idle_seconds_per_Mbit"]]
    for i, j in np.ndindex(32, 32):
        hops = int(lens[i, j])
        ids = route[i, j, :hops].tolist()
        assert (route[i, j, hops:] == -1).all()
        assert sorted(ids) == np.flatnonzero(incidence[i, j]).tolist()
        nodes = [i]
        for e in ids:
            assert cat.links[e, 0] == nodes[-1]
            nodes.append(int(cat.links[e, 1]))
        assert nodes[-1] == j
        assert abs(sec[i, j]-sum(1/mbps[e] for e in ids)) < 1e-14
        paths.append([i, j, hops, " ".join(map(str, nodes)), " ".join(map(str, ids)), f"{sec[i,j]:.12g}"])

    demand = (NATIVE/"demand.hpp").read_text(encoding="utf-8")
    people = np.array(values(demand, "int population[]"), int)
    pref = np.array(values(demand, "preference[4][5]")).reshape(4, 5)
    equipment = np.array(values(demand, "int devices[4][2][3]"), int).reshape(4, 2, 3)
    np.testing.assert_allclose(pref.sum(1), 1)
    assert "human_wait=14." in demand and "{1./8,1./6,1./16}" in demand
    base = np.column_stack((people[:, None]*.30/14*pref, 4*equipment.sum(1)/[8,6,16]))
    assert abs(base.sum()-122.25) < 1e-10
    assert list(4*equipment.sum((0,1))) == [136,96,228]
    prof = (NATIVE/"resource_profile.hpp").read_text(encoding="utf-8")
    groups = np.array(values(prof.split("#ifdef REBUILD47_CAPACITY", 1)[1], "Group groups[]"), int).reshape(7,3)
    cap = np.repeat(groups[:, 1:], groups[:, 0], axis=0)
    metas, frames = {}, {}
    for i, r in [(94,1), (97,2), (103,1)]:
        p = Path(f"runs/results/REBUILD{i}/r{r}/manifest.json")
        manifest = json.loads(p.read_bytes())
        metas[str(i)] = digest(p)
        assert manifest["engine"] == SHA and manifest["horizon"] == 168
        for seed, item in manifest["design"].items():
            f = item["start"]["frame"]
            assert len(f) == 157 and frames.setdefault(seed, f) == f
            assert sorted(zip(f[32:64], f[64:96])) == sorted(map(tuple,cap))
            assert all(.85 <= c/b <= 1.15 for c,b in zip(f[:32],cat.nodes[:, 0]))
            assert all(.85 <= v <= 1.15 for v in f[96:104]) and all(.90 <= v <= 1.10 for v in f[104:112])
            for k, (s, pos, size, work, b, *_) in enumerate(cat.stages):
                alpha, beta = f[96+int(s)], f[104+int(s)]
                fixed = .000512 if pos+1 == size else 0
                assert abs(f[112+k]-work*alpha*beta) < 1e-12
                assert abs(f[134+k]-(b if not pos else fixed+(b-fixed)*alpha)) < 1e-12
            assert f[156] == min(f[112:134])
    assert len(frames) == 12
    csvs = {"LINKS.csv":csv_text(links), "ROUTES.csv":csv_text(paths)}
    git = shutil.which("git") or r"C:\tool\Git\Git\cmd\git.exe"
    return dict(analysis_sha=subprocess.check_output([git, "rev-parse", "HEAD"],text=True).strip(),
                engine_sha=SHA, manifests=metas, seeds=sorted(frames),
                source={p.as_posix():digest(p) for p in [*sorted(NATIVE.glob("*.hpp")),
                        NATIVE/"native_exact.cpp", NATIVE/"native_api.cpp", Path("training/environment.py")]},
                cpu=cat.nodes[:,0].astype(int).tolist(), capacity=groups.tolist(),
                total=cap.sum(0).tolist(), stages=cat.stages.tolist(), rates=base.tolist(),
                rates_by_service=base.sum(0).tolist(), rates_by_region=base.sum(1).tolist(),
                equipment=equipment.tolist(), preference=pref.tolist(), people=people.tolist(),
                hops=np.bincount(lens.ravel()).tolist(), link_counts=dict(Counter(map(int,mbps))),
                csv_hashes={k:hashlib.sha256(v.encode()).hexdigest() for k,v in csvs.items()}), csvs


if __name__ == "__main__":
    report, tables = audit()
    for name, data in tables.items():
        assert (Path("research/REBUILD108")/name).read_text(encoding="utf-8") == data
    print(json.dumps(report, sort_keys=True, allow_nan=False, indent=2))
