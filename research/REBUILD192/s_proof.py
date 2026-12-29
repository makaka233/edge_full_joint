"""Independent REBUILD192 S probe. No policy update and no changes to the production engine.

python -B -m research.REBUILD192.s_proof --run s_proof_a
python -B -m pytest -q -p no:cacheprovider tests/test_s_proof192.py

One process with one CPU. Only isolated prefix replays use frozen actions.
No saved model or training data. Timings are small engineering samples.
"""
import argparse
import ctypes as C
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

from research.REBUILD192 import s_benchmark as ref
from research.REBUILD192.s_entropy import single_core
from simulation.catalog192 import AP, B, M, BUS, draw, key, provision
from simulation.world192 import SRC, OUT, STEP
from training.management192 import config
from training.run192 import write
from training.speed192 import equal, read, sha

ROOT = SRC.parents[1]
PROBE = SRC/"experimental/s_proof.hpp"
MODES = ("legacy", "race", "scored", "playback")
MICRO, PRESSURE, COST = 19298041, 19298042, 19298043
STREAM = "race-proof-v1"
require = ref.require

API = """
EXPORT int e192_proof_begin(World* w, int mode, int arm, const int* tape, u64 n) {
    try {
        if(w->frame || w->terminal) throw std::runtime_error("late mode selection");
        w->probe.begin(mode,arm,tape,n);
        return 0;
    } catch(const std::exception& e) {error=e.what(); return -1;}
}
EXPORT int e192_proof_counts(World* w, u64* a) {
    if(!w->terminal) return -1;
    a[0]=w->probe.decisions;
    a[1]=w->probe.ties;
    return 0;
}
EXPORT int e192_proof_shorten(World* w, double limit) {
    // World.branch(end=...) copies the physical state. The observer's
    // horizon is metadata, not part of the production world's clock.
    if(w->terminal || w->probe.mode!=SProof::scored || !(limit>w->now && limit<w->ss.cutoff)) return -1;
    w->ss.cutoff=limit;
    return 0;
}
"""


def generate():
    # SScore already implements the causal area clock and exact free-action
    # score. Preserve it. Legacy mode must still match the standard binary.
    source = ref.instrument().decode()
    hooks = [
        ('#include "experimental/s_score.hpp"', '#include "experimental/s_proof.hpp"'),
        ('    SScore ss;', '    SScore ss;\n    SProof probe;'),
        ('        const u64 event=policy^mix(j.key*M+j.i);\n        const double u=uniform(event);',
         '        probe.start(p.size());'),
        ('        int choice=int(u*p.size());\n        ss.prepare(p.size(),weights);',
         '''        const bool legacy=probe.mode==SProof::legacy, score=probe.mode==SProof::scored;
        int choice=legacy ? int(uniform(policy^mix(j.key*M+j.i))*p.size()) : 0;
        if(!legacy && !weights) throw std::runtime_error("S weights missing");
        if(score) ss.prepare(p.size(),weights);'''),
        ('        if(weights && p.size()>1){', '        if(weights && p.size()>1 && probe.mode!=SProof::playback){'),
        ('ss.bank[c].h[h]=hidden;', 'if(score) ss.bank[c].h[h]=hidden;'),
        ('''                double g=s-std::log(-std::log(uniform(policy^mix((j.key*M+j.i)*u64(n)+node))));
                ss.observe(c,x,s);
                if(g>best){best=g;choice=c;}++c;''',
         '''                if(legacy){
                    double g=s-std::log(-std::log(uniform(policy^mix((j.key*M+j.i)*u64(n)+node))));
                    if(g>best){best=g;choice=c;}
                } else probe.logits[c]=s;
                if(score) ss.observe(c,x,s);
                ++c;'''),
        ('        ss.record(j.key,',
         '''        if(!legacy && (p.size()>1 || probe.mode==SProof::playback))
            choice=probe.select(policy,j.key,j.i,p);
        if(score) ss.record(j.key,'''),
        ('            ss.close(area.value);', '            if(probe.mode==SProof::scored) ss.close(area.value);')]
    for old, new in hooks:
        require(source.count(old) == 1, "unreviewed engine hook "+old)
        source = source.replace(old, new)
    return (source+API+'\n#include "legal.cpp"\n').encode()


def inputs():
    return dict(physical=ref.physical(), generated=hashlib.sha256(generate()).hexdigest(),
                additional={p.name: sha(p) for p in (PROBE, ref.HEADER, PROBE.with_name("s_race.hpp"))})


def build(folder):
    standard, info = ref.original()  # requires pre-existing verified native library
    before = inputs()
    compiler = ref.compiler()
    before.update(compiler=compiler, version=info["version"], standard=sha(standard))
    token = hashlib.sha256(json.dumps(before, sort_keys=True).encode()).hexdigest()[:20]
    folder.mkdir(parents=True, exist_ok=True)
    for path in sorted(folder.glob(token+"_*/build.json")):
        m = read(path)
        binary = path.parent/m["binary"]
        require(m["inputs"] == before and sha(binary) == m["sha256"]
                and sha(path.parent/"engine.cpp") == before["generated"], "probe fingerprints")
        return binary
    dest = Path(tempfile.mkdtemp(dir=folder, prefix=token+"_"))
    src = dest/"engine.cpp"
    src.write_bytes(generate())
    binary = dest/("audit.dll" if os.name == "nt" else "audit.so")
    env = dict(os.environ, ZIG_LOCAL_CACHE_DIR=str(dest/"local"), ZIG_GLOBAL_CACHE_DIR=str(dest/"global"),
               TEMP=str(dest), TMP=str(dest), TMPDIR=str(dest))
    if len(compiler)==2 and compiler[1]=="c++":
        # Private copy of the Zig runtime cache. No prior model/physics object
        # is linked. One translation unit, single compile job, isolated output.
        cache = OUT/"s_probe_native/global"
        if cache.is_dir():
            shutil.copytree(cache, dest/"global")
        cmd = [compiler[0], "build-lib", "-j1", "-dynamic", "-O", "ReleaseFast", "-lc++", "-I", str(SRC),
               "-cflags", "-std=c++17", "-O3", "-DNDEBUG", "-fexceptions", "-fno-fast-math", "--",
               str(src), "-femit-bin="+str(binary)]
    else:
        cmd = compiler+info["flags"]+["-I", str(SRC), str(src), "-o", str(binary)]
    with (dest/"compile.log").open("xb") as log:
        rc = subprocess.run(cmd, cwd=dest, env=env, stdout=log, stderr=subprocess.STDOUT)
    if rc.returncode or not binary.is_file():
        raise RuntimeError((dest/"compile.log").read_text("utf8", errors="replace")[-3000:])
    require(all(before[k] == v for k,v in inputs().items()) and sha(standard) == before["standard"]
            and sha(src) == before["generated"], "changed input")
    write(dest/"build.json", dict(inputs=before, binary=binary.name, sha256=sha(binary), command=cmd))
    return binary


def independent(folder):
    binary = build(folder)
    spec = importlib.util.spec_from_file_location("_isolated_s_proof192", ref.baseline.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.compile_lib = lambda: binary
    lib = module.load()
    require(lib._handle != ref.baseline.load()._handle, "not isolated")
    for field, args in dict(probe_begin=[C.c_double, C.c_int], probe_report=[C.c_void_p, C.c_int],
                            probe_trace=[C.c_void_p, C.c_uint64], proof_counts=[C.c_void_p],
                            proof_shorten=[C.c_double],
                            proof_begin=[C.c_int, C.c_int, C.c_void_p, C.c_uint64]).items():
        fn = getattr(lib, "e192_"+field)
        fn.argtypes = [C.c_void_p]+args
        fn.restype = C.c_int
    return module

def busy():
    """Three numerical stress frames. Not a training distribution or timing panel."""
    s = provision(draw("audit", PRESSURE))
    require(s.n >= M+1, "fixture size")
    x = np.zeros((M, s.n), np.uint8)
    x[np.arange(M), np.arange(M)] = 1
    x[2, 2] = 0
    x[2, 0] = x[1, 0] = x[3, M] = 1
    rate = np.zeros((3, AP*B))
    rate[:, :2] = .03
    caps = np.repeat(s.rates[None, :], 3, axis=0)
    caps[:, 0] = [.25, .4, .35]
    net = np.random.default_rng(key("audit", PRESSURE, "native-S")).normal(0., .25, 64)
    return s, (np.cumsum(rate, axis=1), caps), x, net


def setup(engine, w, mode, arm, capture, playback):
    if mode == "legacy":
        return
    if mode == "playback":
        require(playback is not None and playback.dtype == np.int32 and playback.shape[1] == M, "missing replay")
    n = playback.size if playback is not None else 0
    if w.lib.e192_proof_begin(w.h, MODES.index(mode), arm, engine.ptr(playback), n):
        raise engine.native_error()
    if mode == "scored" and w.lib.e192_probe_begin(w.h, w.end*900., int(capture)):
        raise engine.native_error()


def end(engine, w, mode, capture):
    row = w.summary()
    counts = np.empty(2, np.uint64)
    require(w.lib.e192_proof_counts(w.h, engine.ptr(counts)) == 0 and counts[0] == row["decisions"],
            "lost decisions")
    stats, trace = None, None
    if mode == "scored":
        stats, trace = ref.report(engine, w, capture)
        # SScore records the old one-word boundary as a diagnostic only.
        stats["legacy_span"] = stats.pop("noise_span")
        stats["outside_legacy_span"] = stats.pop("outside_noise_span")
        # Conservatively require representability after normalization too.
        require(math.exp(-stats["max_gap"])/max(1., stats["max_candidates"]) > 0.,
                "S probability underflow risk")
        require(stats["events"] == row["decisions"] and stats["free"] == row["free"] and
                stats["scored_candidates"] >= 2*row["free"] and stats["final_area"] == w.out[-1, 21]
                and stats["drain_free"] <= stats["drain_events"], "score inventory")
        np.testing.assert_allclose(stats["final_area"], row["total"], rtol=1e-8)
    return row, stats, trace, int(counts[1])


def measure(engine, data, mode, arm=0, block=1, capture=False, playback=None, fork=False):
    s, tape, x, net = data
    frames = len(tape[0])
    require(mode in MODES and frames % block == 0 and (not capture or mode == "scored")
            and (not fork or (mode == "scored" and 2*block < frames)), "invalid probe")
    logs = {k: [] for k in ("x", "pins", "residual", "cached", "digest", "step_resources", "step_pairs")}
    wall, cpu, early = [], [], None
    with engine.World(s, frames, dispatch=0 if mode == "legacy" else STREAM,
                      neural=net, tape=tape, management=config(s, 100.)) as w:
        setup(engine, w, mode, arm, capture, playback)
        for k in range(frames//block):
            t0 = time.process_time_ns()
            t1 = time.perf_counter_ns()
            w.advance(x, block)
            wall.append(time.perf_counter_ns()-t1)
            cpu.append(time.process_time_ns()-t0)
            logs["x"].append(w.previous.copy())
            for field in ("pins", "residual", "cached", "digest"):
                logs[field].append(getattr(w, field).copy())
            logs["step_resources"].append(w.last[0])
            logs["step_pairs"].append(w.last[1])
            if fork and not k:
                # Settle a copied prefix while the parent still owns its live
                # backlog, random stream and accumulated S score.
                with w.branch(end=2*block) as shorter:
                    require(shorter.lib.e192_proof_shorten(shorter.h, shorter.end*900.) == 0, "branch observer")
                    shorter.advance(x, block)
                    early = end(engine, shorter, mode, capture)
        row, stats, trace, ties = end(engine, w, mode, capture)
        ledger = {k: np.stack(v) for k, v in logs.items()}
        ledger.update(history=w.history, frames=w.out, hist=w.hist, pulls=np.asarray(w.pulls),
                      resources=w.resources_sum, pairs=w.pairs_sum, exposure=np.asarray(w.exposure))
    f = ledger["frames"]
    require(np.all(ledger["x"] == x) and not ledger["residual"][-1].any() and f[-1, 23] == 0
            and row["requests"] == f[:, 0].sum() == f[:, 1].sum() and np.all(ledger["pulls"][1:] == 0),
            "execution or settlement")
    np.testing.assert_array_equal(np.cumsum(f[:, 0]-f[:, 1]), f[:, 23])
    np.testing.assert_array_equal(ledger["pairs"][:, :, 0].sum(1), ledger["history"].sum((0, 1))[BUS])
    np.testing.assert_array_equal(ledger["resources"][:, 0], ledger["resources"][:, 5])
    available = tape[1].reshape(-1, block, w.resources).sum(1)*900.
    available[-1] += tape[1][-1]*(row["elapsed_physical"]-frames*900.)
    residual = ledger["residual"][:, :, 1]
    work = ledger["step_resources"][:, :, 1]-np.diff(residual, axis=0, prepend=np.zeros_like(residual[:1]))
    util = work/available
    require(util.min() >= -1e-8 and util.max() <= 1+1e-8, "capacity violation")
    np.testing.assert_allclose(work.sum(0), ledger["resources"][:, 1], rtol=1e-8, atol=1e-6)
    ledger.update(available=available, delivered=work)
    return dict(row=row, score=stats, trace=trace, ties=ties, ledger=ledger, early=early,
                timer=dict(wall_ns=sum(wall), cpu_ns=sum(cpu), steps_ns=wall, steps_cpu_ns=cpu))


def philox(seed, req, arm, stage, node, tag=0x53, block=0):
    # Independent scalar Python implementation. No calls to the probe RNG.
    mask = (1 << 32)-1
    a, b = req & mask, req >> 32
    c, d = (tag << 24)+(arm << 23)+(stage << 16)+node, block
    for r in range(10):
        p, q = a*0xd2511f53, c*0xcd9e8d57
        lo, hi = (seed+r*0x9e3779b9) & mask, ((seed >> 32)+r*0xbb67ae85) & mask
        a, b, c, d = (q >> 32)^b^lo, q & mask, (p >> 32)^d^hi, p & mask
    return a, b, c, d


def noise(seed, req, arm, stage, node):
    # Interpret the prefix as one arbitrary-precision integer, not a sequence
    # of C++ shifts. The first differing bit plus 52 more determine the sample.
    prefix = 0
    for block in range(33):
        for v in philox(seed, req, arm, stage, node, block=block):
            prefix = (prefix << 32)+v
        width = 128*(block+1)
        upper = (prefix >> (width-1)) == 1
        folded = (1 << width)-1-prefix if upper else prefix
        if folded.bit_length() < 53:
            continue
        e = 1+width-folded.bit_length()
        require(e <= 4096, "support exhausted")
        m = (folded >> (folded.bit_length()-53))*2.**-52
        h = e*math.log(2.)-math.log(m)
        if upper:
            return h if e >= 54 else -math.log(-math.log1p(-math.ldexp(m, -e)))
        return -math.log(h)
    raise ArithmeticError("unterminated random prefix")


def replay(data, arm, proof):
    s, (cdf, capacity), x, net = data
    trace, stats = proof["trace"], proof["score"]
    req, stage, t, area, n, choice, node, src, logits, saved = trace[:, :10].T
    require(np.isfinite(trace).all() and (np.diff(t) >= 0).all() and (np.diff(area) >= -1e-8).all(),
            "event clock")
    starts = np.flatnonzero(np.r_[True, (req[1:] != req[:-1]) | (stage[1:] != stage[:-1])])
    counts = np.diff(np.r_[starts, len(trace)])
    np.testing.assert_array_equal(counts, n[starts])
    np.testing.assert_array_equal(trace[:, :6], np.repeat(trace[starts, :6], counts, axis=0))
    require(len(starts) == stats["events"] and (counts > 1).sum() == stats["free"]
            and counts[counts > 1].sum() == stats["scored_candidates"]
            and (t[starts] >= len(cdf)*900).sum() == stats["drain_events"], "incomplete trace")
    deployment = [np.flatnonzero(row) for row in x]
    np.testing.assert_array_equal(node, np.concatenate([deployment[int(stage[k])] for k in starts]))
    actions = np.full((proof["row"]["requests"], M), -1, np.int32)
    pair_counts = np.zeros_like(x, dtype=np.int64)
    seed = key(s.split, s.index, ("S", STREAM))
    ties, post_free = 0, 0
    for k, count in zip(starts, counts):
        i, j = int(req[k]), int(stage[k])
        require(0 <= i < len(actions) and actions[i, j] == -1, "reused address")
        if count > 1:
            post_free += int(t[k] >= len(cdf)*900)
            peak = max(logits[k:k+count])
            candidates = [(noise(seed, i, arm, j, int(node[c]))-(peak-logits[c]), int(node[c]))
                          for c in range(k, k+count)]
            best = max(v for v, _ in candidates)
            winners = [host for v, host in candidates if v == best]
            ties += len(winners)-1
            winner = max(winners, key=lambda h: philox(seed, i, arm, j, h, tag=0x54))
        else:
            winner = int(node[k])
            require(logits[k] == saved[k] == 0., "forced likelihood")
        require(winner == choice[k], "sample replay mismatch")
        actions[i, j] = winner
        pair_counts[j, winner] += 1
    np.testing.assert_array_equal(pair_counts, proof["ledger"]["pairs"][:, :, 0])
    require(post_free == stats["drain_free"], "missing free choices after arrival cutoff")
    free = n > 1
    feats = trace[free, 10:]
    count_free = counts[counts > 1]
    offsets = np.cumsum(np.r_[0, count_free[:-1]])
    chosen = node[free] == choice[free]
    np.testing.assert_array_equal(np.add.reduceat(chosen, offsets), np.ones(len(offsets)))
    frames = np.minimum((t[free]//900).astype(int), len(cdf)-1)
    j, h = stage[free].astype(int), node[free].astype(int)
    np.testing.assert_allclose(feats[:, 1], s.work[j, h]/500., rtol=1e-14)
    np.testing.assert_allclose(feats[:, 2], capacity[frames, h]/3000., rtol=1e-14)
    np.testing.assert_array_equal(feats[:, 4], src[free] == h)
    np.testing.assert_array_equal(feats[:, 0], .5+ref.uniform(req[free].astype(np.uint64)+877,
                                                            key(s.split, s.index, "arrival")))
    require((feats[:, [3, 5]] >= 0).all() and (feats[feats[:, 4] > 0, 5] == 0).all(), "queue input")
    hidden, raw, lp = ref.likelihood(net, feats, offsets)
    np.testing.assert_allclose(raw, logits[free], atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(lp, saved[free], atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(lp[chosen].sum(), stats["sum_logp"], atol=1e-10, rtol=1e-12)
    residual = stats["final_area"]-area[free]
    require(residual.min() >= -1e-8, "negative remaining area")
    def gradient(mult):
        c = mult*(chosen-np.exp(lp))
        dz = c[:, None]*(1.-hidden**2)*net.reshape(8, 8)[:, 7]
        return np.column_stack((dz.T@feats, dz.sum(0), c@hidden)).ravel()
    def relative(a, b):
        return np.linalg.norm(a-b)/max(1., np.linalg.norm(b))
    eps = 2e-6
    fd = np.empty(64)
    for k in range(64):
        d = np.zeros(64)
        d[k] = eps
        plus = ref.likelihood(net+d, feats, offsets)[2][chosen]
        minus = ref.likelihood(net-d, feats, offsets)[2][chosen]
        fd[k] = residual[chosen]@((plus-minus)/(2*eps))
    err = dict(score=relative(stats["score"], gradient(1.)),
               integral=relative(stats["gradient"], gradient(residual)),
               central_difference=relative(stats["gradient"], fd))
    require(max(err["score"], err["integral"]) < 1e-8 and err["central_difference"] < 1e-6,
            "gradient mismatch")
    return actions, dict(relative=err, max_logp_error=np.abs(lp-saved[free]).max(),
                         decisions=len(starts), candidates=len(trace), forced=int((counts == 1).sum()),
                         tied_maxima=ties, failed=0, epsilon=eps, key=seed)


def same(a, b):
    equal(a["ledger"], b["ledger"], "same trajectory")
    require(a["row"] == b["row"], "physically different summary")


def proof_case(engine, pressure=False, folder=None):
    data = busy() if pressure else ref.workload(MICRO, 3*STEP, .003)
    s, tape, x, net = data
    block = 1 if pressure else STEP
    # Require the copied engine's legacy neural path to match the unchanged
    # original before testing the new random source.
    base, baseline_row, _, _, _ = ref.measure(engine, data, "forward", block=block)
    legacy = measure(engine, data, "legacy", block=block)
    same(legacy, dict(row=baseline_row, ledger=base))
    results = []
    saved = dict(cdf=tape[0], capacity=tape[1], x=x, net=net)
    actions = []
    for arm in range(2):
        actual = measure(engine, data, "scored", arm, block, capture=True, fork=True)
        forward = measure(engine, data, "race", arm, block)
        same(forward, actual)
        require(forward["ties"] == actual["ties"], "tie mismatch")
        full = measure(engine, data, "scored", arm, len(tape[0]), capture=True)
        equal(full["ledger"], {k: actual["ledger"][k] for k in ("frames", "history", "hist")}, "continuous")
        equal(full["score"], actual["score"], "continuous score")
        np.testing.assert_array_equal(actual["trace"], full["trace"])
        for k in ("resources", "pairs"):
            np.testing.assert_allclose(actual["ledger"][k], full["ledger"][k], rtol=1e-9, atol=1e-7)
        np.testing.assert_allclose(actual["ledger"]["exposure"].sum(0), full["ledger"]["exposure"].sum(0),
                                   rtol=1e-9, atol=1e-7)
        prefix = (s, tuple(a[:2*block] for a in tape), x, net)
        fresh = measure(engine, prefix, "scored", arm, block, capture=True)
        early_row, early_score, early_trace, early_ties = actual["early"]
        require(fresh["row"] == early_row and fresh["ties"] == early_ties, "copied prefix")
        equal(fresh["score"], early_score, "copied score")
        np.testing.assert_array_equal(fresh["trace"], early_trace)
        picked, outcome = replay(data, arm, actual)
        actions.append(picked)
        same(actual, measure(engine, data, "playback", arm, block, playback=picked))
        ledger, score = actual["ledger"], actual["score"]
        if pressure:
            require(ledger["residual"][0, 0, 1] > 0 and actual["row"]["drain"] > 0
                    and score["drain_free"] > 0 and outcome["forced"] > 0
                    and actual["row"]["cross"][0] > 0, "missing pressure")
        for k, v in dict(**ledger, actions=picked, trace=actual["trace"], early_trace=early_trace).items():
            saved[f"arm{arm}_{k}"] = v
        results.append(dict(arm=arm, row=actual["row"], score=score, ties=actual["ties"],
                            replay=outcome, early_row=early_row, early_score=early_score))
    require(results[0]["row"]["hash"] == results[1]["row"]["hash"], "arrival mismatch")
    np.testing.assert_array_equal(saved["arm0_history"], saved["arm1_history"])
    np.testing.assert_array_equal(actions[0] >= 0, actions[1] >= 0)
    changed = int((actions[0] != actions[1]).sum())
    require(changed > 0, "same arm choices")
    archive = None
    if folder:
        archive = folder/("stress.npz" if pressure else "micro.npz")
        with archive.open("xb") as f:
            np.savez_compressed(f, **saved)
    return dict(system=s.index, frames=len(tape[0]), frames_per_call=block,
                workload="synthetic two-chain numerical stress" if pressure else "audit density 0.003",
                baseline=baseline_row, arms=results, arm_action_differences=changed,
                checks=["legacy production bitwise", "race forward vs score bitwise", "independent action playback",
                        "split and continuous trace, frames and score", "branch drain vs independent shorter prefix",
                        "full parent unaffected by short drain", "request, area and capacity conservation"],
                archive_sha256=sha(archive) if archive else None)

def costs(engine, folder):
    """Two unscaled 900s frames, three rotations. Exclude setup and archives."""
    data = ref.workload(COST, 2)
    base, control, _, _, _ = ref.measure(engine, data, "forward", block=1)
    records = []
    modes = MODES[:3]
    first = {}
    for i in range(3):
        for m in modes[i:]+modes[:i]:
            result = measure(engine, data, m)
            if m not in first:
                first[m] = result
            same(first[m], result)
            if m == "scored":
                equal(first[m]["score"], result["score"], "repeated streaming score")
            records.append(dict(rotation=i, mode=m, **result["timer"]))
    same(first["legacy"], dict(row=control, ledger=base))
    same(first["race"], first["scored"])
    require(first["race"]["row"]["hash"] == control["hash"], "external arrivals")
    np.testing.assert_array_equal(first["legacy"]["ledger"]["history"], first["race"]["ledger"]["history"])
    require(first["scored"]["score"]["trace_rows"] == 0, "unexpected event retention")
    archive = folder/"cost.npz"
    with archive.open("xb") as f:
        np.savez_compressed(f, cdf=data[1][0], capacity=data[1][1], net=data[3],
                            **{m+"_"+k: v for m in ("legacy", "race") for k,v in first[m]["ledger"].items()})
    rates = {}
    for m in modes:
        r = first[m]["row"]
        ns = sum(t["wall_ns"] for t in records if t["mode"] == m)
        cpu = sum(t["cpu_ns"] for t in records if t["mode"] == m)
        rates[m] = dict(wall_ns=ns, cpu_ns=cpu, wall_ns_per_decision=ns/(3*r["decisions"]),
                        wall_ns_per_request=ns/(3*r["requests"]))
    total = rates["scored"]["wall_ns"]-rates["race"]["wall_ns"]
    return dict(system=COST, frames=2, density=1., repetitions=3, rates=rates, timers=records,
                rows={m: first[m]["row"] for m in modes}, score=first["scored"]["score"],
                score_extra_ns_per_free=total/(3*first["race"]["row"]["free"]),
                score_extra_ns_per_candidate=total/(3*first["scored"]["score"]["scored_candidates"]),
                archive_sha256=sha(archive), independent_requests=control["requests"])


def main(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--run", required=True)
    name = parser.parse_args(argv).run
    require(name.isidentifier() and name.startswith("s_proof_"), "isolated output name")
    folder = OUT/name
    with single_core() as cpu:
        engine = independent(folder)
        standard, _ = ref.original()
        binary = Path(engine.load()._name)
        folder = Path(tempfile.mkdtemp(dir=folder, prefix="evidence_"))
        files = [Path(__file__).resolve(), ROOT/"tests/test_s_proof192.py", Path(ref.__file__).resolve(),
                 Path(ref.baseline.__file__).resolve(), Path(__file__).with_name("s_entropy.py"),
                 ROOT/"training/management192.py", ROOT/"simulation/catalog192.py", ROOT/"training/run192.py"]
        metadata = dict(command=["python", "-B", "-m", "research.REBUILD192.s_proof", "--run", name],
                        revision=ref.baseline.revision(), affinity=cpu, standard=standard.name,
                        build=binary.parent.name, manifest=read(binary.parent/"build.json"),
                        scripts={p.relative_to(ROOT).as_posix(): sha(p) for p in files})
        write(folder/"run.json", metadata)
        started = time.perf_counter()
        summaries = {}
        for tag, pressure in (("micro", False), ("stress", True)):
            case = proof_case(engine, pressure, folder)
            write(folder/(tag+".json"), case)
            summaries[tag] = [dict(requests=a["row"]["requests"], arm=a["arm"], events=a["score"]["events"],
                                   drain_free=a["score"]["drain_free"], backlog=a["row"]["backlog"],
                                   max_gap=a["score"]["max_gap"], **a["replay"]) for a in case["arms"]]
        cost = costs(engine, folder)
        write(folder/"cost.json", cost)
        require(sha(standard) == metadata["manifest"]["inputs"]["standard"]
                and sha(binary) == metadata["manifest"]["sha256"]
                and all(sha(ROOT/k) == v for k,v in metadata["scripts"].items())
                and all(metadata["manifest"]["inputs"][k] == v for k,v in inputs().items()), "source changed")
        summaries.update(seconds_excluding_compilation=time.perf_counter()-started, rates=cost["rates"],
                         cost_requests=cost["independent_requests"], peak_process=ref.memory(),
                         cost_score_ns_per_free=cost["score_extra_ns_per_free"],
                         cost_score_ns_per_candidate=cost["score_extra_ns_per_candidate"],
                         hashes={p.name: sha(p) for p in folder.iterdir() if p.is_file()},
                         limits=[
                             "Micro uses reduced requests only for complete decision replay. Stress is a numerical fixture.",
                             "Streaming score estimates the unnormalized positive total-area surrogate with ideal softmax, fixed observed actions and histories. No training, learned baseline or convergence test.",
                             "Finite keys and floating arithmetic cannot guarantee exact ideal probabilities. Reject unsupported spreads and flag mass underflow. No tail frequency inference.",
                             "Short prefix copies inherit all prior scores and update the observer cutoff, without resetting physical time or prior costs.",
                             "Cost is World.advance on one unscaled short stream. Only race and scored use identical choices. Legacy differences include changed queues and paths. No long-run timing inference.",
                             "Existing demand and management accounting only. A queue-aware S changes the validity of uniform-routing D features."
                         ])
        write(folder/"summary.json", summaries)
        print(folder, flush=True)
        print(json.dumps(summaries, default=lambda x: x.item(), allow_nan=False))
    return summaries


if __name__ == "__main__":
    main()
