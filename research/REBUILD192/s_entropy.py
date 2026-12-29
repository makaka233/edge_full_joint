"""Isolated S random source and numerical transform audit. No simulator or training.

python -B -m research.REBUILD192.s_entropy --run s_entropy_a
python -B -m pytest -q -p no:cacheprovider tests/test_s_entropy192.py

On a repeat use an unoccupied name. Tests reuse a hash-checked local probe, or
build one under s_entropy_a if absent. Output never goes to the physics cache.
"""
import argparse
import contextlib
import ctypes as C
from decimal import Decimal, localcontext
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "runs/results/REBUILD192"
HEADER = ROOT / "simulation/edge192/experimental/s_race.hpp"
ENGINE = HEADER.parents[1] / "engine.cpp"
TEST = ROOT / "tests/test_s_entropy192.py"
MASK = (1 << 64)-1
SEED = 0x5F3139320000A7
U32, U64, INT, F64 = C.c_uint32, C.c_uint64, C.c_int, C.c_double
KAT_REFERENCE = "https://github.com/DEShawResearch/random123/blob/main/tests/kat_vectors"
# Random123 Philox4x32-10, three independent known-answer tests.
KAT = [
    ([0]*4, 0, [0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8]),
    ([0xffffffff]*4, MASK, [0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd]),
    ([0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344], 0x299f31d0a4093822,
     [0xd16cfe09, 0x94fdcceb, 0x5001e420, 0x24126ea1])]
CPP = r"""
#include "s_race.hpp"
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif
using namespace e192::srace;
static void put(Block x, U32* v) {v[0]=x.a;v[1]=x.b;v[2]=x.c;v[3]=x.d;}
API void run_kat(U32* v, U64 seed) { put(permute({v[0],v[1],v[2],v[3]},seed),v); }
API int block(U64 key, U64 req, int arm, int stage, int node, int tie, U32 i, U32* v) {
    Address a{key,req,arm,stage,node};
    if(!a.valid()) return 1;
    Kind k=tie ? Kind::tie : Kind::gumbel;
    put(a.counter(k,i),v);
    put(a.at(k,i),v+4);
    return 0;
}
static int save(Noise n, double* d, U64* v) {
    d[0]=n.value; v[0]=n.reads; v[1]=n.exponent; v[2]=n.upper;
    return int(n.status);
}
API int synthetic(U64* w, U32 len, U32 limit, double* d, U64* v) {
    bool missing=false;
    auto next=[&](U32 i)->U64 {
        if(i>=len){missing=true;return 0;}
        return w[i];
    };
    Noise n=from_words(next,limit);
    return missing ? 4 : save(n,d,v);
}
API int gen(U64 key, U64 req, int arm, int stage, int node, double* d, U64* v) {
    return save(draw({key,req,arm,stage,node}),d,v);
}
API int pick(U64 key,U64 req,int arm,int stage,int* ids,double* x,int n,U32 limit,int* v){
    Result r=choose(key,req,arm,stage,ids,x,n,limit);
    v[0]=r.node;v[1]=int(r.ties);
    return int(r.status);
}
API int freq(U64 key,U32 n,U64* v) {
    const int ids[]={0,1,2}, rev[]={2,1,0};
    const double x[]={0.,-1.,-2.}, shifted[]={98.,99.,100.};
    for (U32 i=0;i<n;++i) {
        int a[2];
        for(int j=0;j<2;++j){
            Result f=choose(key,i,j,12,ids,x,3);
            Result r=choose(key,i,j,12,rev,shifted,3);
            if(f.status!=Status::ok || r.status!=Status::ok || f.node!=r.node) return 1;
            v[9]+=f.ties;
            a[j]=f.node;
        }
        ++v[3*a[0]+a[1]];
    }
    return 0;
}
"""


def check(ok, *why):
    if not ok:
        raise ArithmeticError(why)


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def hashes():
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in (
        HEADER, Path(__file__).resolve(), TEST, ENGINE, ROOT/"simulation/world192.py", ROOT/"training/learn192.py")}


def write(path, data):
    with path.open("x", encoding="utf8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


@contextlib.contextmanager
def single_core():
    # Only this process and compiler children inherit the restricted affinity.
    if os.name == "nt":
        k = C.WinDLL("kernel32", use_last_error=True)
        mask, system = C.c_size_t(), C.c_size_t()
        h = C.c_void_p(-1)
        check(k.GetProcessAffinityMask(h, C.byref(mask), C.byref(system)), "CPU mask")
        first = mask.value & -mask.value
        check(k.SetProcessAffinityMask(h, C.c_size_t(first)), "single core")
        try:
            yield first
        finally:
            check(k.SetProcessAffinityMask(h, mask), "restore affinity")
    else:
        cpus = os.sched_getaffinity(0)
        try:
            os.sched_setaffinity(0, {min(cpus)})
            yield 1 << min(cpus)
        finally:
            os.sched_setaffinity(0, cpus)


def build(out):
    snapshot = hashes()
    out.mkdir(parents=True, exist_ok=False)
    cpp = out/"audit.cpp"
    cpp.write_bytes(CPP.encode())
    target = out/("audit.dll" if os.name == "nt" else "audit.so")
    zig = BASE.parent/"REBUILD173/toolchain/ziglang/zig.exe"
    compiler = [str(zig), "cc", "-x", "c++"] if zig.is_file() else [os.getenv("CXX") or shutil.which("g++")]
    args = compiler + ["-O3", "-std=c++17", "-ffp-contract=off", "-fno-exceptions",
                       "-fno-rtti", "-shared", "-I", str(HEADER.parent)]
    if os.name != "nt":
        args += ["-fPIC"]
    args += [str(cpp), "-o", str(target)]
    env = dict(os.environ, ZIG_LOCAL_CACHE_DIR=str(out/"local"), ZIG_GLOBAL_CACHE_DIR=str(out/"global"),
               TMP=str(out), TEMP=str(out), TMPDIR=str(out))
    with single_core() as mask:
        with (out/"compile.log").open("xb") as f:
            rc = subprocess.run(args, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=out)
    if rc.returncode:
        raise RuntimeError((out/"compile.log").read_text("utf8", errors="replace")[-2500:])
    check(snapshot == hashes(), "source changed")
    write(out/"build.json", dict(inputs=snapshot, cpp=sha(cpp), binary=sha(target), target=target.name,
                                 command=args, cpu_mask=mask))


class Probe:
    def __init__(self, out):
        manifest = json.loads((out/"build.json").read_bytes())
        lib = out/manifest["target"]
        check(manifest["inputs"] == hashes() and sha(lib) == manifest["binary"]
              and manifest["cpp"] == sha(out/"audit.cpp") == hashlib.sha256(CPP.encode()).hexdigest(), "probe hashes")
        self.dll = C.CDLL(str(lib))
        ptr, words, val, ids = map(C.POINTER, [U32, U64, F64, INT])
        base = [U64, U64, INT, INT]
        for name, args in dict(run_kat=[ptr, U64], block=base+[INT, INT, U32, ptr],
                               synthetic=[words, U32, U32, val, words], gen=base+[INT, val, words],
                               pick=base+[ids, val, INT, U32, ids], freq=[U64, U32, words]).items():
            f = getattr(self.dll, name)
            f.argtypes = args
            f.restype = None if name == "run_kat" else INT

    def known(self):
        for v, key, expected in KAT:
            a = (U32*4)(*v)
            self.dll.run_kat(a, key)
            check(list(a) == expected, "known answer", key)

    def block(self, req, arm, stage, node, kind=0, index=0, key=SEED):
        a = (U32*8)()
        check(self.dll.block(key, req, arm, stage, node, kind, index, a) == 0, "address")
        return tuple(a[:4]), tuple(a[4:])

    def noise(self, *address, words=None, limit=64):
        d, v = F64(), (U64*3)()
        if words is not None:
            rc = self.dll.synthetic((U64*len(words))(*words), len(words), limit, C.byref(d), v)
        else:
            rc = self.dll.gen(SEED, *address, C.byref(d), v)
        return dict(status=rc, value=d.value if not rc else None, reads=v[0], exponent=v[1], upper=bool(v[2]))

    def pick(self, nodes, values, request=0, arm=0, stage=12, limit=64):
        n, v = len(nodes), (INT*2)()
        check(n == len(values), "logits")
        rc = self.dll.pick(SEED, request, arm, stage, (INT*n)(*nodes), (F64*n)(*values), n, limit, v)
        return rc, v[0], v[1]

    def frequency(self, n=200000):
        v = (U64*10)()
        check(self.dll.freq(SEED, n, v) == 0 and sum(v[:9]) == n, "permutation or translation")
        cells = list(v[:9])
        p = [math.exp(-k) for k in range(3)]
        p = [x/sum(p) for x in p]
        target = [x*y for x in p for y in p]
        z = [(c-n*q)/math.sqrt(n*q*(1-q)) for c, q in zip(cells, target)]
        check(max(map(abs, z)) < 6, "gross frequency discrepancy", z)
        return dict(paired_requests=n, counts_row_major=cells, target_single=p, z=z, ties=v[9],
                    reversed_and_shifted_identical=True)


def old_grid(gap):
    """Exact integer counts on the old iid grid using high precision inequalities.

    U_lo=(i+.5)/M wins iff U_hi < U_lo**exp(gap). Only a few i near M-1
    can win at the gaps considered. This is not enumeration of PRNG seeds.
    """
    def compute(digits):
        with localcontext() as ctx:
            ctx.prec = digits
            m = Decimal(1 << 52)
            h = Decimal("0.5")
            rate = Decimal(gap).exp()
            wins = 0
            for j in range(1000):
                u = 1-(Decimal(j)+h)/m
                bound = (rate*u.ln()).exp()*m-h
                if bound <= 0:
                    break
                wins += math.ceil(bound)
            else:
                raise ArithmeticError("gap too small for diagnostic")
            return wins, float((wins/(m*m))*(1+rate))
    a = compute(85)
    check(a == compute(125), "decimal count")
    return dict(gap=gap, wins=a[0], grid=a[0]/2**104, ideal=1/(1+math.exp(gap)), ratio=a[1])


def reference(words):
    # Independently treat all supplied bits as a bin, evaluate its midpoint.
    bits = "".join(f"{x:064b}" for x in words)
    with localcontext() as ctx:
        ctx.prec = len(bits)//3+80
        u = (2*Decimal(int(bits, 2))+1) / (Decimal(2)**(len(bits)+1))
        return float(-(-u.ln()).ln())


def tails(probe):
    cases = []
    # Terminating bit spans word boundaries, shortcut e=54, binary64's
    # smallest subnormal, and the last permissible leading word.
    for e in (2, 11, 12, 13, 53, 54, 63, 64, 65, 117, 128, 129, 1075, 4096):
        i = (e-1)//64
        end = 1 << (63-(e-1)%64)
        row = [0]*i+[end | ((end-1)&0xacf039aa88449911), 0xedefacb3caaf10f1]
        for inverted in (False, True):
            w = [x ^ (MASK if inverted else 0) for x in row]
            result = probe.noise(words=w)
            gold = reference(w)
            err = abs(result["value"]-gold)
            check(result["status"] == 0 and result["upper"] == inverted and result["exponent"] == e
                  and err <= 5e-15*max(1, abs(gold)), "tail", e, result, gold)
            cases.append(dict(**result, reference=gold, error=err))
    for extreme in (0, MASK):
        check(probe.noise(words=[extreme]*64)["status"] == 2, "no saturation")
    return cases


def separation(probe):
    seen = set()
    results = set()
    for a in itertools.product((0, 1, 2**32, MASK), (0, 1), range(22), (0, 1, 39, 65535),
                               (0, 1), (0, 1, 2**32-1)):
        counter, output = probe.block(*a)
        req, arm, stage, node, kind, i = a
        check(counter == (req & 0xffffffff, req >> 32, ((0x53+kind)<<24)+(arm<<23)+(stage<<16)+node, i),
              "counter", a)
        check(counter not in seen and output not in results, "address overlap", a)
        seen.add(counter)
        results.add(output)
    return len(seen)


def main(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--run", required=True)
    name = parser.parse_args(argv).run
    check(re.fullmatch("s_entropy_[a-zA-Z0-9_]+", name), "output")
    out = BASE/name
    build(out)
    with single_core() as cpu:
        probe = Probe(out)
        probe.known()
        panel = probe.frequency()
        tests = tails(probe)
        count = separation(probe)
        half = 2**-53
        old = dict(min_u=half, max_u=1-half, min_g=-math.log(-math.log(half)),
                   max_g=-math.log(-math.log1p(-half)), iid_grid=[old_grid(d) for d in (35, 36, 37, 38, 39, 40, 41)])
        old["span"] = old["max_g"]-old["min_g"]
        summary = dict(cpu_mask=cpu, key=SEED, old=old, known_answers=len(KAT), kat_url=KAT_REFERENCE,
                       checked_addresses=count, frequency=panel, synthetic=tests,
                       transform_max_abs_error=max(t["error"] for t in tests),
                       default_limit_words=64, max_accepted_spread=4096*math.log(2),
                       exhaustion_log2_iid=-4095, includes_both_exhaustion_checks=True,
                       limits=[
                           "Old grid counts assume independent 52-bit bins, strict win for low logit, not actual PRNG seed counts.",
                           "Current fixed dispatch shares its key between arms. Uniform event code q and neural q*n+node overlap across modes. Example q=0,node=0. Only one kind determines the result.",
                           "New counters are disjoint within the explicit fields. Separate system keys and independent arms must be passed by caller. No revisits.",
                           "Ideal continuing bits only: folded relative truncation <=2^-52. |dG/dlog(f)|<=2, so absolute transform error <2^-50 including the e>=54 shortcut, excluding floating arithmetic.",
                           "For two ideal iid draws, a uniform noise error E moves the decision threshold by <=2E. The relative logistic tail change is <=exp(2E)-1, plus an absolute failure bound 2^-4094 for two streams.",
                           "Finite 64-bit keys, PRNG dependence, floating logs, addition and ties have no such guarantee. Synthetic words show transform range, not reachable key frequencies.",
                           "Only numerical checks. Next integrate in an isolated kernel, recheck split and continuous trajectories, drain, all eligible choices, replay, streaming score and resource conservation. Re-measure runtime before training."
                       ])
        write(out/"summary.json", summary)
        print(json.dumps(dict(old=old, count=count, frequency=panel, worst_error=summary["transform_max_abs_error"])))
    return summary


if __name__ == "__main__":
    main()
