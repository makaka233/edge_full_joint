"""REBUILD192, offline lower bounds on the H6-512 development tapes.

Run with python -B -m research.REBUILD192.frontier --run frontier_a.
No World, policy, optimisation, simulator event queue or training is invoked.
The auxiliary kernel only replays marked exogenous arrivals, computes route
lengths and relaxes restrictions. Seconds here are not achievable savings.

For a request of scale w arriving r seconds before a supply boundary let L be
its peak-supply bound. Let c be its no-contention latency at the current rates
on any host sequence it would use if all its stages stayed in this frame. If
it finishes before the boundary then actual >= w*c, otherwise actual >= r.
Thus max(L,min(w*c,r)) is safe. For the last frame all rates and the last D
continue through drain, so r=infinity. Matrices are fixed within each block
of eight frames. Prior draining references constrain capacity but are not
choices in places[]. Ignoring these constraints is an optimistic relaxation.

For uniform S, a D row selects sorted node floor(U * replicas). For any fixed
row this is nondecreasing in U. At an anchor stage j replace every other
stage by its independent best response, then minimize total bounded cost over
all nondecreasing node choices in U order (prefix minima). Even for a job that
crosses a frame we can assign its hypothetical node under the original row:
the r cap makes it safe. An entire business and block share the same row, so
take the maximum of their valid anchor lower bounds, not their sum. The DP
even permits unequal U intervals and does not enforce RAM, SSD, or pins.
"""
import argparse
import ctypes as C
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np

from research.REBUILD192.s_entropy import single_core
from simulation.catalog192 import AP, B, FIRST, M, draw, key, provision
from training import bound192 as original

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/"runs/results/REBUILD192"
PANELS = ((0, 12, 12), (24, 12, 12), (36, 8, 336))
LABEL = "h6_joint-512-base"
COLUMNS = ("peak_any", "frame_any", "frame_D_uniform_S", "frame_S_archived_D",
           "frame_both_fixed", "arrival_count", "boundary_caps_any", "boundary_caps_fixed")

# Compile the unmodified arrival-mass reference and an independent frame
# calculation in one private unit. Never create or modify the normal cache.
CPP = original._REPLAY + r"""
#include <vector>
#include <limits>
#include <stdexcept>
namespace front {
constexpr int AP=32, B=8, M=22, K=AP*B;
constexpr int begin[B+1]={0,2,5,8,11,14,17,20,22};
constexpr double INF=std::numeric_limits<double>::infinity();
struct Arrival {
    U id;
    int a, f;
    double scale, left, peak;
};
struct Ordered {
    double u;
    int pos;
};
inline double score(const Arrival& r,double c) {
    return std::max(r.peak,std::min(r.left,r.scale*c));
}
// Relax the actual sorted-replica rule to any nondecreasing assignment.
// Equal random variates may even be assigned different nodes. This can
// only weaken the bound. Use one common deployment over the whole block.
double monotone(const std::vector<Arrival>& jobs, const double* value, int n, int j, U policy) {
    if(jobs.empty()) return 0;
    std::vector<Ordered> order;
    order.reserve(jobs.size());
    for (int i=0;i<int(jobs.size());++i)
        order.push_back({uniform(policy^mix(jobs[i].id*M+j)),i});
    std::sort(order.begin(),order.end(),[](Ordered x,Ordered y){
        return x.u<y.u || (x.u==y.u && x.pos<y.pos);
    });
    std::vector<double> cost(n,0.);
    for(auto z:order) {
        const auto& r=jobs[z.pos];
        const double* c=value+((r.f*M+j)*AP+r.a)*n;
        double best=INF;
        for(int v=0;v<n;++v) {
            best=std::min(best,cost[v]);
            cost[v]=best+score(r,c[v]);
        }
    }
    return *std::min_element(cost.begin(),cost.end());
}

// Directed routes follow the exact immutable next-hop table. All service
// and transmission times below are per unit request scale.
struct Costs {
    int n, edges;
    const int *route,*dst,*entry;
    const double *work,*mb;
    std::vector<double> cpu, wire, radio, anchor, joint, locked;
    std::vector<int> nodes[M];
    Costs(int n_,int ne_,const int* rt,const int* dest,const int* ap,const double* w,const double* m):
        n(n_),edges(ne_),route(rt),dst(dest),entry(ap),work(w),mb(m),cpu(M*n),wire(n*n),
        radio(AP),anchor(8*M*AP*n),joint(K),locked(K){}
    void deploy(const std::uint8_t* x) {
        for(int j=0;j<M;++j) {
            nodes[j].clear();
            for(int v=0;v<n;++v) if(x[j*n+v]) nodes[j].push_back(v);
            if(nodes[j].empty()) throw std::runtime_error("coverage");
        }
    }
    void supply(const double* rates) {
        for(int i=0;i<M*n;++i) cpu[i]=work[i]/rates[i%n];
        for(int a=0;a<AP;++a) radio[a]=1./rates[n+edges+a];
        for(int u=0;u<n;++u) for(int v=0;v<n;++v) {
            int z=u;
            double path=0.;
            for(int h=0;z!=v;++h) {
                int e=route[z*n+v];
                if(h>=n || e<0 || e>=edges) throw std::runtime_error("route");
                path+=1./rates[n+e];
                z=dst[e];
            }
            wire[u*n+v]=path;
        }
    }
    void paths(int f) {
        std::vector<double> fw(3*n),back(n),tmp(n),d(n),next(n);
        for(int b=0;b<B;++b) for(int a=0;a<AP;++a) {
            const int lo=begin[b],hi=begin[b+1]-1, origin=entry[a];
            const double access=radio[a]*(mb[lo]+mb[M+b]);
            for(int v=0;v<n;++v)
                d[v]=fw[v]=access+mb[lo]*wire[origin*n+v]+cpu[lo*n+v];
            for(int j=lo+1;j<=hi;++j) {
                const double* prev=&fw[(j-lo-1)*n];
                double* cur=&fw[(j-lo)*n];
                std::fill_n(cur,n,INF);
                for(int u=0;u<n;++u) for(int v=0;v<n;++v)
                    cur[v]=std::min(cur[v],prev[u]+mb[j]*wire[u*n+v]);
                for(int v=0;v<n;++v) cur[v]+=cpu[j*n+v];
                for(int v:nodes[j]) {
                    double t=INF;
                    for(int u:nodes[j-1]) t=std::min(t,d[u]+mb[j]*wire[u*n+v]);
                    next[v]=t+cpu[j*n+v];
                }
                next.swap(d);
            }
            for(int v=0;v<n;++v) back[v]=mb[M+b]*wire[v*n+origin];
            double frozen=INF;
            for(int v:nodes[hi]) frozen=std::min(frozen,d[v]+back[v]);
            locked[a*B+b]=frozen;
            for(int j=hi;j>=lo;--j) {
                double* row=&anchor[((f*M+j)*AP+a)*n];
                for(int v=0;v<n;++v) row[v]=fw[(j-lo)*n+v]+back[v];
                if(j==hi) joint[a*B+b]=*std::min_element(row,row+n);
                if(j>lo) {
                    for(int u=0;u<n;++u) {
                        double t=INF;
                        for(int v=0;v<n;++v)
                            t=std::min(t,(back[v]+cpu[j*n+v])+mb[j]*wire[u*n+v]);
                        tmp[u]=t;
                    }
                    tmp.swap(back);
                }
            }
        }
    }
    double fixed(int a,int b,U id,U policy) const {
        int prev=entry[a];
        double t=radio[a]*(mb[begin[b]]+mb[M+b]);
        for(int j=begin[b];j<begin[b+1];++j) {
            const double u=uniform(policy^mix(id*M+j));
            const int v=nodes[j].at(int(u*nodes[j].size()));
            t+=mb[j]*wire[prev*n+v]+cpu[j*n+v];
            prev=v;
        }
        return t+mb[M+b]*wire[prev*n+entry[a]];
    }
};
}
EXPORTED int bounds(U source,U policy,int windows,int n,int edges,
    const int* route,const int* dst,const int* entry,const double* work,const double* mb,
    const double* flow,const double* caps,const int* history,const std::uint8_t* matrices,
    const double* peak,double* rows,U* digest,double* mass) {
    using namespace front;
    try {
        Costs c(n,edges,route,dst,entry,work,mb);
        U id=0,hash=0;
        long double weights[K]={};
        for(int block=0;block<windows;block+=8) {
            c.deploy(matrices+(block/8)*M*n);
            std::vector<Arrival> jobs[B];
            long double sum[8]={};
            for(int t=block;t<block+8;++t) {
                const double* cdf=flow+K*t;
                c.supply(caps+(n+edges+AP)*t);
                c.paths(t-block);
                const double end=(t+1)*900.;
                U state=source^mix(t+31);
                int seen[K]={};
                double now=t*900.;
                while(cdf[K-1]>0.) {
                    state+=0x9e3779b97f4a7c15ULL;
                    now-=std::log(uniform(state))/cdf[K-1];
                    if(now>=end) break;
                    state+=0x9e3779b97f4a7c15ULL;
                    const double z=uniform(state)*cdf[K-1];
                    const int mark=int(std::upper_bound(cdf,cdf+K,z)-cdf);
                    if(mark==K) return -2;
                    ++seen[mark];
                    const int a=mark/B,b=mark%B;
                    const double w=.5+uniform(source^mix(id+877));
                    const Arrival r{id,a,t-block,w,t==windows-1?INF:end-now,w*peak[mark]};
                    jobs[b].push_back(r);
                    const double fixed=c.fixed(a,b,id,policy);
                    sum[0]+=r.peak;
                    sum[1]+=score(r,c.joint[mark]);
                    sum[3]+=score(r,c.locked[mark]);
                    sum[4]+=score(r,fixed);
                    sum[5]+=1;
                    sum[6]+=w*c.joint[mark]>r.left;
                    sum[7]+=w*fixed>r.left;
                    weights[mark]+=w;
                    hash=mix(hash^mix(id+mark)^mix(U(now*1e6)));
                    ++id;
                }
                for(int k=0;k<K;++k) if(seen[k]!=history[K*t+k]) return t+1;
            }
            for(int b=0;b<B;++b) {
                double best=0.;
                for(int j=begin[b];j<begin[b+1];++j)
                    best=std::max(best,monotone(jobs[b],c.anchor.data(),n,j,policy));
                sum[2]+=best;
            }
            for(int i=0;i<8;++i) rows[(block/8)*8+i]=double(sum[i]);
        }
        for(int i=0;i<K;++i) mass[i]=double(weights[i]);
        *digest=hash;
        return 0;
    } catch(...) { return -1; }
}
"""


def check(cond, *why):
    if not cond:
        raise ArithmeticError(why)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, x):
    with path.open("x", encoding="utf8") as f:
        json.dump(x, f, allow_nan=False, default=lambda v:v.tolist(), indent=2)
        f.write("\n")


def compile_bound(out):
    # Exactly one private compiler job with its own cache.
    out.mkdir(parents=True, exist_ok=True)
    token = hashlib.sha256(CPP.encode()).hexdigest()[:16]
    for m in sorted(out.glob(token+"_*/build.json")):
        meta = json.loads(m.read_bytes())
        dll = m.parent/meta["binary"]
        check(sha(dll)==meta["sha"] and (m.parent/"bound.cpp").read_bytes()==CPP.encode(), "private kernel")
        return dll
    folder = Path(tempfile.mkdtemp(dir=out, prefix=token+"_"))
    path = folder/"bound.cpp"
    path.write_bytes(CPP.encode())
    lib = folder/("lower.dll" if os.name == "nt" else "lower.so")
    zig = BASE.parent/"REBUILD173/toolchain/ziglang/zig.exe"
    flags = ["-std=c++17", "-O3", "-DNDEBUG", "-fexceptions", "-fno-fast-math"]
    if zig.is_file():
        cache = BASE/"s_probe_native/global"
        if cache.is_dir():
            shutil.copytree(cache,folder/"global")
        cmd = [str(zig),"build-lib","-j1","-dynamic","-O","ReleaseFast","-lc++","-cflags",
               *flags,"--",str(path),"-femit-bin="+str(lib)]
    else:
        cmd = [os.getenv("CXX") or shutil.which("g++"),*flags,"-fPIC","-shared",str(path),"-o",str(lib)]
    env = dict(os.environ, ZIG_LOCAL_CACHE_DIR=str(folder/"local"), ZIG_GLOBAL_CACHE_DIR=str(folder/"global"),
               TEMP=str(folder), TMP=str(folder), TMPDIR=str(folder))
    with (folder/"compile.log").open("xb") as f:
        rc = subprocess.run(cmd, env=env, cwd=folder, stdout=f, stderr=subprocess.STDOUT)
    if rc.returncode or not lib.is_file():
        raise RuntimeError((folder/"compile.log").read_text("utf8", errors="replace")[-2500:])
    save(folder/"build.json", dict(command=cmd, binary=lib.name, sha=sha(lib), source=sha(path)))
    return lib


class Kernel:
    def __init__(self, out):
        self.path = compile_bound(out)
        dll = C.CDLL(str(self.path))
        u, i, p = C.c_uint64, C.c_int, C.c_void_p
        self.compute = dll.bounds
        self.compute.argtypes = [u, u, i, i, i]+[p]*13
        self.compute.restype = i
        dll.replay.argtypes = [u, i]+[p]*4
        dll.replay.restype = i
        # Private binding only. Preserve the exact bound192.py Python
        # checks and C++ reference source. No writes to the original cache.
        spec = importlib.util.spec_from_file_location("_frontier_reference", original.__file__)
        self.ref = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.ref)
        self.ref._kernel = lambda: dll.replay

    def evaluate(self, s, tape, history, digest, x):
        f = len(history)
        cdf, caps = tape
        check(f > 0 and f%8 == 0 and x.shape == (f//8, M, s.n) and x.dtype == np.uint8
              and np.isin(x,[0,1]).all() and (x.sum(2)>0).all(), "matrices")
        check(caps.shape == (f,s.n+s.edges+AP) and np.isfinite(caps).all() and caps.min()>0., "supply")
        mass = self.ref.request_mass(s, history, cdf, digest)
        peak = self.ref.unit_seconds(s, caps.max(0))
        old = (mass*peak).sum()
        direct = np.zeros_like(mass)
        rows = np.empty((f//8, len(COLUMNS)), np.float64)
        actual = np.empty(1, np.uint64)
        arr = [s.route, s.dst, s.entry, s.work, s.mb, cdf, caps, history, x, peak, rows, actual, direct]
        types = [np.int32]*3+[np.float64]*4+[np.int32, np.uint8, np.float64, np.float64, np.uint64, np.float64]
        check(all(a.dtype == t and a.flags.c_contiguous for a,t in zip(arr,types,strict=True)), "native layout")
        check(s.route.shape == (s.n,s.n) and s.dst.shape == (s.edges,) and s.entry.shape == (AP,)
              and s.work.shape == (M,s.n) and s.mb.shape == (M+B,)
              and s.dst.min() >= 0 and s.dst.max() < s.n and s.entry.min() >= 0 and s.entry.max() < s.n, "geometry")
        status = self.compute(key(s.split,s.index,"arrival"),key(s.split,s.index,("S",0)),
                              f,s.n,s.edges,*(v.ctypes.data for v in arr))
        check(status == 0 and actual[0] == digest, "external replay", status)
        np.testing.assert_array_equal(rows[:,5], history.reshape(-1,8*AP*B).sum(1))
        np.testing.assert_allclose(direct, mass, rtol=1e-12, atol=1e-10)
        np.testing.assert_allclose(rows[:,0].sum(), old, rtol=1e-12)
        check(np.isfinite(rows).all() and rows.min() >= 0, "nonfinite")
        for lo,hi in ((0,1),(1,2),(1,3),(2,4),(3,4)):
            check((rows[:,lo] <= rows[:,hi]+1e-9*(1+rows[:,hi])).all(), "ordering", lo,hi)
        return rows, mass

PHYSICS = ("simulation/edge192/engine.cpp", "simulation/catalog192.py", "simulation/world192.py",
           "training/ensemble192.py")
SOURCES = (*PHYSICS,"training/bound192.py","research/REBUILD192/frontier.py",
           "research/REBUILD192/s_entropy.py")


def stats(cases):
    n = sum(r["requests"] for r in cases)
    actual = sum(r["cost"] for r in cases)/n
    results = {name:sum(r["bound_totals"][name] for r in cases)/n for name in COLUMNS[:5]}
    return dict(systems=len(cases), requests=n, actual_s=actual, lower_s=results,
                boundary_caps={k:sum(r[k] for r in cases) for k in COLUMNS[6:]},
                max_relative_radio_error=max(r["radio_error"] for r in cases),
                top_backlog=max(r["backlog"] for r in cases))


def validate_panel(first, count, steps):
    path = BASE/f"h6_dev_{first}_512"
    run, sources, overview = [json.loads((path/(f+".json")).read_bytes())
                             for f in ("run","sources","summary")]
    argv = run["argv"]
    for name,value in (("--first",first),("--systems",count),("--steps",steps),
                       ("--at",512),("--source","h6_joint")):
        check(argv[argv.index(name)+1] == str(value), "archive plan", name)
    check(set(sources) == {LABEL}, "source", sources)
    for f in PHYSICS:
        check(run["hashes"][Path(f).name] == sha(ROOT/f), "source changed", f)
    check(sorted(p.name for p in path.glob("*.npz")) ==
          sorted(f"{j}_{LABEL}_0.npz" for j in range(first,first+count)), "missing or extra archive")
    meta = dict(run=path.name, revision=run["revision"], checkpoint_sha=sources[LABEL],
                model=LABEL, dll=run["dll"], steps=steps,
                sha={p.name:sha(p) for p in (path/"run.json",path/"sources.json",path/"summary.json")})
    return path,meta,overview["results"][LABEL]


def case(kernel, folder, i, steps):
    json_path = folder/f"{i}.json"
    npz_path = folder/f"{i}_{LABEL}_0.npz"
    data = json.loads(json_path.read_bytes())
    check(set(data) == {LABEL} and len(data[LABEL]) == 1, i)
    row = data[LABEL][0]
    s = provision(draw("dev", i))
    check((row["index"],row["seed"],row["steps"],row["split"],row["arm"],row["nodes"]) ==
          (i,key("dev",i,"eval"),steps,"dev",0,s.n), i)
    with np.load(npz_path,allow_pickle=False) as z:
        hist, x, f, exposure, offered, work = [z[k] for k in ("history","x","frames","exposure","offered","resources")]
        check(row["requests"] == hist.sum() == z["hist"].sum() == f[:,0].sum() == f[:,1].sum()
              and row["requests"]>0 and f[-1,23]==0 and f[:,4].max()==row["backlog"], i, "drain")
        np.testing.assert_array_equal(f[:,0], hist.sum((1,2)))
        np.testing.assert_array_equal(f[:,23], np.cumsum(f[:,0]-f[:,1]))
        np.testing.assert_allclose([f[-1,20], f[:,3].sum(), exposure.sum(), row["delay"]*row["requests"]],
                                   row["total"],rtol=1e-8)
        for a in (s.ram,s.disk):
            check((np.einsum("tij,i->tj",x,a[:M].astype(np.int64)) <= a[M:]).all(), "capacity", i)
    cdf,caps = s.exogenous(steps*8)
    np.testing.assert_array_equal(caps.reshape(steps,8,-1).sum(1)*900., offered[:,2])
    rows, mass = kernel.evaluate(s,(cdf,caps),hist,row["hash"],x)
    # Independent physical cross-check: both access directions are
    # compulsory and multiplied by exactly the same request scale.
    radio = mass @ (s.mb[FIRST[:-1]]+s.mb[M:])
    actual = work[-AP:,1]
    np.testing.assert_allclose(radio, actual, rtol=1e-9,atol=1e-9)
    error = np.max(np.abs(radio-actual)/np.maximum(1.,actual))
    total = rows.sum(0)
    check(total[4] <= row["total"]*(1+1e-9), "bound violation", i)
    return dict(index=i, steps=steps, nodes=s.n, cost=row["total"], requests=row["requests"],
                actual_s=row["delay"], arrival_digest=row["hash"], backlog=row["backlog"],
                drain=row["drain"], radio_error=error,
                file_sha={p.name:sha(p) for p in (json_path,npz_path)},
                generated_sha={k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in
                               (("cdf",cdf),("caps",caps),("mass",mass))},
                bound_totals=dict(zip(COLUMNS[:5],total[:5])),
                lower_s=dict(zip(COLUMNS[:5],total[:5]/row["requests"])),
                **{k:int(v) for k,v in zip(COLUMNS[6:],total[6:])}), rows


def main(argv=None):
    p = argparse.ArgumentParser(description="Offline one-core lower bounds",allow_abbrev=False)
    p.add_argument("--run", required=True)
    name = p.parse_args(argv).run
    check(name.startswith("frontier_") and name.isidentifier(),"output")
    with single_core() as cpu:
        started=time.perf_counter()
        out=BASE/name
        kernel=Kernel(out)
        folder=Path(tempfile.mkdtemp(dir=out,prefix="evidence_"))
        scripts={f:sha(ROOT/f) for f in SOURCES}
        run=dict(command=["python","-B","-m","research.REBUILD192.frontier","--run",name],
                 revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                 source_sha=scripts, affinity=cpu, columns=COLUMNS,
                 compiler=kernel.path.parent.name, kernel_sha=sha(kernel.path))
        save(folder/"run.json",run)
        print(folder,flush=True)
        panels={}
        all_cases=[]
        provenance=[]
        for first,count,steps in PANELS:
            path,meta,official=validate_panel(first,count,steps)
            provenance.append(meta)
            group=[]
            for index in range(first,first+count):
                t=time.perf_counter()
                record, per_step = case(kernel,path,index,steps)
                record["seconds"]=time.perf_counter()-t
                with (folder/f"{index}.npy").open("xb") as f:
                    np.save(f,per_step,allow_pickle=False)
                record["step_sha"]=sha(folder/f"{index}.npy")
                save(folder/f"{index}.json",record)
                group.append(record)
                print(index,record["requests"],round(record["seconds"],2),flush=True)
            result=stats(group)
            check(official["requests"]==result["requests"] and official["cases"]==len(group),"rollup")
            np.testing.assert_allclose(official["delay"], result["actual_s"],rtol=1e-12)
            panels[f"{first}-{first+count-1}"]=result
            all_cases.extend(group)
        check(len({p["checkpoint_sha"] for p in provenance})==1 and len(all_cases)==32,"coverage")
        panels["combined_day"]=stats(all_cases[:24])
        check(scripts=={f:sha(ROOT/f) for f in SOURCES},"source changed")
        summary=dict(panels=panels, archives=provenance, elapsed_s=time.perf_counter()-started,
                     evidence={p.name:sha(p) for p in folder.glob("*.json")},
                     interpretation=[
                         "All requests, including natural settlement. Seconds per request, weighted by all actual arrivals. NP arrays store lower-bound totals by arrival block, never frame cost-to-go.",
                         "peak_any: bound192 envelope with every resource at its own maximum over the complete stream.",
                         "frame_any: arbitrary D and S, arbitrary placement and best route at current rates, capped at frame boundary, then floored by peak_any per request.",
                         "frame_D_uniform_S: D free but uniform S fixed with original keys and sorted rows. Maximum of anchor bounds per business and 2h block. Invalid for arbitrary S or sub-block redeployment.",
                         "frame_S_archived_D: S free conditional on unchanged archived D matrices. Any pin conflict can only reduce feasibility. Not a bound for a D policy adapting after alternative S.",
                         "frame_both_fixed: original D sequence and original uniform S. This is conditional even on routing keys. No bound on a different deployment policy.",
                         "Each inequality is for exact physical arithmetic. Native doubles, tolerance 1e-9 for comparison; no formal interval rounding certificate.",
                         "Peak rates and exogenous arrivals are offline information. Relaxations omit contention and management delays. Actual-minus-lower is not an achievable gain, estimate of optimum, or training signal."
                     ])
        save(folder/"summary.json",summary)
        print(json.dumps(panels,default=lambda v:v.tolist()))
        return summary


if __name__=="__main__":
    main()
