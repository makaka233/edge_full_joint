"""REBUILD192, isolated native S cost and score audit. Never updates a model.

Invoke main(argv) through the existing project entry. --run s_smoke_a --smoke
uses only a small audit and a short physical comparison. --run s_cost_a is
the independent one-day measurement panel.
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
from simulation import world192 as baseline
from simulation.catalog192 import BUS, M, key, draw, provision
from simulation.world192 import OUT, SRC, STEP
from training.management192 import config
from training.run192 import start, write, control
from training.speed192 import equal, fingerprint, read, sha

HEADER = SRC/"experimental/s_score.hpp"
BUILDS = OUT/"s_probe_native"
ENGINE = "ad6bad56efb37cf0fa20bed2921085d0a925a3fb8c960be71153d6a71b7c3676"
METRICS = ("events", "free", "scored_candidates", "drain_events", "drain_free", "max_candidates",
           "sum_logp", "max_probability_error", "max_gap", "min_selected_logp", "noise_span",
           "outside_noise_span", "final_area", "trace_rows", "fixed_bytes", "candidate_bytes")
MODES = ("uniform", "forward", "score")
MICRO, SMOKE = 19298011, 19298012
PANEL = (19298021, 19298022, 19298023, 19298024)
STRESS = 1.5

EXPORTS = """
EXPORT int e192_probe_begin(World* w, double cutoff, int trace) {
    try { w->ss.begin(cutoff,trace!=0); return 0; }
    catch(const std::exception& e) {error=e.what(); return -1;}
}
EXPORT int e192_probe_report(World* w, double* out, int size) {
    try { w->ss.report(out,size); return 0; }
    catch(const std::exception& e) {error=e.what(); return -1;}
}
EXPORT int e192_probe_trace(World* w, double* out, u64 size) {
    if (!w->ss.closed || size!=w->ss.trace.size()) return -1;
    std::copy(w->ss.trace.begin(),w->ss.trace.end(),out);
    return 0;
}
"""


def require(ok, message):
    if not ok:
        raise ArithmeticError(message)


def physical():
    return {p.name: sha(p) for p in sorted(SRC.iterdir()) if p.suffix in (".hpp", ".cpp")}


def compiler():
    zig = OUT.parent/"REBUILD173/toolchain/ziglang/zig.exe"
    return [str(zig), "c++"] if zig.is_file() else [os.getenv("CXX") or shutil.which("g++")]


def original():
    # Require a pre-existing standard binary. Do not rebuild or change its cache.
    files = physical()
    require(files["engine.cpp"] == ENGINE, "unexpected engine source")
    info = dict(source=files, version=subprocess.check_output(compiler()+["--version"], text=True),
                flags=["-O3", "-std=c++17", "-DNDEBUG", "-shared"]+([] if os.name == "nt" else ["-fPIC"]))
    tag = hashlib.sha256(json.dumps(info,sort_keys=True).encode()).hexdigest()[:20]
    path = OUT/"native"/(tag+(".dll" if os.name=="nt" else ".so"))
    manifest = read(path.with_suffix(".json"))
    require(all(manifest[k] == v for k,v in info.items()) and manifest["sha"] == sha(path), "baseline hash")
    require(Path(baseline.load()._name) == path, "incompatible physical library")
    return path,info


def instrument():
    # Each hook must match one reviewed point in the original engine.
    require(sha(SRC/"engine.cpp") == ENGINE, "source changed")
    code = (SRC/"engine.cpp").read_text("utf8")
    hooks = [
        ('#include "processor.hpp"', '#include "processor.hpp"\n#include "experimental/s_score.hpp"'),
        ('struct World {', 'struct World {\n    SScore ss;'),
        ('        int choice=int(u*p.size());',
         '        int choice=int(u*p.size());\n        ss.prepare(p.size(),weights);'),
        ('                    s+=w[7]*std::tanh(v);',
         '                    const double hidden=std::tanh(v);\n'
         '                    s+=w[7]*hidden; ss.bank[c].h[h]=hidden;'),
        ('                if(g>best){best=g;choice=c;}++c;',
         '                ss.observe(c,x,s);\n                if(g>best){best=g;choice=c;}++c;'),
        ('        j.to=p[choice];',
         '        ss.record(j.key,j.i,j.at,now,area.value+(now-last)*active,p,choice,weights);\n'
         '        j.to=p[choice];'),
        ('            terminal=true;', '            ss.close(area.value);\n            terminal=true;')]
    for old,new in hooks:
        require(code.count(old)==1, old)
        code = code.replace(old,new)
    return (code+EXPORTS).encode()


def build():
    _, info = original()
    generated = instrument()
    files = info["source"]
    inputs = dict(**info, header=sha(HEADER), generated=hashlib.sha256(generated).hexdigest(),
                  compiler=compiler(), include=str(SRC))
    token = hashlib.sha256(json.dumps(inputs,sort_keys=True).encode()).hexdigest()[:20]
    BUILDS.mkdir(exist_ok=True, parents=True)
    name = "s_score.dll" if os.name=="nt" else "s_score.so"
    for path in sorted(BUILDS.glob(token+"_*/manifest.json")):
        meta = read(path)
        binary = path.parent/name
        require(meta["inputs"] == inputs and meta["sha"] == sha(binary) and
                sha(path.parent/"engine.cpp") == inputs["generated"], "changed probe binary")
        return binary
    dest = Path(tempfile.mkdtemp(dir=BUILDS,prefix=token+"_"))
    src = dest/"engine.cpp"
    with src.open("xb") as f:
        f.write(generated)
    units = [str(src if k=="engine.cpp" else SRC/k) for k in files if k.endswith(".cpp")]
    binary = dest/name
    command = compiler()+info["flags"]+["-I",str(SRC)]+units+["-o",str(binary)]
    env = dict(os.environ, ZIG_LOCAL_CACHE_DIR=str(BUILDS/"local"), ZIG_GLOBAL_CACHE_DIR=str(BUILDS/"global"),
               TMP=str(dest),TEMP=str(dest),TMPDIR=str(dest))
    with (dest/"compile.log").open("xb") as f:
        rc = subprocess.run(command,cwd=dest,stdout=f,stderr=subprocess.STDOUT,env=env)
    if rc.returncode:
        raise RuntimeError((dest/"compile.log").read_text("utf8", errors="replace")[-3000:])
    require(files==physical() and sha(HEADER)==inputs["header"] and sha(src)==inputs["generated"],
            "source changed during compile")
    write(dest/"manifest.json",dict(inputs=inputs,command=command,sha=sha(binary)))
    return binary


def independent():
    binary = build()
    spec = importlib.util.spec_from_file_location("_s_measure_world192",baseline.__file__)
    engine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(engine)
    engine.compile_lib = lambda: binary
    lib = engine.load()
    require(lib._handle!=baseline.load()._handle, "probe must have separate module and binary")
    lib.e192_probe_begin.argtypes = [C.c_void_p,C.c_double,C.c_int]
    lib.e192_probe_report.argtypes = [C.c_void_p,C.c_void_p,C.c_int]
    lib.e192_probe_trace.argtypes = [C.c_void_p,C.c_void_p,C.c_uint64]
    for k in ("begin", "report", "trace"):
        getattr(lib, "e192_probe_"+k).restype = C.c_int
    return engine


def workload(index, frames, density=1.):
    """Independent audit system. One legal diagnostic matrix, held through drain."""
    s = provision(draw("audit",index))
    external = s.exogenous(frames,density=density)
    pins = np.zeros((M,s.n),np.uint8)
    x = control(s,pins,"free",key("audit",index,"s_probe_matrix"),external[1][0])
    rng = np.random.default_rng(key("audit",index,"native-S"))
    net = rng.normal(0.,.25,64)
    return s,external,x,net


def memory():
    # Sample the process high-water mark outside the timer. No claim of a
    # per-call allocation peak (the process may already have peaked).
    if os.name=="nt":
        class Counters(C.Structure):
            _fields_ = [("cb",C.c_uint32),("faults",C.c_uint32),
                        ("peak",C.c_size_t),("rss",C.c_size_t),("rest",C.c_size_t*6)]
        kernel = C.WinDLL("kernel32")
        kernel.GetCurrentProcess.restype=C.c_void_p
        api=C.WinDLL("psapi").GetProcessMemoryInfo
        api.argtypes=[C.c_void_p,C.c_void_p,C.c_uint32]
        v=Counters()
        v.cb=C.sizeof(v)
        require(api(kernel.GetCurrentProcess(),C.byref(v),v.cb),"RSS unavailable")
        return dict(rss=v.rss,peak=v.peak)
    import resource,sys
    return dict(peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=="darwin" else 1024))


def report(engine, w, capture):
    out=np.zeros(len(METRICS)+128)
    if w.lib.e192_probe_report(w.h,engine.ptr(out),out.size):
        raise engine.native_error()
    require(np.isfinite(out).all(),"non-finite S report")
    values=dict(zip(METRICS,out[:len(METRICS)],strict=True))
    gradient=out[-64:].copy()
    score=out[-128:-64].copy()
    trace=np.empty((int(values["trace_rows"]),16))
    if capture:
        require(not w.lib.e192_probe_trace(w.h,engine.ptr(trace),trace.size),"incomplete S trace")
    else:
        require(not trace.size,"unexpected event storage")
    require(values["max_probability_error"]<1.e-12 and values["sum_logp"]<=0.,"invalid S likelihood")
    return dict(**values,score=score,gradient=gradient,
                gradient_norm=np.linalg.norm(gradient)),trace


def measure(other, data, mode, *, block=STEP, capture=False):
    s,external,x,net=data
    frames=len(external[0])
    require(mode in MODES and frames%block==0 and (not capture or mode=="score"),"bad timing mode")
    engine = other if mode=="score" else baseline
    wnet = None if mode=="uniform" else net
    stats, trace = None, None
    memory0 = memory()
    times,proc,observed=[],[],{k:[] for k in ("x","pins","residual","cached","digest",
                                            "step_resources","step_pairs")}
    with engine.World(s,frames,tape=external,management=config(s,100.),neural=wnet) as w:
        if mode=="score" and w.lib.e192_probe_begin(w.h,frames*900.,int(capture)):
            raise engine.native_error()
        for _ in range(frames//block):
            cpu=time.process_time_ns()
            t=time.perf_counter_ns()
            w.advance(x,block)
            times.append(time.perf_counter_ns()-t)
            proc.append(time.process_time_ns()-cpu)
            observed["x"].append(w.previous.copy())
            for k in ("pins","residual","cached","digest"):
                observed[k].append(getattr(w,k).copy())
            observed["step_resources"].append(w.last[0])
            observed["step_pairs"].append(w.last[1])
        physical={k:np.stack(v) for k,v in observed.items()}
        physical.update(history=w.history,frames=w.out,hist=w.hist,pulls=np.asarray(w.pulls),
                        resources=w.resources_sum,pairs=w.pairs_sum,exposure=np.asarray(w.exposure))
        row=w.summary()
        if mode=="score":
            stats,trace=report(engine,w,capture)
            require(stats["events"]==row["decisions"] and stats["free"]==row["free"] and
                    stats["scored_candidates"]>=2*row["free"] and
                    stats["drain_free"]<=stats["drain_events"],"dispatch counter")
            require(stats["final_area"]==w.out[-1,21],"drain integration")
            np.testing.assert_allclose(stats["final_area"],row["total"],rtol=1.e-8)
    f=physical["frames"]
    require(np.all(physical["x"]==x) and f[-1,23]==0 and
            f[:,0].sum()==f[:,1].sum()==row["requests"],"execution or drain")
    np.testing.assert_array_equal(np.cumsum(f[:,0]-f[:,1]),f[:,23])
    np.testing.assert_array_equal(physical["pairs"][:,:,0].sum(1),physical["history"].sum((0,1))[BUS])
    np.testing.assert_array_equal(physical["resources"][:,0],physical["resources"][:,5])
    np.testing.assert_allclose(physical["exposure"].sum(1),f[:,3].reshape(-1,block).sum(1),
                               rtol=2.e-8,atol=1.e-7)
    # MI and Mbit in endpoints of each interval. Drain continues at the
    # last frame's supply and can have additional stage admissions.
    available=external[1].reshape(-1,block,w.resources).sum(1)*900.
    available[-1]+=external[1][-1]*(row["elapsed_physical"]-frames*900.)
    remaining=physical["residual"][:,:,1]
    delivered=physical["step_resources"][:,:,1]-np.diff(remaining,axis=0,prepend=np.zeros_like(remaining[:1]))
    utilization=delivered/available
    require(utilization.min()>=-1.e-8 and utilization.max()<=1.+1.e-8,"capacity conservation")
    np.testing.assert_allclose(delivered.sum(0),physical["resources"][:,1],rtol=1.e-8,atol=1.e-6)
    physical.update(available=available,delivered=delivered)
    require(np.all(physical["pulls"][1:]==0),"unexpected repeat activation")
    timer=dict(wall_ns=sum(times),cpu_ns=sum(proc),steps_ns=times,steps_cpu_ns=proc,
               admitted=f[:,0].reshape(-1,block).sum(1),completed=f[:,1].reshape(-1,block).sum(1),
               decisions=f[:,6].reshape(-1,block).sum(1),free=f[:,7].reshape(-1,block).sum(1),
               wall_ns_per_request=sum(times)/row["requests"],wall_ns_per_stage=sum(times)/row["decisions"],
               max_utilization=utilization.max(1),process_before=memory0,process_after=memory())
    return physical,row,stats,trace,timer


def mix(v):
    v=np.asarray(v,dtype=np.uint64)
    v=(v^(v>>30))*np.uint64(0xbf58476d1ce4e5b9)
    v=(v^(v>>27))*np.uint64(0x94d049bb133111eb)
    return v^(v>>31)


def uniform(counter, stream):
    word=mix(mix(counter)^np.uint64(stream))
    return ((word>>12).astype(np.float64)+.5)*2.**-52


def likelihood(weights, features, starts):
    w=weights.reshape(8,8)
    hidden=np.tanh(features@w[:,:6].T+w[:,6])
    logits=hidden@w[:,7]
    lengths=np.diff(np.r_[starts,len(features)])
    delta=logits-np.repeat(np.maximum.reduceat(logits,starts),lengths)
    logp=delta-np.repeat(np.log(np.add.reduceat(np.exp(delta),starts)),lengths)
    return hidden,logits,logp


def trace_check(data, stats, trace):
    """All micro events, including forced and drain choices. No resimulation."""
    s,(cdf,caps),x,net=data
    keys,stage,t,area,count,choice,node,source,score,lp=trace[:,:10].T
    require(np.isfinite(trace).all() and np.min(np.diff(t))>=0 and np.min(np.diff(area))>=-1.e-8,
            "event clocks")
    loc=np.flatnonzero(np.r_[True,(keys[1:]!=keys[:-1]) | (stage[1:]!=stage[:-1])])
    sizes=np.diff(np.r_[loc,len(trace)])
    np.testing.assert_array_equal(sizes,count[loc])
    np.testing.assert_array_equal(trace[:,:6],np.repeat(trace[loc,:6],sizes,axis=0))
    require(len(loc)==stats["events"] and (sizes>1).sum()==stats["free"] and
            sizes[sizes>1].sum()==stats["scored_candidates"] and
            np.count_nonzero(t[loc]>=len(cdf)*900.)==stats["drain_events"],"lost trace")
    require(np.unique(keys[loc]*M+stage[loc]).size==len(loc),"repeated request/stage")
    nodes=[np.flatnonzero(row) for row in x]
    np.testing.assert_array_equal(node,np.concatenate([nodes[int(k)] for k in stage[loc]]))
    chosen=node==choice
    np.testing.assert_array_equal(np.add.reduceat(chosen,loc),np.ones(len(loc)))
    forced=count==1
    require((score[forced]==0.).all() and (lp[forced]==0.).all(),"forced logp")
    idx=~forced
    require(idx.any(),"empty free trace")
    feats=trace[idx,10:]
    chosen=chosen[idx]
    req=keys[idx].astype(np.uint64)
    j=stage[idx].astype(int)
    host=node[idx].astype(int)
    starts=np.flatnonzero(np.r_[True,(req[1:]!=req[:-1]) | (j[1:]!=j[:-1])])
    np.testing.assert_array_equal(feats[:,0],.5+uniform(req+877,key(s.split,s.index,"arrival")))
    np.testing.assert_allclose(feats[:,1],s.work[j,host]/500.,rtol=1.e-14)
    frame=np.minimum((t[idx]//900).astype(int),len(cdf)-1)
    np.testing.assert_allclose(feats[:,2],caps[frame,host]/3000.,rtol=1.e-14)
    np.testing.assert_array_equal(feats[:,4],source[idx]==host)
    require(np.all(feats[:,[3,5]]>=0) and np.all(feats[feats[:,4]>0,5]==0),"queue or colocation")
    hidden,logits,logp=likelihood(net,feats,starts)
    np.testing.assert_allclose(logits,score[idx],atol=1.e-12,rtol=1.e-12)
    np.testing.assert_allclose(logp,lp[idx],atol=1.e-12,rtol=1.e-12)
    np.testing.assert_allclose(logp[chosen].sum(),stats["sum_logp"],rtol=1.e-12)
    counters=(req*M+j.astype(np.uint64))*s.n+host.astype(np.uint64)
    g=logits-np.log(-np.log(uniform(counters,key(s.split,s.index,("S",0)))))
    np.testing.assert_array_equal(g[chosen],np.maximum.reduceat(g,starts))
    residual=stats["final_area"]-area[idx]
    require(residual.min()>=-1.e-8,"negative future cost")
    def exact(multiplier):
        coeff=(chosen-np.exp(logp))*multiplier
        du=coeff[:,None]*(1.-hidden**2)*net.reshape(8,8)[:,7]
        return np.column_stack((du.T@feats,du.sum(0),coeff@hidden)).ravel()
    def relative(a,b):
        return float(np.linalg.norm(a-b)/max(1.,np.linalg.norm(b)))
    score_error=relative(stats["score"],exact(1.))
    physical_error=relative(stats["gradient"],exact(residual))
    # Differentiate log likelihood on the observed path with states,
    # sampled node IDs, arrival keys and time-to-go costs held constant.
    fd=np.empty(64)
    eps=2.e-6
    for k in range(64):
        d=np.zeros(64)
        d[k]=eps
        hi=likelihood(net+d,feats,starts)[2][chosen]
        lo=likelihood(net-d,feats,starts)[2][chosen]
        fd[k]=residual[chosen]@((hi-lo)/(2*eps))
    numeric_error=relative(stats["gradient"],fd)
    require(max(score_error,physical_error)<1.e-8 and numeric_error<1.e-6,"streamed gradient")
    return dict(max_logp_error=np.max(np.abs(logp-lp[idx])),score_relative=score_error,
                integral_relative=physical_error,finite_difference_relative=numeric_error,
                parameters=64,epsilon=eps,trace_rows=len(trace),forced=forced.sum(),checked=len(loc),
                convention="Unnormalized positive total residence cost. Fixed-trajectory likelihood surrogate.")


def noise_check():
    # Analytic counterexample, not a change to the sampled policy.
    low=2.**-53
    span=np.log(-np.log(low))-np.log(-np.log(1.-low))
    gap=41.
    require(span<gap and np.exp(-gap)>0,"noise counterexample")
    return dict(min_uniform=low,max_uniform=1.-low,span=span,example_gap=gap,
                ideal_low_probability=np.exp(-gap)/(1.+np.exp(-gap)),representable_low_wins=False,
                note="Gap above span certifies unreachable. Smaller gaps do not prove exact continuous probabilities.")


def micro(other, folder=None):
    data=workload(MICRO,3,.02)
    physical,row,stats,trace,_=measure(other,data,"score",block=1,capture=True)
    base,reference,_,_,_=measure(other,data,"forward",block=1)
    equal(physical,base,"micro physical")
    require(row==reference,"micro summary")
    joined,joined_row,joined_stats,joined_trace,_=measure(other,data,"score",block=3,capture=True)
    require(row==joined_row,"segmentation")
    equal(joined,{k:physical[k] for k in ("history","frames","hist")},"split output")
    equal(joined_stats,stats,"split score")
    np.testing.assert_array_equal(joined_trace,trace)
    for k in ("resources","pairs"):
        np.testing.assert_allclose(physical[k],joined[k],rtol=1.e-10,atol=1.e-8)
    np.testing.assert_allclose(physical["exposure"].sum(0),joined["exposure"].sum(0),rtol=1.e-10,atol=1.e-8)
    checked=trace_check(data,stats,trace)
    if folder:
        with (folder/"micro.npz").open("xb") as f:
            np.savez_compressed(f,**physical,trace=trace,net=data[3],cdf=data[1][0],caps=data[1][1])
    return dict(system=MICRO,frames=3,density=.02,physical=row,score=stats,checks=checked,
                exact_physical=True,segmented=True,
                trace_columns="request stage time area candidate_count chosen node from logit logp scale work rate qcpu local qfirst",
                archive_sha256=sha(folder/"micro.npz") if folder else None)


def metrics(times, rows, stats):
    u,f,g = [times[k]["wall_ns"] for k in MODES]
    req, decisions, free = [rows["forward"][k] for k in ("requests","decisions","free")]
    candidates=stats["scored_candidates"]
    return dict(requests=req, decisions=decisions, free=free, candidates=candidates,
                ns_per_decision=[v/decisions for v in (u,f,g)],
                ns_per_request=[v/req for v in (u,f,g)],
                forward_minus_uniform_ns_per_free=(f-u)/free if free else None,
                score_minus_forward_ns_per_free=(g-f)/free if free else None,
                score_minus_forward_ns_per_candidate=(g-f)/candidates if candidates else None,
                ratio_score_forward=g/f)


def compare(other, folder, index, steps, stress, repeats, log, offset):
    density=STRESS if stress else 1.
    data=workload(index,steps*STEP,density)
    s,(cdf,caps),x,net=data
    name=str(index)+("_stress" if stress else "_base")
    common=dict(index=index, steps=steps, density=density, stress_only=stress,
                nodes=s.n, directed_links=s.edges, copies=x.sum(1), name=name,
                inputs=fingerprint(dict(matrix=x,weights=net,arrivals=cdf,capacities=caps)))
    previous,reference={},None
    aggregate={k:0 for k in MODES}
    first,interior,final=({k:0 for k in MODES} for _ in range(3))
    for repeat in range(repeats):
        shift=(offset+repeat)%len(MODES)
        order=MODES[shift:]+MODES[:shift]
        rows,times={},{}
        for mode in order:
            ledger,row,score,_,clock=measure(other,data,mode)
            key_name="uniform" if mode=="uniform" else "neural"
            if key_name in previous:
                equal(ledger,previous[key_name],name+" / "+mode)
            else:
                previous[key_name]=ledger
            rows[mode],times[mode]=row,clock
            aggregate[mode]+=clock["wall_ns"]
            first[mode]+=clock["steps_ns"][0]
            interior[mode]+=sum(clock["steps_ns"][1:-1])
            if steps>1:
                final[mode]+=clock["steps_ns"][-1]
            if mode=="score":
                if reference is None:
                    reference=score
                else:
                    equal(score,reference,"score repeat")
        require(rows["forward"]==rows["score"],"neural outcome")
        require(len({(r["requests"],r["decisions"],r["hash"]) for r in rows.values()})==1,"flow mismatch")
        equal(previous["uniform"],{k:previous["neural"][k] for k in ("history","x")},"paired external")
        rec=dict(name=name,repeat=repeat,order=order,times=times,
                 costs=metrics(times,rows,reference),exact_forward_score=True)
        print(json.dumps(rec,allow_nan=False,default=lambda x:x.tolist()),file=log,flush=True)
    with (folder/(name+".npz")).open("xb") as fp:
        np.savez_compressed(fp,**{k+"_"+field:a for k,d in previous.items() for field,a in d.items()},
                            weights=net)
    require(reference["trace_rows"]==0,"event memory leak")
    print(name,"completed",rows["forward"]["requests"],"free",rows["forward"]["free"],
          "peak",rows["forward"]["backlog"],"summed ns",aggregate,flush=True)
    return dict(**common,physical=rows,score=reference,wall_ns=aggregate,
                cold_ns=first,interior_ns=interior,final_ns=final if steps>1 else None,
                physical_sha256=sha(folder/(name+".npz")),
                repeat_count=repeats,physical_hashes={k:fingerprint(v) for k,v in previous.items()})


def summarize(cases):
    sums={mode:dict(wall_ns=sum(r["wall_ns"][mode] for r in cases)) for mode in MODES}
    counts={"forward":{k:sum(r["physical"]["forward"][k]*r["repeat_count"] for r in cases)
                         for k in ("requests","decisions","free")}}
    scores=dict(scored_candidates=sum(r["score"]["scored_candidates"]*r["repeat_count"] for r in cases))
    return dict(repeated_costs=metrics(sums,counts,scores),wall_ns=sums,systems=len(cases),
                distinct_requests=sum(r["physical"]["forward"]["requests"] for r in cases),
                severe_systems={k:sum(r["physical"][k]["backlog"]>10000 for r in cases) for k in MODES},
                max_gap=max(r["score"]["max_gap"] for r in cases),
                outside_noise_span=sum(r["score"]["outside_noise_span"] for r in cases),
                max_probability_error=max(r["score"]["max_probability_error"] for r in cases))


def main(argv=None):
    parser=argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--run",required=True)
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args(argv)
    require(args.run.isidentifier() and args.run.startswith("s_smoke_" if args.smoke else "s_cost_"),
            "use a new s_smoke_* or s_cost_* output")
    ref,_=original()
    folder=start(args)
    tick=time.perf_counter()
    other=independent()
    binary=Path(other.load()._name)
    meta=dict(standard=ref.name,standard_sha256=sha(ref),probe=str(binary.relative_to(OUT)),
              probe_manifest=read(binary.parent/"manifest.json"),code_sha256=sha(Path(__file__)),
              args=vars(args),modes=MODES)
    write(folder/"build.json",meta)
    diagnostic=micro(other,folder)
    write(folder/"micro.json",diagnostic)
    cases=[]
    # Normal traffic first. Pressure is separately labelled, limited to two
    # hours, never used for training, policy selection, or throughput pooling.
    schedule=([(SMOKE,1,False,1),(SMOKE,1,True,1)] if args.smoke else
              [(j,12,False,3) for j in PANEL]+[(j,1,True,3) for j in PANEL[:2]])
    with (folder/"timings.jsonl").open("x",encoding="utf8") as log:
        for offset,job in enumerate(schedule):
            case=compare(other,folder,*job,log,offset)
            cases.append(case)
            write(folder/(case["name"]+".json"),case)
    for case in cases:
        if case["stress_only"]:
            base=next(r for r in cases if r["index"]==case["index"] and not r["stress_only"])
            require(all(base["inputs"][k]==case["inputs"][k] for k in ("matrix","weights")),
                    "different pressure fixture")
    require(sha(ref)==meta["standard_sha256"] and sha(binary)==meta["probe_manifest"]["sha"] and
            physical()==meta["probe_manifest"]["inputs"]["source"] and
            sha(HEADER)==meta["probe_manifest"]["inputs"]["header"] and
            sha(Path(__file__))==meta["code_sha256"],"modified inputs")
    notes=[
        "Measurement only, no learning. Independent audit domain. One random legal matrix held per system.",
        "Normal arrivals and a separate 1.5x short numerical load stress. Stress is not the training distribution.",
        "All trials start cold with management enabled at 100 Mbit/s and end with the complete natural drain.",
        "Ordering of metric arrays: uniform, random neural forward, same neural forward with streaming score.",
        "Wall and process clocks cover only World.advance, including Python validation. No inference-only timer.",
        "Forward and score have identical physical output. Uniform can change path, queues, contention and timing.",
        "Score delta includes probe counters and score integration. No optimizer, baseline fit or event replay cost.",
        "Candidate counts exclude deterministic singleton decisions. Drain events count dispatches at or after cutoff.",
        "Cold timing is first step. A one-step short test includes its drain there. One-day last step includes drain.",
        "Summed per-mode work includes all repeats. Repeats are not independent random draws.",
        "RSS peak is process-lifetime, not an incremental allocator measurement. Per-world probe bytes exclude the micro trace.",
        "Only the micro fixture stores all event inputs. Full trials integrate every event online with bounded score memory.",
        "Raw positive area gradient for ideal categorical likelihood, no scaling by action count. Finite Gumbel caveat below.",
        "No causal claims about routing improvement, credit quality, final deployability or training duration."
    ]
    report=dict(normal=summarize([r for r in cases if not r["stress_only"]]),
                stress=summarize([r for r in cases if r["stress_only"]]),modes=MODES,
                smoke=args.smoke, cases=[r["name"] for r in cases], noise=noise_check(),
                micro=diagnostic["checks"], notes=notes,elapsed_s=time.perf_counter()-tick,
                evidence={p.name:sha(p) for p in sorted(folder.iterdir()) if p.is_file()})
    write(folder/"summary.json",report)
    print("s audit complete",sha(folder/"summary.json"),flush=True)


if __name__=="__main__":
    main()
