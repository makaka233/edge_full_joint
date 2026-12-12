"""Checked specialization of the private observation build; production sources stay sealed."""
import ctypes as ct
from pathlib import Path

import numpy as np

from ..configuration import digest
from ..paths import NATIVE
from .environment_b import dump
from .environment_b_pair import require


def matrices(hw):
    c=np.array(hw["cpu_CU_s"],float)
    w=np.array(hw["work_CU"],float)
    a=np.array(hw["work_by_host_CU"],float)
    require(a.shape==(28,32) and w.shape==(28,) and c.shape==(32,)
            and all(np.isfinite(x).all() and (x>0).all() for x in (a,w,c)), "Invalid task table")
    # Rates carry nominal CU/s (lambda * reference_work). Convert effective
    # host throughput to the same unit before summing eligible hosts.
    return a,c*(w[:,None]/a)


def _edit(src,changes):
    for old,new,n in changes:
        if src.count(old)!=n:
            raise ValueError("Unexpected reference code at "+old)
        src=src.replace(old,new)
    return src


def specialize(out, values, hw):
    """All edits apply only to freshly copied, hash-checked sources inside the build."""
    work,eff=matrices(hw)
    values.update(PD_WORK=work.tolist(),PD_CAP=eff.tolist())
    expected={"native_exact.cpp":"fa61dd04fb21deddd28fd23003f6c73b255102b681a28e9628f0379239588631",
              "native_api.cpp":"4c362f8ab040f936cc0192b4d13ddd778b5fdced3059ce36d8c5633b0c31a037"}
    require(all(digest(NATIVE/f)==sha for f,sha in expected.items()),"Changed native base")
    kernel=out/"native_exact.cpp"
    original=kernel.read_text(encoding="utf8")
    # Replace every use, including the observation hook inserted by compile_probe.
    updated=_edit(original,[
        ("work!=WORK[k]","work!=PD_WORK[k][dst]",1),
        ("total+=CPU[n]","total+=PD_CAP[k][n]",1),
        ("WORK[stage]/CPU[node]","PD_WORK[stage][node]/CPU[node]",2),
        ("float(WORK[stage]/2.)","float(PD_WORK[stage][node]/2.)",2),
        ("queued+WORK[following]","queued+PD_WORK[following][m]",1),
        ("inflight_cpu_work[r.dest]+=WORK[stage]","inflight_cpu_work[r.dest]+=PD_WORK[stage][r.dest]",1),
        ("inflight_cpu_work[dst]-=WORK[stage]","inflight_cpu_work[dst]-=PD_WORK[stage][dst]",1),
        ("add(dst,WORK[stage],rid,hop)","add(dst,PD_WORK[stage][dst],rid,hop)",1),
        ("inflight_cpu_work[r.dest]-=WORK[stage]","inflight_cpu_work[r.dest]-=PD_WORK[stage][r.dest]",1),
        ("r.dest=pick(rid,stage);",
         """if(pd_pin && r.stage>0){
       if(!eligible[stage][r.src]) throw runtime_error("Pinned chain infeasible");
       r.dest=r.src;
       stats.decisions++;
    }else r.dest=pick(rid,stage);""",1)])
    require("WORK[" not in updated.replace("PD_WORK[",""),"Unhandled CPU work")
    kernel.write_text("static thread_local bool pd_pin=false;\n"+updated,encoding="utf8")
    api=out/"native_api.cpp"
    api.write_text(_edit(api.read_text(encoding="utf8"),[
        ("inflight_stage[k*32+req.dest]+=WORK[k]","inflight_stage[k*32+req.dest]+=PD_WORK[k][req.dest]",1)
    ]),encoding="utf8")
    probe=out/"environment_b_probe.cpp"
    with probe.open("ab") as f:
        f.write(b"\n"+Path(__file__).with_name("prototype_probe.hpp").read_bytes())


def bind(lib):
    lib.eb_run.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_int]+[ct.c_void_p]*7
    lib.eb_bind.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_int]
    lib.eb_split.argtypes=[ct.c_int,ct.c_int,ct.c_char_p]
    lib.eb_bind.restype=lib.eb_split.restype=None


def certify(lib,delay,hw,out):
    bind(lib)
    lib.pd_pin_chain.argtypes=[ct.c_int]
    lib.pd_pin_chain.restype=None
    lib.pd_inspect.argtypes=[ct.c_void_p]*2
    lib.pd_one.argtypes=[ct.c_int]*3
    lib.pd_one.restype=ct.c_double
    lib.pd_expiry.argtypes=[ct.c_void_p]
    work,eff=matrices(hw)
    actual,rate=np.empty_like(work),np.empty_like(eff)
    require(lib.pd_inspect(actual.ctypes.data,rate.ctypes.data)==896,"Task table ABI")
    np.testing.assert_array_equal(actual,work)
    np.testing.assert_array_equal(rate,eff)
    errors=[]
    for s,chain in enumerate(hw["services"]):
        for n,c in enumerate(hw["cpu_CU_s"]):
            ap=(n+13)%32
            observed=lib.pd_one(s,n,ap)
            expect=hw["input_Mbit"][chain[0]]*(1/hw["ap_Mbps"]+delay[ap,n])+work[chain,n].sum()/c
            errors.append(abs(observed-expect))
    require(max(errors)<1e-9,"Closed-form CPU + network mismatch")
    raw=np.zeros(7)
    require(lib.pd_expiry(raw.ctypes.data)==0 and raw[0]==raw[1]+raw[2]==1200
            and raw[2]>0 and raw[3]==0 and max(abs(raw[4:]))<1e-7, "Expiration probe failed")
    dump(out/"checks.json",dict(work_and_rate_entries=work.size, isolated=len(errors),
        max_abs_seconds=max(errors),stress=dict(arrived=int(raw[0]),done=int(raw[1]),
        timed_out=int(raw[2]),active=int(raw[3]),max_inflight=raw[4],
        work_error=raw[5],capacity_error=raw[6])))
