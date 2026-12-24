"""Audited native state, one-shot deployment and measured targets for Agent D."""
from dataclasses import asdict, dataclass
import ctypes as ct
import math
import numpy as np

from training.environment import DoublePtr, checked

GS = 7200.
N0 = 147873600
AREA_LIMIT = 4436208000.
CELL = (22,32)
EDGE = (22,104)


def require(cond,msg):
    if not cond:
        raise AssertionError(msg)


def match(a,b,name,rtol=1e-8,atol=1e-6):
    np.testing.assert_allclose(a,b,rtol=rtol,atol=atol,equal_nan=False,err_msg=name)


def same(a,b,name):
    np.testing.assert_array_equal(a,b,err_msg=name)


def attach(env,arm=0):
    d = env.dll
    d.rebuild166_open.argtypes = [ct.c_void_p]
    d.rebuild129_select.argtypes = [ct.c_void_p,ct.c_int]
    for fn in (d.rebuild166_read,d.rebuild30_audit):
        fn.argtypes=[ct.c_void_p,DoublePtr,ct.c_size_t]
    checked(d.rebuild166_open(env.handle))
    checked(d.rebuild129_select(env.handle,arm))


def buffer(env,fn,size):
    raw = np.empty(size)
    checked(fn(env.handle,raw.ctypes.data_as(DoublePtr),size))
    require(np.isfinite(raw).all(),"nonfinite observer")
    return raw


@dataclass
class Boundary:
    report: object
    risk: dict
    frame: np.ndarray
    values: dict
    meta: dict

    @property
    def stop(self):
        return bool(self.report.done or self.risk["reason"])


def snapshot(env):
    raw = buffer(env,env.dll.rebuild166_read,10*704+3*22*104+2*136+6144+20)
    data = {}
    off = 0
    for names,shape in (("live age radio installed flow finish radio_in radio_out wire shared_wire",CELL),
                        ("entered planned suffix",EDGE),("busy shared",(136,)),("bins",(24,32,8))):
        for key in names.split():
            size = math.prod(shape)
            data[key] = raw[off:off+size].reshape(shape)
            off += size
    names = ("t arrived completed pending delay age area high background old old_changed "
             "old_live withdrawn frames dispatch all_done events backlog_error ready tail_checks").split()
    meta = dict(zip(names,raw[off:].tolist(),strict=True))
    r,f = env.report(),env.risk()
    audit = env.audit()
    same([r.time,r.arrived,r.completed,r.pending],[meta[k] for k in names[:4]],"scored census")
    same([f["time"],f["pending"],r.arrived,r.pending],[r.time,r.pending,audit["marks"],r.arrived-r.completed],"risk counts")
    same([r.arrived,sum(audit["counts"])],[meta["arrived"]]*2,"per-service arrivals")
    match([r.delay,r.age,math.fsum(audit["delay"])],[meta["delay"],meta["age"],r.delay],"measured residence")
    match([r.area,meta["area"],meta["high"]],[f["area"],f["area"],f["high"]],"independent integral")
    require(f["reason"] in (0,1,2,3),"unknown reason")
    require((abs(f["high"]-3600)<1e-6)==bool(f["reason"]&2),"rolling protection")
    require((abs(f["area"]-AREA_LIMIT)<1e-4)==bool(f["reason"]&1),"area protection")
    require(meta["backlog_error"]<1e-5,"outstanding work differs from active jobs")
    work = buffer(env,env.dll.rebuild30_audit,5)
    require(work[0]<2e-5 and work[1]<2e-6,"work or rate imbalance")
    same([data["live"].sum(),meta["frames"]],work[[2,4]],"live count and frame index")
    same(data["live"].sum(),r.arrived+meta["background"]-meta["all_done"],"background balance")
    same(data["radio_in"]-data["radio_out"],data["radio"],"radio balance")
    same(data["flow"]-data["finish"],data["live"]-data["radio"],"stage balance")
    same(data["planned"]-data["suffix"],data["entered"],"unentered suffix hops")
    _,flow,edges,shared = env.traffic_totals()
    same(flow,data["flow"],"native dispatch")
    same(flow.sum(),meta["dispatch"],"dispatch total")
    same(edges,data["entered"],"actual hop entry")
    match(env.resource_times(),np.stack((data["busy"],data["shared"])),"queue clocks",1e-10,1e-8)
    residence = buffer(env,env.dll.rebuild95_read,704+272)[840:]
    link = residence[32:].sum()
    match([data["wire"].sum(),data["shared_wire"].sum()],
          [link,link-data["busy"][32:].sum()+shared[32:].sum()],"wired job-seconds")
    radio = buffer(env,env.dll.rebuild138_read,22*104+1)[-1]
    if not meta["background"]:
        match(residence.sum()+radio,f["area"],"CPU+link+radio residence")
    data["residence"] = residence
    data["resource_error"] = work[:2]
    return Boundary(r,f,env.resources(),data,meta)


def feedback(boundaries,periods):
    """Last action absorbs tail and, only on risk, failure correction."""
    if not boundaries:
        raise ValueError("no measured transition")
    increments = []
    prior = 0.
    for i,b in enumerate(boundaries):
        require(i==0 or not boundaries[i-1].stop,"step after terminal")
        require(b.risk["area"]>=prior,"nonmonotonic area")
        value = (b.risk["area"]-prior)/N0
        if i<periods:
            increments.append(value)
        else:
            increments[-1]+=value
        prior = b.risk["area"]
    end = boundaries[-1]
    status = "window"
    cost = failure = None
    if end.risk["reason"]:
        status,failure = "risk",1
        T = GS*periods
        cost = 30*(1+2*T/(T+end.report.time))
        increments[-1] += cost-prior/N0
        require(cost>30,"failure ordering")
    elif end.report.done:
        status,failure = "settled",0
        require(end.report.time>=periods*GS and end.report.pending==0,"early settlement")
        cost = end.report.delay/N0
        require(cost<=30+1e-8,"settlement budget")
    expected = prior/N0 if cost is None else cost
    match(math.fsum(increments),expected,"cost telescoping",1e-10,1e-10)
    if cost is not None:
        # Test the undiscounted return with fixed multipliers, without training.
        for lam in (0.,1.,3.25):
            for j in range(len(increments)):
                start = boundaries[j-1].risk["area"]/N0 if j else 0.
                match(-math.fsum(increments[j:])-lam*failure,start-cost-lam*failure,
                      "suffix return",1e-10,1e-10)
    return dict(status=status,cost=cost,failure=failure,increments=increments,
                E2E_s=end.report.delay/end.report.arrived if status=="settled" and end.report.arrived else None)
