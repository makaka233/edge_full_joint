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
    for fn in (d.rebuild166_read,d.rebuild30_audit,d.rebuild166_work):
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
        require(not (b.report.done and b.risk["reason"]),"ambiguous terminal")
        require(b.report.time>0 and (i==0 or b.report.time>boundaries[i-1].report.time),
                "invalid clock")
        if i>=periods:
            require(b.report.arrived==boundaries[periods-1].report.arrived,"background scored")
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

def check_frame(cat,frame):
    require(frame.shape==(157,) and np.isfinite(frame).all() and (frame>0).all(),"resource dimensions")
    sid = cat.stages[:,0].astype(int)
    a,b = frame[96:104][sid],frame[104:112][sid]
    work,inputs = cat.stages[:,3:5].T
    header = np.where(cat.stages[:,1]+1==cat.stages[:,2],512.e-6,0.)
    dynamic = np.where(cat.stages[:,1]==0,inputs,header+(inputs-header)*a)
    match(frame[112:134],work*a*b,"current work",1e-14,1e-14)
    match(frame[134:156],dynamic,"current input",1e-14,1e-14)
    same(frame[156],frame[112:134].min(),"reference work")


def boundary_observation(env,b,prior):
    """Complete past bins and current queues only. Never invoked after stop."""
    require(not b.stop and b.report.time%GS==0,"observation outside live boundary")
    obs,n = env.observe()
    k = int(b.report.time/GS)
    require(n==min(24,8*k) and obs.shape==(13160,),"history extent")
    rates = obs[:6144].reshape(24,32,8)
    area = obs[7016:].reshape(24,32,8)
    require(np.isnan(rates[n:]).all() and np.isnan(area[n:]).all(),"missing history semantics")
    match(rates[:n]*900,b.values["bins"][:n],"per-access service counts",0,1e-9)
    old = obs[6144:6848].reshape(CELL)
    if k:
        same(old,b.values["installed"],"observed prior deployment")
        same(round(900*rates[:8].sum()),b.report.arrived-prior.report.arrived,"new arrivals")
        match(900*area[:8].sum(),b.risk["area"]-prior.risk["area"],"cohort bin area",1e-7,.001)
    else:
        require(np.isnan(old).all() and not b.meta["ready"],"uninitialized deployment")
    match(obs[6848:7016],buffer(env,env.dll.rebuild166_work,168),"per-resource residual seconds",1e-8,1e-6)
    return obs,n


def state(cat,obs,n,b,prior,periods,dtype):
    """AP demand indexed by service. Pending work is indexed by current stage
    and actual destination, or by access point until wireless completion.
    """
    import torch
    from agents.deployment.network165 import History
    require(not b.stop and b.report.time<periods*GS,"no action during settlement")
    check_frame(cat,b.frame)
    def tensor(v):
        return torch.tensor(v,dtype=dtype)
    sid = cat.stages[:,0].astype(int)
    cells = np.zeros((22,32,7))
    pressure = np.zeros(136)
    if n:
        rates = obs[:6144].reshape(24,32,8)[:n]
        cells[:,:,0] = rates[0].T[sid]
        cells[:,:,1] = rates[1:].mean(0).T[sid]
        cells[:,:,2] = 1
        cells[:,:,5] = obs[6144:6848].reshape(CELL)
        cells[:,:,6] = 1
        pressure = (b.values["shared"]-prior.values["shared"])/(b.report.time-prior.report.time)
    cells[:,:,3] = np.log1p(b.values["live"])
    cells[:,:,4] = np.log1p(b.values["age"])
    cpu = np.column_stack((np.log1p(obs[6848:6880]+obs[6880:6912]),pressure[:32]))
    links = np.column_stack((np.log1p(obs[6912:7016]),pressure[32:]))
    clock = [b.risk["area"]/AREA_LIMIT,b.risk["high"]/3600,1-b.report.time/(periods*GS)]
    output = cat.stages[:,5].copy()
    ongoing = np.where(cat.stages[:,1]+1<cat.stages[:,2])[0]
    output[ongoing] = b.frame[134+ongoing+1]
    demand = np.column_stack((b.frame[112:134],b.frame[134:156],output))
    return History(*(tensor(v) for v in (cells,cpu,links,clock,b.frame[:32],demand)))


def targets(before,after,x,*,interval=None):
    """Event-specific labels. No future information is used to score x."""
    elapsed = after.report.time-before.report.time
    require(elapsed>0 and not before.stop,"invalid exposure")
    same(after.values["installed"],x,"executed matrix differs")
    delta = {k:after.values[k]-before.values[k] for k in
             ("flow","finish","live","radio","entered","planned","suffix","wire","shared_wire","busy","shared")}
    same(delta["flow"],delta["finish"]+delta["live"]-delta["radio"],"interval dispatch")
    same(delta["entered"],delta["planned"]-delta["suffix"],"interval wire")
    require((delta["flow"][x==0]==0).all(),"new dispatch to undeployed destination")
    require((delta["shared"]>=-1e-9).all() and (delta["busy"]<=elapsed+1e-8).all()
            and (delta["shared"]<=delta["busy"]+1e-8).all(),"shared duration bounds")
    if interval is not None:
        for key,part in zip(("wire","shared_wire"),interval,strict=True):
            require(part.shape==CELL and np.isfinite(part).all(),"interval observer")
            match(before.values[key]+part,after.values[key],"cumulative "+key)
            delta[key]=part
    wire = delta["wire"]
    require((wire>=-1e-7).all() and (delta["shared_wire"]<=wire+1e-7).all(),"wire duration bounds")
    # A cell with no wired job exposure has no conditional path-pressure label.
    use = wire>0
    pressure = np.divide(delta["shared_wire"],wire,where=use,out=np.zeros(CELL))
    require((pressure>=-1e-7).all() and (pressure<=1+1e-7).all(),"path pressure bounds")
    y = np.stack((delta["flow"]/elapsed,np.broadcast_to(delta["shared"][:32]/elapsed,CELL),
                  pressure,delta["live"]/elapsed),axis=-1)
    observed = np.ones_like(y,dtype=bool)
    observed[:,:,2] = use
    mask = (x[:,:,None,None]==np.arange(2)[None,None,:,None]) & observed[:,:,None,:]
    require(np.isfinite(y).all() and not mask.all(2).any(),"label alignment")
    return y,mask,delta


def measured_loss(prediction,y,mask):
    """Diagnostic per-channel MSE. Never backfill counterfactuals or missing exposure."""
    import torch
    pred = prediction[...,:8].reshape(22,32,2,4)
    actual = torch.as_tensor(y,dtype=pred.dtype).unsqueeze(2).expand_as(pred)
    valid = torch.as_tensor(mask,dtype=torch.bool)
    out = []
    for k in range(4):
        diff = (pred[...,k]-actual[...,k])[valid[...,k]]
        out.append(diff.square().mean() if diff.numel() else None)
    return out
