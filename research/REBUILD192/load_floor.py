"""First two hours only. Physical necessity audit of existing H3/H5 ledgers.

python -B -m research.REBUILD192.load_floor

No World, rollout, actor, solver or fit. Reconstruct exogenous marks and work
for archived arrival counts. Latent demand is used only in offline accounting.
Every interval starts at a 900 s boundary and ends within the first deployment.
To test whether ALL of its new requests could have completed at that boundary,
give them all service capacity in the interval, with no older jobs or delays.
A positive work deficit proves a backlog. Slack does not prove feasibility.

CPU relaxation: one host devotes all its service to one stage. For the
joint bound use nonnegative prices p for the three work families. A host j
with C_j units and efficiencies e_fj serves at most C_j max_f(p_f e_fj)
in priced units. Check axes, two-way ties and intersections of two ties
in the nonnegative price simplex. Any violated inequality is a certificate.

For frozen uniform dispatch, an event's slot depends only on the request id,
stage and number m of replicas. For each m, sorting slot masses against the
m largest capacities relaxes the node ordering; it minimizes the worst
load ratio by the exchange argument. Minimize that ratio over m separately
for every interval and stage. No placement is proposed or executed.

For a recorded first deployment X, charge each birth all its CPU stages
using those actual slot keys. Every request completed before redeployment
must have followed exactly that mapping, even if unfinished jobs may later
change targets. At node j any missing request can remove at most 1.5 units
of one stage's normalized work. Sum stage deficits over disjoint node
assignments, take the strongest stage per business and sum disjoint business
populations. A separate bound pools all stages assigned to an overloaded CPU.
Neither bound may be added to the AP bound on those same requests.
"""
import json
import os
from pathlib import Path
import time

for var in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
from simulation.catalog192 import AP, B, BUS, FIRST, M, TABLE, draw, key, provision
from .cap_bound import WORD, mix, uniform
from .paired_runs import ROOT, digest, folder, read, require


OBS, H5 = folder("observation_h3"), folder("h5_exposure")
OUT = folder("load_floor_a")
MODES = ("original","average","totals","roster","spread","roster_spread")
BEGIN, NOBS, UPDATES, COLD = 19281000, 128, 160, 8
START, END = np.triu_indices(COLD)
FAM = TABLE[:,1].astype(int)
FILES = {}


def record(p):
    FILES[str(p.relative_to(ROOT).as_posix())] = digest(p.read_bytes())


def windows(v):
    p = np.concatenate([np.zeros_like(v[:1]),np.cumsum(v,axis=0)])
    return p[END+1]-p[START]


def worst(r):
    k, j = np.unravel_index(r.argmax(),r.shape)
    return dict(ratio=float(r[k,j]),first_frame=int(START[k]),last_frame=int(END[k]),index=int(j))


def counts(excess, limit):
    # Work is measured in the corresponding limit's units. Numerical guard
    # biases the integer certificate down, never up, at round-off boundaries.
    return np.ceil(np.maximum(0.,excess/np.maximum(limit,1.e-30)-1.e-6)).astype(np.int64)


def ending(v):
    return np.array([v[END == t].max() for t in range(COLD)])


def recover(s, history, cdf):
    """The engine uses every second word for the mark and a global id for size."""
    source = np.uint64(key(s.split,s.index,"arrival"))
    mass = np.zeros_like(history,dtype=float)
    business, scales, frames = [], [], []
    first = 0
    for f, h in enumerate(history):
        n = int(h.sum())
        ix = np.arange(n,dtype=np.uint64)
        z = source ^ mix(np.array([f+31],dtype=np.uint64))[0]
        marks = np.searchsorted(cdf[f],uniform(z+(2*ix+2)*WORD)*cdf[f,-1],side="right")
        np.testing.assert_array_equal(np.bincount(marks,minlength=AP*B),h.ravel())
        values = .5 + uniform(source ^ mix(ix+np.uint64(first+877)))
        mass[f] = np.bincount(marks,weights=values,minlength=AP*B).reshape(AP,B)
        if f < COLD:
            business.append(marks%B)
            scales.append(values)
            frames.append(np.full(n,f,dtype=int))
        first += n
    require(np.all((mass>=.5*history)&(mass<=1.5*history)), "request mass outside support")
    return mass, np.concatenate(business), np.concatenate(scales), np.concatenate(frames)


def prices(eff):
    rays = [np.eye(3)]
    for i in range(3):
        j,k = (i+1)%3,(i+2)%3
        pair = np.zeros((eff.shape[1],3))
        pair[:,i], pair[:,j] = 1., eff[i]/eff[j]
        rays.append(pair)
        x,y = np.meshgrid(eff[i]/eff[j],eff[i]/eff[k])
        both = np.ones((x.size,3))
        both[:,j], both[:,k] = x.ravel(),y.ravel()
        rays.append(both)
    return np.vstack(rays)


def pooled(s, mass, capacity):
    service = windows(mass.sum(axis=1))
    supply = windows(capacity)
    cpu = supply[:,:s.n]
    d = service[:,BUS]
    stage_limit = cpu @ (1./s.work.T)
    stage = d/stage_limit
    demand = (d*TABLE[:,0]) @ np.eye(3)[FAM]
    p = prices(s.family)
    price_capacity = np.max(p[:,:,None]*s.family,axis=1)
    priced = demand @ p.T
    envelope = cpu @ price_capacity.T
    family = priced/envelope
    max_request = 1.5*np.add.reduceat(p[:,FAM]*TABLE[:,0],FIRST[:-1],axis=1).max(1)
    family_floor = ending(counts(priced-envelope,max_request).max(1))
    peak = worst(family)
    peak["price"] = p[peak.pop("index")].tolist()
    bits = s.mb[FIRST[:-1]]+s.mb[M:]
    access = windows(mass @ bits)
    traffic = access/supply[:,-AP:]
    # Disjoint AP populations. One missing request removes at most 1.5 times
    # the combined work of its input and response. Ignore all release delays.
    floor = ending(counts(access-supply[:,-AP:],1.5*bits.max()).sum(1))
    individual = counts(d-stage_limit,1.5)
    cpu_floor = ending(np.maximum.reduceat(individual,FIRST[:-1],axis=1).sum(1))
    day = (START==0)&(END==COLD-1)
    return dict(stage=worst(stage), family=peak, ap=worst(traffic),
                stage_2h=float(stage[day].max()), family_2h=float(family[day].max()),
                ap_2h=float(traffic[day].max()), stage_backlog_floor=cpu_floor.tolist(),
                family_backlog_floor=family_floor.tolist(),
                ap_backlog_floor=floor.tolist(), stage_max=stage.max(0).tolist(),
                intervals=len(START))


def dispatch(s, business, scale, frames, cpu, arms):
    """Relax all replica counts and separately audit the actual node selections."""
    policy = np.uint64(key(s.split,s.index,("S",0)))
    need = {name:np.zeros((len(START),M,s.n)) for name in arms}
    best = np.full((len(START),M),np.inf)
    fixed_count = np.full(M,np.inf)
    ratio = {}
    for i in range(M):
        ix = np.flatnonzero(business==BUS[i])
        u = uniform(policy ^ mix(ix.astype(np.uint64)*np.uint64(M)+np.uint64(i)))
        weight, frame = scale[ix], frames[ix]
        selected = {name:np.flatnonzero(a["x"][i]) for name,a in arms.items()}
        available = cpu/s.work[i]
        order = np.sort(available,axis=1)[:,::-1]
        for m in range(1,s.n+1):
            slot = (u*m).astype(int)
            mass = np.bincount(frame*m+slot,weights=weight,minlength=COLD*m).reshape(COLD,m)
            required = windows(mass)
            r = (np.sort(required,axis=1)[:,::-1]/order[:,:m]).max(1)
            best[:,i] = np.minimum(best[:,i],r)
            fixed_count[i] = min(fixed_count[i],r.max())
            for name, ids in selected.items():
                if m == len(ids):
                    need[name][:,i,:][:,ids] = required
                    if s.split == "audit":
                        actual = np.zeros(s.n)
                        actual[ids] = np.bincount(slot,minlength=m)
                        np.testing.assert_array_equal(arms[name]["visits"][i],actual)
    for name, normalized in need.items():
        a = arms[name]
        if s.split == "audit":
            a_cpu = (normalized[COLD-1]*s.work).sum(0)
            np.testing.assert_allclose(a_cpu,a["cpu"],rtol=1.e-10,atol=1.e-7)
        work = normalized*s.work
        stage_ratio = work/cpu[:,None,:]
        k,i,j = np.unravel_index(stage_ratio.argmax(),stage_ratio.shape)
        stage = counts(normalized-cpu[:,None,:]/s.work,1.5).sum(2)
        independent = ending(np.maximum.reduceat(stage,FIRST[:-1],axis=1).sum(1))
        # At each node, a single job can remove at most the work of every
        # one of its eligible stages there. Different nodes may see the same
        # unfinished job, so use max across nodes, not a sum.
        limit = 1.5*np.add.reduceat(a["x"]*s.work,FIRST[:-1],axis=0).max(0)
        combined = work.sum(1)
        shared = ending(counts(combined-cpu,limit).max(1))
        bound = np.maximum(independent,shared)
        require(np.all(bound<=a["queue"]), f"deployment floor exceeds ledger {s.index} {name}")
        ratio[name] = dict(stage=float(stage_ratio[k,i,j]),stage_id=int(i),node=int(j),
                           start=int(START[k]),end=int(END[k]),replicas=int(a["x"][i].sum()),
                           pooled_node=worst(combined/cpu),
                           stage_floor=int(independent.max()), shared_floor=int(shared.max()),
                           cpu_floor=int(bound.max()), cpu_floor_by_frame=bound.tolist(),
                           stage_2h=float(stage_ratio[COLD-1].max()))
    return dict(uniform=worst(best),uniform_2h=float(best[COLD-1].max()),
                uniform_single_count_relax=float(fixed_count.max()),
                uniform_max=best.max(0).tolist()),ratio


def ledger(s, row, path, capacity):
    record(path)
    with np.load(path,allow_pickle=False) as z:
        h,f = z["history"],z["frames"]
        x,r,o = z["x"][0],z["resources"],z["offered"]
        area,pairs,hist = z["exposure"],z["pairs"],z["hist"]
    n = row["requests"]
    require((row["split"],row["index"],row["nodes"],row["steps"]) ==
            (s.split,s.index,s.n,len(capacity)//COLD) and n==h.sum()==hist.sum()==f[:,1].sum()
            and f[-1,23]==0 and f[-1,4]==row["drain"] and f[-1,19]>=len(f)*900
            and f[:,4].max()==row["backlog"] and not o[0,0].any(), f"unsettled ledger {path}")
    require(x.shape==(M,s.n) and np.all((x==0)|(x==1)) and x.any(1).all(), "invalid matrix")
    np.testing.assert_array_equal(h.sum((1,2)),f[:,0])
    np.testing.assert_array_equal(np.cumsum(f[:,0]-f[:,1]),f[:,23])
    np.testing.assert_array_equal(f[:-1,4],f[:-1,23])
    np.testing.assert_array_equal(o[:,2],capacity.reshape(-1,COLD,len(r)).sum(1)*900.)
    np.testing.assert_array_equal(r[:,0],r[:,5])
    np.testing.assert_array_equal(r[-AP:,0],2*h.sum((0,2)))
    np.testing.assert_array_equal(pairs[:,:,0].sum(1),h.sum((0,1))[BUS])
    np.testing.assert_allclose(o[:,1].sum(0),r[:,1],rtol=1.e-10,atol=1.e-8)
    np.testing.assert_allclose(area.sum(1),f[:,3].reshape(-1,COLD).sum(1),rtol=2.e-8,atol=1.e-7)
    np.testing.assert_allclose([*f[-1,20:23],f[:,2].sum(),area.sum(),r[:,2].sum()+area[:,-1].sum()],
                               row["total"],rtol=2.e-8)
    np.testing.assert_allclose(r[-AP:,2:5].sum(0),f[:,[10,13,16]].sum(0),rtol=2.e-8,atol=1.e-7)
    np.testing.assert_allclose(area[:,-AP-1:-1].sum(0),r[-AP:,2],rtol=2.e-8,atol=1.e-7)
    cold = int(h[:COLD].sum())
    # H3 settlement belongs to its single episode step. For H5 the first
    # exposure interval ends at 7200 s. Start/completion ledgers for the
    # complete H5 day include natural drainage. These horizons stay separate.
    observed = dict(peak=int(f[:COLD,4].max()),at_2h=int(f[COLD-1,4]),
                    queue=f[:COLD,4].astype(int).tolist(),deployment_sha=digest(x.tobytes()),
                    cold_area_per_birth=float(area[0].sum()/cold),
                    cold_ap_area_per_birth=float(area[0,-AP-1:-1].sum()/cold),
                    cold_ap_contested_completed_s=float(f[:COLD,13].sum()/cold),
                    complete_delay=row["delay"],ap_s=float(r[-AP:,2].sum()/n),
                    ap_contested_s=float(r[-AP:,3].sum()/n),ap_cross_s=float(r[-AP:,4].sum()/n),
                    ap_contested_visits=int(r[-AP:,6].sum()),ap_cross_visits=int(r[-AP:,7].sum()))
    return dict(x=x,history=h,visits=pairs[:,:,0],queue=f[:COLD,4],cpu=r[:s.n,1],
                ap=r[-AP:,1],observed=observed)


def study(split, i, files, update=None):
    s = provision(draw(split,i))
    t = COLD if split=="audit" else 12*COLD
    cdf,cap = s.exogenous(t)
    require(len({(r["hash"],r["requests"],r["seed"]) for r,p in files.values()})==1,
            f"unpaired external data {i}")
    arms = {name:ledger(s,row,path,cap) for name,(row,path) in files.items()}
    history = next(iter(arms.values()))["history"]
    mass,business,scale,frames = recover(s,history,cdf)
    required = mass.sum(0)@(s.mb[FIRST[:-1]]+s.mb[M:])
    worst_error = 0.
    for a in arms.values():
        np.testing.assert_array_equal(a["history"],history)
        np.testing.assert_allclose(a["ap"],required,rtol=1.e-10,atol=1.e-8)
        worst_error = max(worst_error,float(np.max(abs(required-a["ap"])/np.maximum(1.,required))))
    capacity = 900.*cap[:COLD]
    q = pooled(s,mass[:COLD],capacity)
    u,actual = dispatch(s,business,scale,frames,windows(capacity[:,:s.n]),arms)
    for name,a in arms.items():
        require(all(np.all(a["queue"]>=q[k+"_backlog_floor"]) for k in ("stage","family","ap")),
                "global certificate exceeds actual queue")
        actual[name].update(a["observed"])
    return dict(split=split,index=i,update=update,nodes=s.n,requests=int(history.sum()),
                cold_requests=int(history[:COLD].sum()),hash=next(iter(files.values()))[0]["hash"],
                history_sha=digest(history.tobytes()),capacity_sha=digest(cap.tobytes()),
                max_ap_relative_error=worst_error,arms=actual,**q,**u)


def observation(i):
    path = OBS/f"{i}.json"
    record(path)
    rows = read(path)
    require(set(rows)==set(MODES) and all(row["seed"]==key("audit",i,"eval")
            and row["arm"]==0 and row["update"] is None for row in rows.values()), "wrong H3 arms")
    return study("audit",i,{name:(rows[name],OBS/f"{i}_{name}.npz") for name in MODES})


def training_pair(u,j,episodes):
    i = key("fit",192941,("estate",u,j))
    arms = {}
    for arm in (0,1):
        row = episodes[4*(u-1)+2*j+arm]
        require((row["index"],row["arm"],row["seed"],row["update"])==(i,arm,192941,u),
                f"wrong H5 training order {u} {i}")
        arms[str(arm)] = row,H5/f"e{u:05d}_{i}_{arm}.npz"
    return study("fit",i,arms,u)


def sources():
    for folder_,expected in [(OBS,"aafb8a7728692bb3f67a0006e0bebb8fe2e3008a8f3131208cae4020eee2037f"),
                             (H5,"05539e461b38fa91042119a2b5a045fb87699831ea5ef0b168dec783d0635247")]:
        run = folder_/"run.json"
        record(run)
        require(digest(run.read_bytes())==expected, f"wrong experiment {folder_}")
        meta = read(run)
        for name in ("simulation/catalog192.py","simulation/edge192/engine.cpp",
                     "simulation/world192.py","training/learn192.py"):
            source = Path(__file__).resolve().parents[2]/name
            require(digest(source.read_bytes())==meta["hashes"][source.name], f"changed source {name}")
    record(OBS/"inputs.json")
    record(OBS/"summary.json")
    inputs = read(OBS/"inputs.json")
    require(inputs["step"]==1000 and inputs["first"]==BEGIN and
            inputs["model"]==digest((folder("h3_duration")/"w01000.pt").read_bytes()), "wrong H3 weights")
    logs = {}
    for name,n in [("updates",UPDATES),("episodes",4*UPDATES)]:
        with (H5/(name+".jsonl")).open("rb") as f:
            lines = [f.readline() for _ in range(n)]
        require(all(r.endswith(b"\n") for r in lines), "uncommitted H5 prefix")
        FILES[f"{H5.name}/{name}.jsonl:first_{n}"] = digest(b"".join(lines))
        logs[name] = [json.loads(r) for r in lines]
    require([x["update"] for x in logs["updates"]]==list(range(1,UPDATES+1)), "H5 prefix")
    return logs["episodes"]


def summary(rows):
    out = dict(systems=len(rows),unique_requests=sum(r["requests"] for r in rows),
               cold_requests=sum(r["cold_requests"] for r in rows),
               max_ap_relative_work_error=max(r["max_ap_relative_error"] for r in rows))
    for k in ("stage","family","ap","uniform"):
        peak = max(rows,key=lambda r:r[k]["ratio"])
        out[k] = dict(worst_system=peak["index"],**peak[k],
                      systems_above_1=sum(r[k]["ratio"]>1.+1.e-9 for r in rows),
                      max_2h=max(r[k+"_2h"] for r in rows))
    out["max_uniform_single_count_relax"] = max(r["uniform_single_count_relax"] for r in rows)
    out["stage_max"] = np.max([r["stage_max"] for r in rows],axis=0).tolist()
    out["uniform_max"] = np.max([r["uniform_max"] for r in rows],axis=0).tolist()
    cases = [a for r in rows for a in r["arms"].values()]
    severe = [a for a in cases if a["peak"]>10000]
    def vary(r,k):
        return float(np.ptp([a[k] for a in r["arms"].values()]))
    out.update(executions=len(cases), cold_severe=len(severe),
               severe_by_arm={name:sum(r["arms"][name]["peak"]>10000 for r in rows)
                              for name in rows[0]["arms"]},
               severe_some_arms=sum(any(a["peak"]>10000 for a in r["arms"].values()) for r in rows),
               severe_all_arms=sum(all(a["peak"]>10000 for a in r["arms"].values()) for r in rows),
               any_severe_vs_nonsevere=sum(min(a["peak"] for a in r["arms"].values())<=10000<
                    max(a["peak"] for a in r["arms"].values()) for r in rows),
               severe_with_stage_deficit=sum(a["stage_floor"]>0 for a in severe),
               severe_proven_stage=sum(a["stage_floor"]>10000 for a in severe),
               severe_proven_cpu=sum(a["cpu_floor"]>10000 for a in severe),
               severe_with_any_cpu_deficit=sum(a["cpu_floor"]>0 for a in severe),
               severe_by_stage={str(i):sum(a["stage_id"]==i for a in severe) for i in range(M)},
               max_assigned_stage_ratio=max(a["stage"] for a in cases))
    for k in ("ap_s","ap_contested_s","ap_cross_s","cold_ap_area_per_birth","cold_ap_contested_completed_s"):
        r = max(rows,key=lambda r:vary(r,k))
        out[k] = dict(systems_with_range_above_1us=sum(vary(row,k)>1.e-6 for row in rows),
                      max_range=vary(r,k),index=r["index"],by_arm={n:a[k] for n,a in r["arms"].items()})
    return out


def main():
    begin = time.perf_counter()
    require(not OUT.exists(), "new output required")
    episodes = sources()
    OUT.mkdir()
    audit,fit = [],[]
    with (OUT/"systems.jsonl").open("x",encoding="utf8") as stream:
        for group,n in ((audit,NOBS),(fit,2*UPDATES)):
            for k in range(n):
                r = observation(BEGIN+k) if group is audit else training_pair(1+k//2,k%2,episodes)
                group.append(r)
                print(json.dumps(r,allow_nan=False),file=stream)
                if (k+1)%32==0:
                    stream.flush()
                    print(r["split"],k+1,round(time.perf_counter()-begin,2),flush=True)
    obs = read(OBS/"summary.json")
    for j,panel in enumerate(obs["panels"]):
        block = audit[64*j:64*(j+1)]
        for name,values in panel["groups"].items():
            require(sum(r["requests"] for r in block)==values["requests"] and
                    sum(r["arms"][name]["peak"]>10000 for r in block)==values["severe"], "H3 summary mismatch")
    report = dict(observation_h3=summary(audit),h5_exposure=summary(fit),
                  observation_panels=[summary(audit[:64]),summary(audit[64:])],
                  h5_blocks40=[summary(fit[i:i+80]) for i in range(0,len(fit),80)],
                  script_sha256=digest(Path(__file__).read_bytes()),
                  replay_helpers_sha256=digest(Path(__file__).with_name("cap_bound.py").read_bytes()),
                  systems_sha256=digest((OUT/"systems.jsonl").read_bytes()),
                  wall_s=time.perf_counter()-begin,notes=[
        "0-based stages, nodes, APs and frames. 36 contiguous intervals of the first 8 frames. Each frame is 900 s.",
        "H3 audit has 6 policies per system. H5 fit uses the first 160 updates, 2 systems and 2 arms each.",
        "Stage and family prices relax routing, RAM, co-tenancy restrictions, and service release times.",
        "Uniform relaxes node order and lets each stage choose its own count, separately per interval. Single-count keeps the count across intervals.",
        "Only recorded deployments use the actual random slot and ordered host mapping. Lower bounds on their backlog are conditional on that deployment.",
        "No relaxed ratio below one proves serviceability, and a ratio above one need not imply severe overload.",
        "AP total work uses settled 2 h H3 or 24 h H5 records. AP contention and release timing can change with placement.",
        "H3 cold area includes drain. H5 cold area stops at 7200 s. Completed contention sums need not equal within-frame residence.",
        "Arrival marks and sizes reconstructed from archived counts, checked against all cells and AP work. Stored time hashes checked across arms, not regenerated.",
        "Cold severe means any of the eight pre-drain frame ends above 10000. Each system's arms share requests. No blind test, inference, training or simulator."])
    for name,obj in (("sources",FILES),("report",report)):
        with (OUT/(name+".json")).open("x",encoding="utf8") as f:
            json.dump(obj,f,allow_nan=False,indent=2)
    print("wrote",OUT,flush=True)


if __name__=="__main__":
    main()
