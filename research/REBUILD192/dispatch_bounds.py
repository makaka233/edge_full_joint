"""Any-S vs fixed-S necessary backlog at the first over-10k step of a 28-day system.

Uses the actual immutable matrix only over the interval in question. No
assumption about which executor an unfinished stage will use *after* it.
HOLD additionally reports a conservative last-day area floor. Indices zero based.
"""
import argparse
import io
import json
import time
from pathlib import Path
import numpy as np
from simulation.catalog192 import BUS, draw, key, provision
from .assignment_floor import require, BASE, ROOT, R, STEP, read, bounds, recover


def area_floor(births, supply, minimum):
    """Independent of event ordering. Charge only obligatory CPU to one birth cohort.
    Use the entire frame capacity to reduce old debt before counting any new
    arrivals. For drain, integrate the remaining linear lower envelope exactly.
    """
    y, c = np.asarray(births), np.asarray(supply)
    require(y.shape==c.shape and len(y)>0 and y.ndim==1 and (y>=0).all()
            and (c>0).all() and minimum>0, "physical units")
    debt=area=0.
    for arrived, cpu in zip(y, c):
        rate=cpu/minimum
        area+=900*max(0.,debt-900*rate)
        debt=max(0.,debt+arrived-900*rate)
    return float(area),float(.5*debt**2/rate)


def retained(sources):
    root=BASE/"hold_a"
    source=json.loads(read(root/"summary.json",sources))
    index=19299018
    physical=np.load(io.BytesIO(read(root/f"{index}_inputs.npz",sources)),allow_pickle=False)
    totals={}
    for name in ("h24","h48"):
        records=[np.load(io.BytesIO(read(root/f"{i}_{name}.npz",sources)),allow_pickle=False)
                 for i in source["systems"]]
        count=sum(int(a["history"].sum()) for a in records)
        require(count==24868371 and source, "different HOLD run")
        data=records[source["systems"].index(index)]
        frame=np.arange(192,288)
        mask=data["x"][frame//STEP,18]
        hosts=np.flatnonzero(mask[0])
        require(len(hosts)==1 and np.all(mask==mask[0]),"needs a fixed singleton")
        j=int(hosts[0])
        birth=data["history"][frame,:,BUS[18]].sum(1)
        cpu=physical["caps"][frame,j]
        minimum=.5*physical["work"][18,j]
        area,tail=area_floor(birth,cpu,minimum)
        require(area+tail<=data["frames"][-1,20],"lower bound violated")
        totals[name]=dict(host=j,minimum=float(minimum),requests=int(data["history"].sum()),
                          pooled_requests=count,area=area,drain=tail,pooled_floor_s=(area+tail)/count,
                          system_floor_s=(area+tail)/data["history"].sum())
        if name=="h48":
            part=slice(234-192,266-192)
            n=int(birth[part].sum())
            maxjobs=int(cpu[part].sum()*900/minimum)
            totals[name]["frames234to265"]=dict(arrivals=n,maximum_completed=maxjobs,unavoidable=n-maxjobs,
                                                   at_end=int(data["frames"][265,23]))
    return totals


def first_departure(folder, i, sources):
    ledger=json.loads(read(folder/f"{i}.json",sources))
    require(len(ledger)==1,"multiple arms")
    name=next(iter(ledger))
    row,=ledger[name]
    require(row["index"]==i and row["split"]=="dev" and row["steps"]==336 and row["arm"]==0,
            "different grid")
    raw=read(folder/f"{i}_{name}_0.npz",sources)
    with np.load(io.BytesIO(raw),allow_pickle=False) as data:
        history,frames=data["history"],data["frames"]
        np.testing.assert_array_equal(history.sum((1,2)),frames[:,0])
        np.testing.assert_array_equal(np.cumsum(frames[:,0]-frames[:,1]),frames[:,23])
        require(len(frames)==336*8 and frames[-1,23]==0 and frames[:,4].max()==row["backlog"]
                and int(history.sum())==row["requests"]==data["hist"].sum(),"physical ledger")
        np.testing.assert_allclose(frames[-1,20],row["total"],rtol=2.e-8)
        record=dict(system=i,requests=row["requests"],total=row["total"],peak=row["backlog"])
        if row["backlog"]<=10000:
            return record
        step,first=divmod(int(np.where(frames[:,4]>10000)[0][0]),STEP)
        x=data["x"][step]
        offered=data["offered"][step,2]
    s=provision(draw("dev",i))
    cdf,caps=s.exogenous(len(frames))
    begin=step*STEP
    supply=caps[begin:begin+STEP]*900.
    np.testing.assert_allclose(offered,supply.sum(0))
    arrivals=recover("dev",i,history,cdf,step)
    f=bounds(x,s.work,supply[:,:s.n],key("dev",i,("S",0)),arrivals)
    q=frames[begin:begin+STEP,4].astype(int)
    require(np.all(f["fixed_s"]<=q[R]) and np.all(f["any_s"]<=f["fixed_s"]),"impossible bound")
    byframe={k:[int(f[k][R==t].max()) for t in range(STEP)]
             for k in ("any_s","fixed_s")}
    record.update(step=step,first_frame_in_step=first,actual=q.tolist(),**byframe)
    return record


def main():
    cli=argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument("--panels",nargs="+",required=True)
    cli.add_argument("--out",required=True)
    args=cli.parse_args()
    require(all(Path(s).name==s and s not in (".","..") for s in [args.out]+args.panels),"name")
    require(len(set(args.panels))==len(args.panels),"duplicate panel")
    dest=BASE/args.out
    require(not dest.exists(),"new result folder")
    sources={}
    tm=time.perf_counter()
    for p in (Path(__file__),Path(__file__).with_name("assignment_floor.py"),
              Path(__file__).with_name("cap_bound.py"),ROOT/"simulation/edge192/engine.cpp",
              ROOT/"simulation/catalog192.py"):
        read(p,sources)
    d=retained(sources)
    panels={}
    for panel in args.panels:
        src=BASE/panel
        read(src/"summary.json",sources)
        rows=[first_departure(src,i,sources) for i in range(36,44)]
        severe=[r for r in rows if r["peak"]>10000]
        counts={k:sum(max(r[k])>10000 for r in severe) for k in ("any_s","fixed_s")}
        print(panel,len(severe),counts,flush=True)
        panels[panel]=dict(severe=len(severe),certified=counts,rows=rows)
    dest.mkdir()
    with (dest/"summary.json").open("x",encoding="utf8") as file:
        json.dump(dict(inputs=sources,hold=d,panels=panels,seconds=time.perf_counter()-tm,
                       scope="First step with backlog above 10k in each system, intervals lie entirely in that step. "
                             "Lower bounds cannot certify absence of a shortage or feasibility elsewhere."),
                  file,indent=2,allow_nan=False)


if __name__=="__main__":
    main()
