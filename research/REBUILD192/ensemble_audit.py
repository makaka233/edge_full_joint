"""H6 timing on the H3 grid and H6 vs H5 on paired completed development panels.

python -B -m research.REBUILD192.ensemble_audit --through 48 --out ensemble_review_01
Optionally pass --dev h6_dev_0_48 h5_dev_0_48 ... with both sides. By default
discover only the registered directory names through the common prefix. An
unfinished panel is not scored. Missing panels cannot pass the timing gate.
No environment, physical events, optimization, or training are run.
"""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
import time

for var in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

from . import compatibility as compat, duration, field_audit as field, h6_audit as history
from . import paired_runs as paired, shared_audit as shared
from .paired_runs import digest, folder, read, require
import numpy as np
import torch


H6, H5 = history.H6, field.H5
METHODS = (H6,H5)
SEED, BUDGET = 192941,1536
ENTRY = {H6:"41c2ecde139de802b0971df8d2ebe274a0f680e85978e9399a95685f9ba23ea6",
         H5:duration.FIELD_ENTRY}


def training_sources():
    meta = {m:read(folder(m)/"run.json") for m in METHODS}
    provenance = {}
    for m in METHODS:
        command = ["ensemble","learn"] if m==H6 else ["field"]
        flags = [] if m==H6 else ["--context","--extend","--metered","--work"]
        require(meta[m]["argv"][1:] == ["study192",*command,"--run",m,"--seed",str(SEED),
                "--steps","12","--pairs","2","--updates",str(BUDGET),"--workers","4",*flags],
                f"wrong training command {m}")
        provenance[m] = history.source(meta[m],h5=m==H5)
        entry, original = duration.field_blobs(meta[m]["revision"],tuple(sorted(meta[m]["hashes"])))
        require(original == meta[m]["hashes"] and digest(entry)==ENTRY[m], f"bad training blobs {m}")
        provenance[m]["deployment_git_sha256"] = digest(entry)
    require(all(meta[H6]["hashes"].get(k)==v for k,v in meta[H5]["hashes"].items()),
            "shared source drift in training")
    return meta,provenance


def isolated_additions(original, current, source):
    """Only extra, disjoint, lazy subcommands before the original command.

    Compare all other dispatcher bytes including CRLF. No revision is imported.
    """
    marker = "ensemble" if source==H6 else "field"
    anchor = f'        if entry[1:2] == ["{marker}"]:\r\n'.encode()
    before,sep,after = original.partition(anchor)
    require(sep and current.startswith(before) and current.endswith(sep+after),
            "dispatcher changed outside independent subcommands")
    new = current[len(before):-len(sep+after)]
    commands = []
    while new:
        match = re.match(rb'        if entry\[1:2\] == \["([a-z][a-z0-9_]*)"\]:\r\n',new)
        require(match,"unrecognized dispatcher edit")
        cmd = match[1].decode("ascii")
        branch = (f'        if entry[1:2] == ["{cmd}"]:\r\n'
                  f'            from training.{cmd}192 import main as {cmd}192\r\n'
                  f'            return {cmd}192(entry[2:])\r\n').encode()
        require(cmd not in ("field","controls","validate","learn") and cmd not in commands
                and branch not in original and new.startswith(branch),"not an independent eager-return branch")
        commands.append(cmd)
        new = new[len(branch):]
    return commands


def verify_version(meta, source, info):
    """Preserve *every* training fingerprint. Bind every new entry to a Git blob."""
    train = meta[source]
    require(info["dll"]==train["dll"] and not info.get("world_dll")
            and all(info["hashes"].get(k)==v for k,v in train["hashes"].items()),
            f"changed {source} implementation or native binary")
    old,baseline = duration.field_blobs(train["revision"],tuple(sorted(train["hashes"])))
    entry,files = duration.field_blobs(info["revision"],tuple(sorted(info["hashes"])))
    require(digest(old)==ENTRY[source] and baseline==train["hashes"] and files==info["hashes"],
            "training or evaluator Git bytes differ from run manifest")
    commands = isolated_additions(old,entry,source)
    extras = {c+"192.py" for c in commands}
    # H5 predates bracket. Its numerical helper has no separate CLI. The one
    # permitted H5 helper and all H6-era files must match sealed H6 hashes.
    if source==H5 and "bracket" in commands:
        extras.add("mixture192.py")
    # The stand-alone score arithmetic has no CLI, engine or policy effects.
    # Lock its exact Git payload (dce21179) independently of dispatch names.
    if "clockscore192.py" in files and "clockscore192.py" not in baseline:
        require(files["clockscore192.py"]=="cba466ffc76a5ec7da266557cdc36f28a00285b07b1b7980bdf0b8ca1b53aeef",
                "unexpected three-clock helper")
        extras.add("clockscore192.py")
    require(extras==set(files)-set(baseline)
            and all(k not in meta[H6]["hashes"] or files[k]==meta[H6]["hashes"][k] for k in extras),
            "unexpected helper, missing command or modified H6 dependency")
    return dict(training_revision=train["revision"],evaluation_revision=info["revision"],
                training_entry_sha256=digest(old),evaluation_entry_sha256=digest(entry),
                original_files=len(baseline),manifest_sha256=digest(compat.canonical(files)),
                added_commands=commands,added_files={k:files[k] for k in sorted(extras)})


def validation_directory(path,meta,n):
    """Read a complete directory only. Accept no extra arm, mode or partial grid point."""
    name = path.name
    info,hashes,summary = [read(path/f"{k}.json") for k in ("run","sources","summary")]
    argv = info["argv"][1:]
    source = H6 if argv[:3]==["study192","ensemble","validate"] else H5
    launch = ["study192","ensemble","validate"] if source==H6 else ["study192","validate"]
    require(argv[:len(launch)]==launch,"unknown validation command")
    proof = verify_version(meta,source,info)
    parser = argparse.ArgumentParser(add_help=False,allow_abbrev=False)
    parser.add_argument("--run",required=True)
    for k in ("first","steps","systems"):
        parser.add_argument("--"+k,type=int,required=True)
    parser.add_argument("--workers",type=int,default=4,required=source==H6)
    if source==H6:
        parser.add_argument("--source",required=True,choices=(H6,))
        parser.add_argument("--at",nargs="+",type=int,required=True)
    else:
        parser.add_argument("--snapshot",action="store_true")
        parser.add_argument("--groups",nargs="+",required=True)
        parser.add_argument("--rolls",type=int,default=1,choices=(1,))
    flags = [a for a in argv if a.startswith("--")]
    require(len(flags)==len(set(flags)) and all("=" not in a for a in flags),"duplicate/ambiguous flags")
    args = parser.parse_args(argv[len(launch):])
    require(args.run==name and args.first in duration.PANELS and args.workers>0, f"wrong panel command {name}")
    size,steps,grid = duration.PANELS[args.first]
    require((args.systems,args.steps)==(size,steps),f"unregistered system count or horizon {name}")
    if source==H6:
        at = args.at
    else:
        require(args.snapshot or (folder(H5)/"summary.json").is_file(),"unchecked active H5 snapshot")
        at = [int(g.split(":")[1]) for g in args.groups]
        require(args.groups==[f"{H5}:{u}:base" for u in at],f"wrong H5 source or mode {name}")
    labels = {f"{source}-{u}-base" for u in at}
    indices = range(args.first,args.first+size)
    require(len(labels)==len(at) and set(at)<=set(grid)
            and labels==hashes.keys()==summary["results"].keys(), f"incomplete or unsupported groups {name}")
    require({p.name for p in path.glob("*.json") if p.stem.isdecimal()}=={f"{i}.json" for i in indices}
            and {p.name for p in path.glob("*.npz")}=={f"{i}_{g}_0.npz" for i in indices for g in labels},
            f"missing or extra system, arm or archive {name}")
    docs = {i:read(path/f"{i}.json") for i in indices}
    require(all(set(doc)==labels and all(isinstance(v,list) and len(v)==1 for v in doc.values())
                for doc in docs.values()), f"wrong system or arm inventory {name}")
    # Early files bundle 0, 8, 24, 48. Preserve their full inventory while
    # excluding checkpoints beyond the requested common prefix.
    for u in at:
        if u>n:
            require(digest((folder(source)/f"w{u:05d}.pt").read_bytes())==hashes[f"{source}-{u}-base"],
                    "mismatched out-of-prefix checkpoint")
    return dict(source=source,path=path,first=args.first,at=[u for u in at if u<=n],docs=docs,
                summary=summary["results"],hashes=hashes,provenance=dict(
                    command=argv,checkpoints=hashes,version=proof,wall_s=summary["wall"],
                    excluded_beyond_prefix=[u for u in at if u>n],
                    manifest_sha256=digest((path/"run.json").read_bytes()),
                    summary_sha256=digest((path/"summary.json").read_bytes())))


def inventory(meta,n,names):
    if not names:
        names = []
        for first,(_,_,grid) in duration.PANELS.items():
            for u in sorted({max(48,k) for k in grid if k<=n}):
                for prefix in ("h6","h5"):
                    # H6 records 992 and 1000 together, while H5 saves them separately.
                    key=1000 if prefix=="h6" and u==992 else u
                    name=f"{prefix}_dev_{first}_{key}"
                    if name not in names:
                        names.append(name)
    require(len(names)==len(set(names)),"repeated directories")
    groups,origins,pending = {},{},[]
    for name in names:
        path = folder(name)
        if not (path/"summary.json").is_file():
            pending.append(name)
            continue
        doc = validation_directory(path,meta,n)
        origins[name] = doc["provenance"]
        for u in doc["at"]:
            slot = groups.setdefault((doc["first"],u),{})
            require(doc["source"] not in slot,f"duplicate panel {name} {u}")
            slot[doc["source"]] = doc
    complete = {k:v for k,v in groups.items() if set(v)==set(METHODS)}
    incomplete = [dict(first=k[0],checkpoint=k[1],missing=sorted(set(METHODS)-set(v)))
                  for k,v in groups.items() if k not in complete]
    return complete,dict(origins=origins,pending=pending,unpaired=incomplete)


def training(n,requested):
    """Check the entire common prefix and derive actual, not nominal, actor clocks."""
    runs = [field.prefix(folder(m),n) for m in METHODS]
    initial = [{k:v for k,v in r["updates"][0].items() if k not in field.UPDATE_TIMES} for r in runs]
    require(compat.canonical(initial[0])==compat.canonical(initial[1]),"initial update mismatch")
    info = {m:r["info"] for m,r in zip(METHODS,runs)}
    clocks = {m:[0] for m in METHODS}
    for a,b in zip(*[r["updates"] for r in runs],strict=True):
        require(all(a[k]==b[k] for k in ("rates","demand_loss")),"different forecast metrics")
    counts = np.empty((2*n,8),dtype=np.int64)
    net = history.Forecast().eval()
    states,vectors,forecasts,samples = [],{},{},[]
    for u in range(n+1):
        if u:
            start = 2*(u-1)
            for pair in range(2):
                new,sample = history.inspect_pair(runs,u,pair,counts[:start],net)
                counts[start+pair] = new
                samples.append(sample)
        row = dict(update=u,counts_sha256=digest(counts[:2*u].tobytes()))
        for m,run in zip(METHODS,runs):
            record,actor,forecast = history.state(run,u,SEED,counts[:2*u],vectors.get(m))
            row[m] = record
            vectors[m] = actor
            if u:
                clocks[m].append(clocks[m][-1]+int(record["actor_delta"]>0))
            if m==H6:
                net.load_state_dict(forecast)
                if u in requested:
                    forecasts[u] = forecast
        a,b = row[H6]["fields"],row[H5]["fields"]
        diff = sorted(k for k in a if a[k]!=b[k])
        require(not set(diff).intersection(("forecast","optimizer","torch_rng","seed","update"))
                and (u>1 or not diff),f"unexpected checkpoint differences {u}")
        row.update(different_fields=diff,actor_distance=float((vectors[H6]-vectors[H5]).norm()))
        states.append(row)
    return info,states,clocks,counts,forecasts,samples


def check_initial(row,tape):
    """H6's empty integral is the original H5 point. Compare all common bytes."""
    require(compat.TIMING <= row.keys(),"missing timers")
    values = {k:v for k,v in row.items() if k not in compat.TIMING|history.EXTRA}
    arrays = {k:[tape[k].dtype.str,list(tape[k].shape),digest(tape[k].tobytes())]
              for k in sorted(compat.KEYS)}
    return dict(ledger=digest(compat.canonical(values)),arrays=digest(compat.canonical(arrays)))


def episode(doc,u,index,states,counts,net):
    m,root,first = doc["source"],doc["path"],doc["first"]
    steps = duration.PANELS[first][1]
    label = f"{m}-{u}-base"
    require(doc["hashes"][label]==states[u][m]["sha256"],f"checkpoint SHA mismatch {root.name} {u}")
    row, = doc["docs"][index][label]
    require((row["split"],row["index"],row["seed"],row["arm"],row["steps"],row["update"])==
            ("dev",index,history.address("dev",index,"eval"),0,steps,None)
            and (set(row)&history.EXTRA)==(history.EXTRA if m==H6 else set()),"wrong dev key or mode")
    compat.canonical(row)
    path = root/f"{index}_{label}_0.npz"
    a = history.tape(path,row,counts[:2*u] if m==H6 else None)
    for k,v in a.items():
        require(v.dtype.kind in "iuf" and np.isfinite(v).all(),f"nonfinite array {path} {k}")
    f = a["frames"]
    np.testing.assert_array_equal(f[:-1,4],f[:-1,23])
    np.testing.assert_array_equal(f[:,18],900*np.arange(1,len(f)+1))
    require(a["x"].dtype==np.uint8 and a["x"].sum()/steps==row["copies"]
            and a["offered"].shape==(steps,3,len(a["resources"]))
            and np.isclose(a["exposure"][:,-1].sum(),row["startup"]*row["requests"],rtol=1e-8,atol=1e-8),
            "bad deployment or activation ledger")
    stats = history.identity(row,a)
    stats.update(nodes=row["nodes"],seed=row["seed"],steps=steps)
    fingerprint = digest(a["rates"].tobytes())
    evidence = dict(tape_sha256=digest(path.read_bytes()),row_sha256=digest(compat.row_bytes(row)),
                    arrays={k:digest(a[k].tobytes()) for k in ("paths","x","logp","load","frames")})
    if u==0:
        evidence["initial"] = check_initial(row,a)
    if m==H6:
        evidence["integration"] = history.market_check(a,row,counts[:2*u])
        history.replay_rates(net,a)
    identity,values,hist = paired.system([row],[path])
    entry = dict(index=index,requests=row["requests"],copies=row["copies"],
                 cold_peak=int(f[:8,4].max()),cold_severe=int(f[:8,4].max()>10000),
                 cold_requests=int(f[:8,0].sum()),cold_area=float(f[:8,3].sum()),**values)
    return dict(entry=entry,external=stats,forecast_sha256=fingerprint,
                evidence=evidence,hist=hist,signature=identity)


def panel_point(doc,u,rows,hist):
    point = duration.point(rows)
    check = doc["summary"][f"{doc['source']}-{u}-base"]
    require(check["cases"]==len(rows) and check["requests"]==point["requests"]==hist.sum()
            and check["peak"]==point["backlog"] and check["severe"]==point["severe"]
            and math.isclose(check["median"],point["median_s"],rel_tol=1e-12)
            and math.isclose(check["delay"],point["weighted_s"],rel_tol=1e-12)
            and math.isclose(check["copies"],np.mean([r["copies"] for r in rows]),rel_tol=1e-12),
            f"wrong stored summary {doc['path'].name} {u}")
    point.update({k+"_s":paired.percentile(hist,p) for k,p in paired.TAIL.items()})
    point.update(cold_severe=sum(x["cold_severe"] for x in rows),
                 cold_peak=max(x["cold_peak"] for x in rows),
                 unstable=sum(not x["stable"] for x in rows),
                 expiring_after_900=sum(x["drain_s"]>900 for x in rows))
    return dict(rows=rows,stats=point,run=doc["path"].name,sha=doc["hashes"][f"{doc['source']}-{u}-base"])


def risks(before,after,draws):
    n = len(before)
    idx = np.random.default_rng(duration.BOOTSTRAP_SEED).integers(n,size=(draws,n))
    result = {}
    for kind,flag in (("cold_severe",lambda r:r["cold_severe"]),("severe",lambda r:r["severe"]),
                      ("long_drain",lambda r:r["drain_s"]>900),("unstable",lambda r:not r["stable"])):
        x,y = (np.array([flag(r) for r in rows],dtype=bool) for rows in (before,after))
        delta = y.astype(int)-x.astype(int)
        result[kind] = dict(h5=int(x.sum()),h6=int(y.sum()),new=int((y&~x).sum()),
                            removed=int((x&~y).sum()),delta=float(delta.mean()),
                            paired_95=np.quantile(delta[idx].mean(1),[.025,.975]).tolist())
    return result


def evaluation(groups,states,counts,forecasts,draws):
    panels = {m:{k:{} for k in duration.PANELS} for m in METHODS}
    identities,comparisons,evidence = {},{},[]
    net = history.Forecast().eval()
    for (first,u),pair in sorted(groups.items()):
        size,steps,_ = duration.PANELS[first]
        rows = {m:[] for m in METHODS}
        identical = {k:0 for k in ("paths","x","logp","load","frames")}
        hists = {m:np.zeros(32768,dtype=np.int64) for m in METHODS}
        net.load_state_dict(forecasts[u])
        for i in range(first,first+size):
            item = dict(first=first,steps=steps,index=i,checkpoint=u)
            for m in METHODS:
                rec = episode(pair[m],u,i,states,counts,net)
                ext = rec["external"]
                require(identities.setdefault(i,ext)==ext, f"different external history, supply or seed {i}")
                require(item.setdefault("rates_sha256",rec["forecast_sha256"])==rec["forecast_sha256"],
                        f"different predictions {first} {u} {i}")
                require(item.setdefault("signature",rec["signature"])==rec["signature"],
                        f"mismatched signature {first} {u} {i}")
                item[m] = dict(**rec["evidence"],metrics=rec["entry"])
                rows[m].append(rec["entry"])
                bins,mass = rec["hist"]
                hists[m][bins] += mass
            if u==0:
                require(item[H6]["initial"]==item[H5]["initial"], f"initial replay mismatch {i}")
            for k in identical:
                identical[k] += int(item[H6]["arrays"][k]==item[H5]["arrays"][k])
            evidence.append(item)
        for m in METHODS:
            panels[m][first][u] = panel_point(pair[m],u,rows[m],hists[m])
        # Duration retains all pairs even when a single failure dominates.
        # Both-stable and both <=20 are post-outcome diagnostics.
        diff = duration.contrast(rows[H5],rows[H6],draws)
        risk = risks(rows[H5],rows[H6],draws)
        comparisons[f"{u}_{first}"] = dict(checkpoint=u,first=first,steps=steps,
            h5=panels[H5][first][u]["stats"],h6=panels[H6][first][u]["stats"],
            identical_systems=identical,risk=risk,**diff)
    return panels,identities,comparisons,evidence


def temporal(panels,clocks,info,draws):
    result = {}
    for m in METHODS:
        panels_m = {k:duration.analyze(k,p,clocks[m],draws) for k,p in panels[m].items()}
        result[m] = dict(status=duration.decision(panels_m,info[m]),panels=panels_m)
    return result


def grid_result(reports,comparisons,inventory):
    """Retain duration's gate. H6/H5 endpoint comparisons are separate evidence."""
    incomplete = (inventory["pending"] or inventory["unpaired"]
                  or any(r["status"]=="incomplete" for r in reports.values()))
    result = dict(status="incomplete" if incomplete else reports[H6]["status"],final={})
    for first in duration.PANELS:
        entry = comparisons.get(f"{BUDGET}_{first}")
        if entry is not None:
            risks_ = entry["risk"]
            result["final"][first] = dict(
                lower_weighted=entry["all"]["weighted"]["change"]<0,
                lower_median=entry["all"]["median"]["change"]<0,
                nonincreasing_counts={k:v["delta"]<=0 for k,v in risks_.items()},
                stable=entry["h6"]["stable"])
    return result


def plot(out,reports):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    fig,axes = plt.subplots(3,3,figsize=(14.8,9.6),sharex="col")
    fig.subplots_adjust(left=.075,right=.975,top=.86,bottom=.12,wspace=.22,hspace=.24)
    fig.text(.075,.955,"REBUILD192    /    H6 and H5 on shared systems",fontsize=18,weight="bold")
    visible = max((p["checkpoint"] for panel in reports[H6]["panels"].values()
                   for p in panel["points"]),default=0)
    labels = ("All requests (s)","Median system (s)","Severe systems")
    for col,(first,(size,steps,grid)) in enumerate(duration.PANELS.items()):
        axes[0,col].set_title(f"dev {first}–{first+size-1}   /   {steps} deployments",loc="left")
        for m,name,color,marker in ((H5,"H5","#ad611e","s"),(H6,"H6","#126575","o")):
            data = {p["checkpoint"]:p for p in reports[m]["panels"][first]["points"]}
            x = [data.get(u,{}).get("actual_updates",np.nan) for u in grid]
            for row,k in enumerate(("weighted_s","median_s","severe")):
                y = [data.get(u,{}).get(k,np.nan) for u in grid]
                ax = axes[row,col]
                ax.plot(x,y,color=color,marker=marker,ms=5,ls="-" if m==H6 else "--",
                        label=name,lw=1.7,markerfacecolor=color if m==H6 else "white")
        for row,ax in enumerate(axes[:,col]):
            ax.grid(axis="y",alpha=.22)
            boundary = max(8,visible)
            ax.set_xlim(-.04*boundary,1.04*boundary)
            if visible>=duration.LIMIT:
                ax.axvline(duration.LIMIT,color="#626d74",lw=.9,ls=":")
            if row==2:
                ax.set_xlabel("Nonzero Actor updates")
                ax.set_ylim(-.45,size+.45)
                ax.set_yticks(np.arange(0,size+1,2))
            elif data:
                ax.set_yscale("log")
            if not col:
                ax.set_ylabel(labels[row])
            if not data:
                ax.text(.5,.5,"No paired checkpoint",horizontalalignment="center",
                        verticalalignment="center",transform=ax.transAxes,color="#516274")
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper left",bbox_to_anchor=(.066,.937),
               ncol=2,frameon=False)
    fig.text(.075,.032,"Delays use a logarithmic scale. Severe means more than 10,000 requests at a frame end. "
             "Missing checkpoints break lines. All requests include natural settlement.",fontsize=10)
    fig.savefig(out/"checkpoints.png",dpi=150)
    plt.close(fig)


def store(out,report,states,samples,evidence):
    serialized = json.dumps(report,allow_nan=False,indent=2)
    out.mkdir()
    for name,rows in (("states",states),("training_pairs",samples),("systems",evidence)):
        with (out/f"{name}.jsonl").open("x",encoding="utf8") as f:
            for r in rows:
                print(json.dumps(r,allow_nan=False),file=f)
    flat = []
    for entry in report["paired"].values():
        row = {k:entry[k] for k in ("first","steps","checkpoint")}
        for name in ("h5","h6"):
            row.update({name+"_"+k:v for k,v in entry[name].items()})
        for group in ("all","both_stable","both_at_most_20"):
            r = entry[group]
            row[group+"_systems"] = r["systems"]
            for target in ("weighted","median"):
                v = r.get(target,{})
                row[group+"_"+target+"_change"] = v.get("change")
                for suffix,num in zip(("low","high"),v.get("paired_95") or (None,None)):
                    row[group+"_"+target+"_"+suffix] = num
        flat.append(row)
    if flat:
        with (out/"paired.csv").open("x",encoding="utf8",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=list(flat[0]))
            writer.writeheader()
            writer.writerows(flat)
    plot(out,report["temporal"])
    (out/"report.json").write_text(serialized,encoding="utf8")


@torch.inference_mode()
def main():
    cli = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    cli.add_argument("--through",type=int,required=True)
    cli.add_argument("--out",required=True)
    cli.add_argument("--dev",action="extend",nargs="+")
    cli.add_argument("--draws",type=int,default=4000)
    args = cli.parse_args()
    out,n = folder(args.out),args.through
    require(not out.exists() and 1<=n<=BUDGET and args.draws>=1000,"new output and valid prefix required")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    started = time.perf_counter()
    meta,provenance = training_sources()
    groups,inventory_info = inventory(meta,n,args.dev)
    info,states,clocks,counts,forecasts,samples = training(n,{u for _,u in groups})
    panels,ext,comparisons,evidence = evaluation(groups,states,counts,forecasts,args.draws)
    reports = temporal(panels,clocks,info,args.draws)
    result = grid_result(reports,comparisons,inventory_info)
    scripts = {q.name:digest(q.read_bytes()) for q in map(Path,
               [__file__,duration.__file__,history.__file__,field.__file__,shared.__file__,paired.__file__,
                compat.__file__,Path(__file__).with_name("learning_curves.py")])}
    report = dict(**result,options=vars(args),through=n,source=provenance,training=info,
                  validation=inventory_info,external=ext,paired=comparisons,temporal=reports,
                  script_sha256=scripts,bootstrap_seed=duration.BOOTSTRAP_SEED,
                  initial_dev_replays=sum(r["checkpoint"]==0 for r in evidence),
                  paired_development_systems=len(evidence),wall_before_export_s=time.perf_counter()-started,
                  notes=[
        "H6 vs H5 change is H6/H5 minus 1. Within-run temporal change is later/earlier minus 1. Lower delay is better.",
        "All requests include settlement. The paired system is resampled with all requests. Pointwise 95% intervals.",
        "Strict subset = both frame-end peaks <=20. Stable subset = both peaks <=10000 and drains <=900 s.",
        "These subsets depend on outcomes. No row is omitted from all-request statistics.",
        "Cold severe uses only the first eight 900 s boundaries. Risk deltas subtract H5 incidence from H6.",
        "Only common complete registered checkpoints are used. Unpaired or pending directories cannot support timing.",
        "H3 timing gates are reused unchanged. Endpoint comparisons do not establish project acceptance.",
        "Initial common arrays and non-timing ledgers are compared by content. Sampling word sequences are not in the archive.",
        "H6 historical draws and causal forecasts are reconstructed offline. No physical simulation or optimization."])
    store(out,report,states,samples,evidence)
    print(out,result["status"],len(groups),"paired panels",len(evidence),"system pairs")


if __name__=="__main__":
    main()
