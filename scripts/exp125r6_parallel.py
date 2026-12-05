"""Parent CLI for the five-seed study. Preparation and full run are separate."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT=Path("runs/results/EXP125R6")
DOC=Path("research/EXP125R6")
BASE="707f9b8517fabc6d24f260a60e9c2fa5577c4f2a"
SEEDS=tuple(range(20350111,20350116))
CHECKPOINTS=(0,168,336,504,840,1176,1680,2520,3360,4200,5040)
HARD_CAP=26950


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False),encoding="utf8")
    os.replace(tmp,path)


def case(seed, label, segment=0):
    from edge_d.world import stable_seed
    def key(field):
        return stable_seed("EXP125R6-sealed",seed,label,segment,field)
    return dict(id=f"EXP125R6.{seed}.{label}.{segment}",seed=seed,part=label,index=0,slots=168,
        training_start=segment*168 if label=="train" else 0,
        split="train" if label=="train" else "holdout",
        population=key("population"),scene=key("scene"),decoder=key("decoder"),traffic=key("traffic"),
        lifecycle=dict(plan_seed=key("plan"),mode="stable",offset=0))


def protocol_for(seed,candidate):
    jobs={"train":dict(train=True,steps=5040)}
    jobs.update({f"eval.{i}":dict(train=False,steps=25,case=case(seed,"fixed")) for i in CHECKPOINTS})
    jobs["test"]=dict(train=False,steps=75,case=case(seed,"test"))
    return dict(experiment="EXP125R6",stage="long_joint",seed=seed,hard_cap_gs=5390,
        jobs=jobs,job_caps={j:c["steps"] for j,c in jobs.items()},candidate=candidate,
        worlds=[case(seed,"train",i) for i in range(30)],checkpoints=list(CHECKPOINTS))


def seal():
    if ROOT.exists():
        raise FileExistsError("Preserve existing experiment registration")
    tracked=subprocess.check_output(["git","ls-tree","-r","--name-only",BASE],text=True).splitlines()
    changed=set(subprocess.check_output(["git","diff",BASE,"--name-only"],text=True).splitlines())
    if changed.intersection(tracked)!={"scripts/exp125_train.py"}:
        raise RuntimeError("Unexpected changes to the frozen baseline")
    source=Path("runs/results/EXP115/protocol.json")
    candidate=read(source)["candidate"]
    files=[Path("scripts/exp125r6_worker.py"),Path(__file__),DOC/"PROTOCOL.md",source]
    files.extend(Path(p) for p in tracked if p.startswith(("scripts/","edge_d/","edge_joint/","configs/")) and
        Path(p).suffix in {".py",".json",".csv",".yaml",".yml"})
    hashes={p.as_posix():sha(p) for p in files}
    seals={}
    cases=[]
    for seed in SEEDS:
        root=ROOT/f"seed{seed}"
        p=protocol_for(seed,candidate)
        assert sum(p["job_caps"].values())==p["hard_cap_gs"]
        cases.extend(p["worlds"]+[p["jobs"]["eval.0"]["case"],p["jobs"]["test"]["case"]])
        write(root/"protocol.json",p)
        write(root/"execution_seal.json",dict(protocol_sha256=sha(root/"protocol.json"),files=hashes))
        seals[str(seed)]=sha(root/"execution_seal.json")
    for field in ("population","scene","traffic","decoder"):
        assert len({c[field] for c in cases})==len(cases),field
    manifest=ROOT/"manifest.json"
    write(manifest,dict(base=BASE,code=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        training_GS=25200,fixed_evaluation_GS=1375,test_GS=375,hard_cap_GS=HARD_CAP,
        seeds=SEEDS,execution_seal_sha256_by_seed=seals))
    write(ROOT/"authorization.json",dict(physical_GS_authorized=HARD_CAP,manifest_sha256=sha(manifest),
        execution_seal_sha256_by_seed=seals,source="User's five-seed 5040-GS registration; formal work requires explicit run invocation"))


def available_memory():
    class Status(ctypes.Structure):
        _fields_=[("length",ctypes.c_uint32),("load",ctypes.c_uint32)]+[(k,ctypes.c_uint64) for k in
            ("total","free","total_page","free_page","total_virtual","free_virtual","extended")]
    status=Status()
    status.length=ctypes.sizeof(status)
    if os.name=="nt" and ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return status.free
    return None


def launch(seed,label):
    root=ROOT/f"seed{seed}"
    started=time.perf_counter()
    logs=root/"launcher"
    logs.mkdir(exist_ok=True)
    # Separate launch records make resume attempts auditable.
    stamp=str(time.time_ns())
    with (logs/f"{label}.{stamp}.out.log").open("xb") as out,(logs/f"{label}.{stamp}.err.log").open("xb") as err:
        code=subprocess.run([sys.executable,"-m",__spec__.name,"child",str(seed),label],stdout=out,stderr=err).returncode
    return dict(seed=seed,label=label,code=code,wall_seconds=time.perf_counter()-started,
        error_log=str(logs/f"{label}.{stamp}.err.log"))


def panel(seeds,label,workers):
    started=time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as group:
        records=list(group.map(lambda seed:launch(seed,label),seeds))
    if any(r["code"] for r in records):
        write(ROOT/f"{label}_failures.json",records)
        raise RuntimeError(f"Failed {label}. See {ROOT} and recorded worker logs.")
    return dict(wall_seconds=time.perf_counter()-started,workers=workers,records=records)


def smoke():
    if (ROOT/"smoke_report.json").exists():
        raise FileExistsError("The smoke study is already complete")
    if not (ROOT/"isolation_probe.json").exists():
        panel(SEEDS,"probe_serial",1)
        probe=panel(SEEDS,"probe_parallel",4)
        for seed in SEEDS:
            r=ROOT/f"seed{seed}"
            assert read(r/"probe_serial.json")==read(r/"probe_parallel.json"),seed
        write(ROOT/"isolation_probe.json",dict(exact_match=True,physical_GS=0,parallel=probe))
    one=panel(SEEDS[:1],"smoke",1)
    revision=ROOT/"instrumentation_revision.json"
    if revision.exists():
        previous=read(revision)["serial_wall_seconds"]
        one.update(wall_seconds=previous,timing_source="Original eight-GS run, before resource telemetry failure")
    memory=available_memory()
    measured=read(ROOT/f"seed{SEEDS[0]}/smoke.json")
    peak=measured.get("rss_peak")
    cap=min(4,len(SEEDS)-1,os.cpu_count() or 1)
    workers=min(cap,max(1,int(memory/(3*peak)))) if memory and peak else 1
    many=panel(SEEDS[1:],"smoke",workers)
    runs=[read(ROOT/f"seed{s}/smoke.json") for s in SEEDS]
    single_rate=8/one["wall_seconds"]
    parallel_rate=32/many["wall_seconds"]
    peaks=[r["rss_peak"] for r in runs if r["rss_peak"]]
    # CPU and memory evidence applies to the measured width only. Reserve
    # three times observed working set per lane for larger late-segment queues.
    recommended=workers if workers>1 and parallel_rate>single_rate else 1
    if peaks and memory:
        recommended=max(1,min(recommended,int(memory/(3*max(peaks)))))
    available=shutil.disk_usage(ROOT).free
    files=sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file())
    t=sum(r["cpu_seconds"] for r in runs[1:])
    report=dict(physical_GS=40,serial=one,parallel=many,serial_GS_per_second=single_rate,
        parallel_GS_per_second=parallel_rate,aggregate_speedup=parallel_rate/single_rate,
        caveat="Different registered demand seeds and an eight-GS startup sample; wall rates include startup, not a paired speedup estimate.",
        recommended_workers=recommended,logical_cpu=os.cpu_count(),parallel_cpu_seconds=t,
        memory_available_before_parallel=memory,max_peak_working_set=max(peaks,default=None),
        disk_free=available,smoke_disk_bytes=files,runs=runs,
        remaining_hours_at_observed_aggregate_rate=(HARD_CAP-40)/(parallel_rate if recommended==workers else single_rate)/3600)
    write(ROOT/"smoke_report.json",report)
    print(json.dumps(report))


def formal(workers):
    proof=read(ROOT/"smoke_report.json")
    admitted=proof.get("explicit_parallel_workers",proof.get("recommended_workers",1))
    if not 1<=workers<=admitted:
        raise ValueError("Concurrency exceeds this run's registered worker count")
    result=panel(SEEDS,"formal",workers)
    done=[ROOT/f"seed{s}/done.json" for s in SEEDS]
    if not all(p.exists() for p in done):
        write(ROOT/"formal_status.json",dict(state="paused",**result))
        return
    from scripts.exp125r6_report import finish
    finish()
    write(ROOT/"formal_status.json",dict(state="finished",**result))


def fresh_five():
    """Run all five fresh prefixes together, then continue all five together."""
    if any((ROOT/f"seed{s}/physical_budget.json").exists() for s in SEEDS):
        raise FileExistsError("Fresh launch requires five uncharged seed directories")
    write(ROOT/"five_start.json",dict(state="starting_five_smokes",workers=5,
        started_unix=time.time(),memory_available=available_memory()))
    batch=panel(SEEDS,"smoke",5)
    receipts={}
    for seed in SEEDS:
        path=ROOT/f"seed{seed}"
        b=read(path/"physical_budget.json")
        receipt=read(path/"smoke.json")
        assert b["attempted"]==b["completed"]==b["jobs"]["train"]==8
        assert receipt["resumable"] and receipt["next_period"]==9
        receipts[str(seed)]=receipt
    peak=max((r["rss_peak"] for r in receipts.values() if r["rss_peak"]),default=None)
    write(ROOT/"smoke_report.json",dict(explicit_parallel_workers=5,physical_GS=40,
        total_GS_per_second=40/batch["wall_seconds"],max_peak_working_set=peak,
        seconds=batch["wall_seconds"],batch=batch,runs=receipts))
    write(ROOT/"five_start.json",dict(state="continuing_five_formal_workers",workers=5,smoke_GS=40,
        started_unix=time.time()))
    formal(5)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=("seal","smoke","run","child","report","fresh-five"))
    parser.add_argument("seed",nargs="?",type=int)
    parser.add_argument("label",nargs="?")
    parser.add_argument("--workers",type=int)
    args=parser.parse_args()
    if args.phase=="child":
        from scripts.exp125r6_worker import worker
        assert args.seed in SEEDS
        worker(ROOT/f"seed{args.seed}",args.seed,args.label)
        return
    if args.phase=="seal":
        seal()
        return
    # Parent lock prevents two batches racing to spawn workers for the same study.
    from scripts import exp124_train as engine
    engine.ROOT=ROOT
    with engine.worker_lock():
        if args.phase=="smoke":
            smoke()
        elif args.phase=="fresh-five":
            fresh_five()
        elif args.phase=="run":
            proof=read(ROOT/"smoke_report.json")
            formal(args.workers or proof.get("explicit_parallel_workers",proof.get("recommended_workers",1)))
        else:
            from scripts.exp125r6_report import finish
            finish()


if __name__=="__main__":
    main()
