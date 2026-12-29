"""REBUILD192. Archived H6 checkpoints only, no model/state restoration.

python -B -m research.REBUILD192.frontier_next --run frontier_0896 --at 896 --short-only
python -B -m research.REBUILD192.frontier_next --run frontier_1000 --at 1000 --wait-seconds 1800

A complete long panel is required unless --short-only is explicit. Never
take a partial subset. The unchanged frontier.py contains the proofs and
the independent arrival/route kernel. No comparison is an attainable gain.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import time

from research.REBUILD192 import frontier as f

REFERENCE = f.BASE/"frontier_a/evidence_jfpi7lol"
SCRIPTS = (*f.SOURCES, "research/REBUILD192/frontier_next.py","tests/test_frontier192.py")


def panels(short_only):
    return f.PANELS[:2] if short_only else f.PANELS


def label(at):
    if not isinstance(at,int) or at <= 0:
        raise ValueError("positive checkpoint required")
    return f"h6_joint-{at}-base"


def snapshot(at):
    # Module-local label for indexing the archived rows. No mutation of
    # the original module, its archived run, or the legacy 512 CLI.
    spec = importlib.util.spec_from_file_location("_h6_frontier_archive", f.__file__)
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    ref.LABEL = label(at)
    return ref


def plan(base, at, short_only, wait_seconds=0):
    group = label(at)
    limit = time.monotonic()+wait_seconds
    while True:
        result = []
        missing = []
        for first,n,steps in panels(short_only):
            path = base/f"h6_dev_{first}_{at}"
            names = ["run.json","summary.json","sources.json"]
            for i in range(first,first+n):
                names.extend((f"{i}.json",f"{i}_{group}_0.npz"))
            missing.extend(path/name for name in names if not (path/name).is_file())
            if (path/"summary.json").is_file():
                try:
                    json.loads((path/"summary.json").read_bytes())
                except json.JSONDecodeError:
                    missing.append(path/"summary.json")
            result.append((path,first,n,steps))
        if not missing:
            return result
        if time.monotonic() >= limit:
            raise FileNotFoundError(f"Incomplete H6 panel, first missing {missing[0]} ({len(missing)} files)")
        time.sleep(min(15.,max(0.,limit-time.monotonic())))


def preflight(at, spec):
    path, first, n, steps = spec
    names = ("run.json","sources.json","summary.json")
    run, targets, summary = [json.loads((path/t).read_bytes()) for t in names]
    group = label(at)
    args = run["argv"]
    for flag, value in (("--source","h6_joint"),("--at",at),("--steps",steps),
                        ("--first",first),("--systems",n),("--run",path.name)):
        f.check(args[args.index(flag)+1] == str(value), path.name, flag)
    f.check(set(targets) == set(summary["results"]) == {group} and
            summary["results"][group]["cases"] == n, "checkpoint coverage", path)
    f.check({p.name for p in path.glob("*.npz")} ==
            {f"{i}_{group}_0.npz" for i in range(first,first+n)}, "archived tapes", path)
    for source in f.PHYSICS:
        f.check(run["hashes"][Path(source).name] == f.sha(f.ROOT/source), source, "source mismatch")
    info = dict(run=path.name,revision=run["revision"],checkpoint_sha=targets[group],dll=run["dll"],
                first=first, steps=steps, model=group, sha={name:f.sha(path/name) for name in names})
    return info,summary["results"][group]


def reference512():
    if not (REFERENCE/"summary.json").is_file():
        return None
    prior = json.loads((REFERENCE/"summary.json").read_bytes())
    for name,digest in prior["evidence"].items():
        f.check(f.sha(REFERENCE/name) == digest, "reference evidence", name)
    return prior


def kernel_for(ref, out, prior):
    # Reuse only the existing identical offline lower-bound binary. The
    # fallback builds in the new output tree, never into a prior archive.
    if prior is not None:
        run = json.loads((REFERENCE/"run.json").read_bytes())
        source = f.sha(Path(ref.__file__))
        if source == run["source_sha"]["research/REBUILD192/frontier.py"]:
            folder = REFERENCE.parent/run["compiler"]
            if (folder/"build.json").is_file():
                manifest = json.loads((folder/"build.json").read_bytes())
                binary = folder/manifest["binary"]
                f.check(f.sha(binary) == manifest["sha"] == run["kernel_sha"]
                        and f.sha(folder/"bound.cpp") == hashlib.sha256(ref.CPP.encode()).hexdigest(),
                        "archived numerical kernel")
                ref.compile_bound = lambda _: binary
    return ref.Kernel(out)


def compare512(record):
    i = record["index"]
    old = json.loads((REFERENCE/f"{i}.json").read_bytes())
    for field in ("requests","steps","nodes","arrival_digest","generated_sha"):
        f.check(old[field] == record[field], "paired input", i, field)
    for k in f.COLUMNS[:3]:
        f.np.testing.assert_allclose(old["lower_s"][k],record["lower_s"][k],rtol=1e-12)
    return dict(observed_difference_s=record["actual_s"]-old["actual_s"],
                prior_cost=old["cost"], prior_backlog=old["backlog"],
                prior_ledger_sha=old["file_sha"])


def main(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--run",required=True)
    parser.add_argument("--at",required=True,type=int)
    parser.add_argument("--short-only",action="store_true")
    parser.add_argument("--wait-seconds",type=int,default=0)
    a = parser.parse_args(argv)
    f.check(a.run.startswith("frontier_") and a.run.isidentifier() and a.run!="frontier_a"
            and a.wait_seconds>=0, "new output and nonnegative wait required")
    specs = plan(f.BASE, a.at, a.short_only, a.wait_seconds)
    with f.single_core() as cpu:
        start = time.perf_counter()
        ref = snapshot(a.at)
        verified = [preflight(a.at,p) for p in specs]
        f.check(len({meta["checkpoint_sha"] for meta,_ in verified}) == 1, "mixed model")
        prior = reference512()
        out = f.BASE/a.run
        scripts = {name:f.sha(f.ROOT/name) for name in SCRIPTS}
        out.mkdir(exist_ok=True,parents=True)
        kernel = kernel_for(ref,out,prior)
        folder = Path(tempfile.mkdtemp(dir=out,prefix="evidence_"))
        f.save(folder/"run.json",dict(options=vars(a), affinity=cpu, source_sha=scripts,
                    revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                    columns=f.COLUMNS, compiler=str(kernel.path.parent.relative_to(f.BASE)),
                    kernel_sha=f.sha(kernel.path),
                    reference_summary_sha=f.sha(REFERENCE/"summary.json") if prior is not None else None))
        print(folder,flush=True)
        cases,groups = [],{}
        for (path,first,n,steps), (_,official) in zip(specs,verified,strict=True):
            g=[]
            for i in range(first,first+n):
                t=time.perf_counter()
                record,per_step = ref.case(kernel,path,i,steps)
                if prior is not None:
                    record["reference512"]=compare512(record)
                with (folder/f"{i}.npy").open("xb") as file:
                    f.np.save(file,per_step,allow_pickle=False)
                record["step_sha"]=f.sha(folder/f"{i}.npy")
                record["seconds"]=time.perf_counter()-t
                f.save(folder/f"{i}.json", record)
                g.append(record)
                print(i,record["requests"],round(record["seconds"],2),flush=True)
            result=f.stats(g)
            f.check(result["requests"]==official["requests"] and result["top_backlog"]==official["peak"],
                    "aggregate",first)
            f.np.testing.assert_allclose(result["actual_s"],official["delay"],rtol=1e-12)
            cases.extend(g)
            groups[f"{first}-{first+n-1}"]=g
        groups["combined_day"]=cases[:24]
        output={name:f.stats(g) for name,g in groups.items()}
        if prior is not None:
            for name,g in groups.items():
                r=output[name]
                old=sum(z["reference512"]["prior_cost"] for z in g)/r["requests"]
                r["same_external_as_512"]=True
                r["observed_512_s"]=old
                r["observed_minus_512_s"]=r["actual_s"]-old
                r["observed_system_wins_vs_512"]=sum(z["reference512"]["observed_difference_s"]<0 for z in g)
        f.check(verified == [preflight(a.at,p) for p in specs] and
                scripts=={k:f.sha(f.ROOT/k) for k in SCRIPTS},"source changed")
        summary=dict(at=a.at,short_only=a.short_only,panels=output,archives=[m for m,_ in verified],
                     elapsed_s=time.perf_counter()-start, evidence={p.name:f.sha(p) for p in folder.glob("*.json")},
                     interpretation=[
                         "See unchanged frontier.py for assumptions. All requests and natural drain. Costs in seconds.",
                         "Endpoint clocks cap per-frame lower bounds except the last frame. No contention or management waiting.",
                         "D_uniform_S is conditional on the existing fixed rank schedule and 8-frame deployment blocks.",
                         "S_archived_D fixes the specific H6 matrices, even if changing S would change later D actions.",
                         "Both_fixed is conditional on these matrices and dispatch keys. No differences of lower bounds imply attainable savings.",
                         "Checkpoint differences use full observed costs only. These are developer samples, not blind comparisons."
                     ])
        f.save(folder/"summary.json", summary)
        print(json.dumps(output,default=lambda v:v.tolist()))
        return summary


if __name__=="__main__":
    main()
