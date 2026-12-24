"""Offline acceptance. No optimizer, learned checkpoint or training data."""
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from contextlib import redirect_stdout

from training.verify165 import build, Tee
from training.verify166 import compile_engine


def main(argv):
    import torch
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=["live","audit","old","new"])
    p.add_argument("--seed",type=int,default=16701)
    p.add_argument("--snapshot",type=Path)
    a=p.parse_args(argv)
    root=Path(__file__).resolve().parents[1]
    if not __debug__ or root!=Path.cwd():
        p.error("run with assertions from repository root")
    sys.path.insert(0,str(root/"tests"))
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_default_dtype(torch.float64)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(a.seed)
    folder=root/"runs/results/REBUILD167"/f"{a.task}-{a.seed}-{time.time_ns()}"
    folder.mkdir(parents=True)
    commit=os.getenv("GITHUB_SHA") or subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    inputs=[f for path in ("agents/deployment","training","simulation/native","tests")
            for f in Path(path).iterdir() if f.suffix in (".py",".hpp",".cpp")]
    if a.snapshot:
        inputs+=list(a.snapshot.glob("step-*.npz"))
    info=dict(commit=commit,seed=a.seed,task=a.task,torch=torch.__version__,host=platform.platform(),
              sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in inputs})
    (folder/"identity.json").write_text(json.dumps(info,indent=2))
    with (folder/"verification.log").open("w") as log,redirect_stdout(Tee(log)):
        print("BUILD",commit,a.task,a.seed)
        lib=build(root,folder)
        if a.task=="live":
            import live166_check
            f=compile_engine(folder,True)
            v=live166_check.run("early_light",16644,f,None,lib,folder,ordered=True)
            rows=[json.loads(l) for l in (folder/"steps.jsonl").read_text().splitlines()]
            assert [r["valid_bins"] for r in rows if "valid_bins" in r]==[0,8,16,24]
            assert (v>0).all() and rows[-1]["status"]=="settled"
            print("COVERAGE",v.tolist())
        else:
            import relations167
            relations167.run(lib,a,folder)
        print("PASS REBUILD167",a.task,a.seed,"no training")
    return 0
