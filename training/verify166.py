"""Build the live simulator from the project sources. Run offline acceptance only."""
import argparse
import numpy as np
from contextlib import redirect_stdout
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback

from training.verify165 import build, Tee

FLAGS = ("25_ACCEPTANCE 29_ACCEPTANCE 30_ACCEPTANCE 47_CAPACITY 51_OPEN 58 60 61 110 111 "
         "120_EXCEPTION 121_AUDIT 121_EXACT 129_LOAD 130_TAIL 95_AUDIT 138_AUDIT 160_LATENCY_AUDIT")


def compile_engine(folder, observer):
    suffix = ".dll" if os.name=="nt" else ".so"
    file = folder/(("audited" if observer else "control")+suffix)
    flags = ["-std=c++17","-O2","-shared","-DNDEBUG"]
    flags += ["-static","-static-libgcc","-static-libstdc++"] if os.name=="nt" else ["-fPIC"]
    flags += ["-DREBUILD"+flag for flag in FLAGS.split()]
    src = "simulation/native/"+("interface166.cpp" if observer else "native_api.cpp")
    subprocess.run(["g++",*flags,src,"-o",str(file)],check=True)
    return file


def main(argv):
    p = argparse.ArgumentParser(prog="python -B -m training.deployment live166")
    p.add_argument("--seed",type=int,default=None)
    p.add_argument("--case",choices=["actor","settlement","fulltail","stress","transition"],default="actor")
    args = p.parse_args(argv)
    if args.seed is None:
        args.seed = {"fulltail":16602,"transition":16620}.get(args.case,16601)
    root = Path(__file__).resolve().parents[1]
    if not 0<=args.seed<2**32 or Path.cwd().resolve()!=root or not __debug__:
        p.error("run at repository root, assertions enabled, uint32 seed")
    folder = root/"runs/results/REBUILD166"/f"{args.case}-{args.seed}-{time.time_ns()}"
    folder.mkdir(parents=True)
    files = [Path("training")/x for x in ("environment.py","verify165.py","verify166.py",
             "deployment.py","deployment_feedback.py","live166.py")]
    files += [Path("tests/live166_check.py")]
    for src in ("simulation/native","agents/deployment"):
        files += sorted(x for x in Path(src).iterdir() if x.suffix in (".hpp",".cpp",".py"))
    sha = os.getenv("GITHUB_SHA") or subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    info = dict(commit=sha,case=args.case,seed=args.seed,host=platform.platform(),python=sys.version,
                compiler=subprocess.check_output(["g++","--version"],text=True).splitlines()[0],flags=FLAGS,
                sha256={x.as_posix():hashlib.sha256(x.read_bytes()).hexdigest() for x in files if x.exists()})
    (folder/"identity.json").write_text(json.dumps(info,indent=2),encoding="utf-8")
    with (folder/"verification.log").open("w",encoding="utf-8") as log,redirect_stdout(Tee(log)):
        try:
            print("BUILD",sha,args.case,args.seed,info["compiler"],flush=True)
            sys.path.insert(0,str(root/"tests"))
            import live166_check
            dll = compile_engine(folder,True)
            control = compile_engine(folder,False) if args.case in ("actor","transition") else None
            lib = None
            if args.case!="stress":
                import torch
                torch.set_num_threads(1)
                torch.set_num_interop_threads(1)
                torch.set_default_dtype(torch.float64)
                torch.use_deterministic_algorithms(True)
                torch.manual_seed(args.seed)
                lib = build(root,folder)
                print("TORCH",torch.__version__,flush=True)
            if args.case=="transition":
                # Two prespecified exogenous coverage fixtures. Keep both runs,
                # even when the native risk clock prevents a later boundary.
                totals = np.zeros(4)
                for k,name in enumerate(("early_full","early_light")):
                    rs = (args.seed+24*k)%2**32
                    torch.manual_seed(rs)
                    sub = folder/name
                    sub.mkdir()
                    totals += live166_check.run(name,rs,dll,control if name=="early_full" else None,lib,sub)
                print("COVERAGE",totals.tolist(),flush=True)
                if not (totals>0).all():
                    raise AssertionError("unobserved CPU, work, input or changed in-flight demand")
            else:
                live166_check.run(args.case,args.seed,dll,control,lib,folder)
            print("PASS REBUILD166",args.case,"no training",flush=True)
        except Exception:
            traceback.print_exc(file=log)
            raise
    return 0
