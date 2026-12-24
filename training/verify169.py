"""REBUILD169 Windows FP64 verification. No training entry or optimizer."""
import argparse
from contextlib import redirect_stdout
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import torch
from training.verify165 import build, Tee
from training.verify166 import FLAGS
from training.verify168 import config, emit
from training.environment import load_library


def main(argv):
    p = argparse.ArgumentParser()
    p.add_argument("case",choices=("oracle","formal2","formal3","diagnostic"))
    case = p.parse_args(argv).case
    root = Path(__file__).resolve().parents[1]
    if os.name!="nt" or not __debug__ or Path.cwd()!=root:
        p.error("Windows repository root with assertions required")
    sys.path.insert(0,str(root/"tests"))
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_default_dtype(torch.float64)
    torch.use_deterministic_algorithms(True)
    folder = root/"runs/results/REBUILD169"/f"{case}-{time.time_ns()}"
    folder.mkdir(parents=True)
    sha = os.getenv("GITHUB_SHA") or subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    files = [f for path in ("agents/deployment","simulation/native","training","tests")
             for f in Path(path).iterdir() if f.suffix in (".cpp",".hpp",".py")]
    info = dict(commit=sha,host=platform.platform(),python=sys.version,torch=str(torch.__version__),
                flags=FLAGS,case=case,compiler=subprocess.check_output(["g++","--version"],text=True).splitlines()[0],
                sha256={str(f):sha256(f.read_bytes()).hexdigest() for f in files})
    (folder/"identity.json").write_text(json.dumps(info,indent=2))
    with (folder/"verification.log").open("w",encoding="utf8") as log,redirect_stdout(Tee(log)):
        emit("BUILD",sha=sha,case=case,host=info["host"],compiler=info["compiler"],
             actor_seeds=[16601,16602,16644],critic_offset=169000,oracle=16901,
             comparison="exact replay; target and losses 1e-10 abs/rel; score 2e-9 abs/rel, rel L2 <1e-8; "
                        "FD step 1e-4 abs 2e-8 rel 2e-5 rel L2 <2e-5")
        lib = build(root,folder)
        if case=="oracle":
            from oracle169 import enumerate_credit
            enumerate_credit(lib)
        else:
            flags = ["-std=c++17","-O2","-shared","-DNDEBUG","-static","-static-libgcc","-static-libstdc++"]
            subprocess.run(["g++",*flags,*["-DREBUILD"+v for v in FLAGS.split()],
                            "simulation/native/interface168.cpp","-o",str(folder/"engine.dll")],check=True)
            from learning169 import verify
            verify(load_library(folder/"engine.dll"),lib,config(case,folder),folder)
        print("PASS",case,sha,flush=True)
