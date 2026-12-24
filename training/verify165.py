"""Build the C++17 extension and run REBUILD165 numerical tests only."""
import argparse
from contextlib import redirect_stdout
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback


def build(root, folder):
    from setuptools import Distribution, Extension
    from setuptools.command.build_ext import build_ext
    import pybind11
    flags = ["/O2", "/std:c++17", "/bigobj", "/EHsc"] if os.name == "nt" else ["-O3","-std=c++17","-fvisibility=hidden"]
    ext = Extension("_joint165", ["agents/deployment/bind165.cpp"],
                    include_dirs=[pybind11.get_include()], language="c++",
                    define_macros=[("NOMINMAX","1")], extra_compile_args=flags)
    cmd = build_ext(Distribution({"name":"joint165","ext_modules":[ext]}))
    cmd.ensure_finalized()
    cmd.build_lib = str(folder)
    cmd.build_temp = str(folder/"build")
    cmd.run()
    spec = importlib.util.spec_from_file_location("_joint165",cmd.get_ext_fullpath("_joint165"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Tee:
    def __init__(self, log):
        self.log = log

    def write(self, s):
        self.log.write(s)
        return sys.__stdout__.write(s)

    def flush(self):
        self.log.flush()
        sys.__stdout__.flush()


def main(argv):
    p = argparse.ArgumentParser(prog="python -B -m training.deployment network165")
    p.add_argument("--seed",type=int,default=16501)
    a = p.parse_args(argv)
    if not 0 <= a.seed < 2**32:
        p.error("expected uint32 seed")
    root = Path(__file__).resolve().parents[1]
    if Path.cwd().resolve() != root:
        p.error("run from repository root")
    folder = root/"runs/results/REBUILD165"/f"verify-{a.seed}-{time.time_ns()}"
    folder.mkdir(parents=True)
    import torch
    import pybind11
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_default_dtype(torch.float64)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(a.seed)
    files = ["training/deployment.py","training/verify165.py","agents/deployment/joint164.hpp",
             "simulation/native/scenario.hpp","simulation/native/resource_profile.hpp",
             "simulation/native/demand.hpp","agents/deployment/bind165.cpp","tests/network165.py"]
    files += [str(x.relative_to(root).as_posix()) for x in sorted((root/"agents/deployment").glob("*165.py"))]
    if (root/"tests/reference165.py").exists():
        files.append("tests/reference165.py")
    sha = os.getenv("GITHUB_SHA") or subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    info = dict(commit=sha,seed=a.seed,python=sys.version,torch=torch.__version__,
                pybind11=pybind11.__version__,host=platform.platform(),
                sha256={x:hashlib.sha256((root/x).read_bytes()).hexdigest() for x in files})
    (folder/"identity.json").write_text(json.dumps(info,indent=2),encoding="utf-8")
    with (folder/"verification.log").open("w",encoding="utf-8") as log,redirect_stdout(Tee(log)):
        print(json.dumps(info),flush=True)
        try:
            lib = build(root,folder)
            sys.path.insert(0,str(root/"tests"))
            import network165 as verify
            verify.run(lib,a.seed)
            print("PASS REBUILD165 no training, no optimizer steps",flush=True)
        except Exception:
            traceback.print_exc(file=log)
            raise
    return 0
