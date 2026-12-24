"""Build and verify the CPU-only REBUILD164 kernel. No training imports."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import time


def main(argv):
    parser = argparse.ArgumentParser(prog="python -B -m training.deployment kernel164")
    parser.add_argument("--draws", type=int, default=2048)
    parser.add_argument("--repeats", type=int, default=21)
    parser.add_argument("--seed", type=int, default=16401)
    parser.add_argument("--sanitize", action="store_true")
    args = parser.parse_args(argv)
    if args.draws<128 or not 1<=args.repeats<=100000 or not 0<=args.seed<2**32:
        parser.error("draws>=128, repeats 1..100000 and a 32-bit unsigned seed required")
    root = Path(__file__).resolve().parents[1]
    cc = shutil.which(os.getenv("CXX", "g++"))
    if not cc:
        parser.error("set CXX to a C++17 GCC/Clang executable")
    folder = root / "runs/results/REBUILD164" / f"kernel-{args.seed}-{time.time_ns()}"
    folder.mkdir(parents=True, exist_ok=False)
    exe = folder / ("check.exe" if os.name=="nt" else "check")
    files = ["tests/joint164.cpp","agents/deployment/joint164.hpp",
             "simulation/native/scenario.hpp","simulation/native/resource_profile.hpp",
             "training/kernel164.py","training/deployment.py"]
    commit = os.getenv("GITHUB_SHA")
    if not commit and shutil.which("git"):
        commit = subprocess.run(["git","rev-parse","HEAD"],cwd=root,stdout=subprocess.PIPE,
                                text=True,check=False).stdout.strip()
    flags = ["-std=c++17","-Wall","-Wextra","-pedantic"]
    flags += (["-O1","-fsanitize=address,undefined","-fno-omit-frame-pointer"]
              if args.sanitize else ["-O3","-DNDEBUG"])
    cpu = platform.processor()
    if platform.system()=="Linux" and Path("/proc/cpuinfo").exists():
        cpu = next((line.partition(":")[2].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                    if line.startswith("model name")),cpu)
    info = dict(commit=commit,host=platform.platform(),cpu=cpu,
                compiler=subprocess.check_output([cc,"--version"],text=True).splitlines()[0],
                flags=flags,args=vars(args),
                sha256={p:hashlib.sha256((root/p).read_bytes()).hexdigest() for p in files})
    print(json.dumps(info), flush=True)
    print("evidence",folder,flush=True)
    (folder/"identity.json").write_text(json.dumps(info,indent=2),encoding="utf-8")
    subprocess.run([cc,*flags,files[0],"-o",str(exe)],cwd=root,check=True)
    with (folder/"verification.log").open("w",encoding="utf-8") as log:
        with subprocess.Popen([str(exe),str(args.seed),str(args.draws),str(args.repeats)],
                              cwd=root,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                              text=True) as proc:
            for line in proc.stdout:
                log.write(line)
                print(line,end="",flush=True)
            return proc.wait()
