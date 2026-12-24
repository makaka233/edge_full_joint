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


def frozen_oracle():
    """Separate scalar enumeration for the v1.0 diagnostic, no kernel calls."""
    from itertools import product
    from math import exp, log, fsum

    def law(t):
        groups = {}
        for x, y, b in product(list(product((0, 1), repeat=3))[1:], repeat=3):
            n = tuple(i+j for i, j in zip(x, y))
            if any(v+2*s>cap or 2*v+s>4 for v,s,cap in zip(n,b,(3,3,4))):
                continue
            G = sum(n)+sum(b)+.9*x[0]*b[1]-.85*y[1]*b[2]+.4*(x[0]!=y[1])
            groups.setdefault((n,b), []).append((x,y,G))
        out = {}
        for z,alpha in ((-1,.57),(1,.43)):
            h = [t*(j==0)+.12*j+.42*z*(j-1) for j in range(3)]
            w = [-.2+.25*z*j for j in range(3)]
            L = [[0,log((exp(v)+exp(u))/2),v+u] for v,u in zip(h,w)]
            F = {(n,b):exp(fsum(L[j][n[j]]+.16*(j+1)*n[j]*b[j]-.25*n[j]+.39*z*b[j]
                                for j in range(3))) for n,b in groups}
            Z = fsum(F.values())
            for (n,b),cells in groups.items():
                U = [exp(fsum(h[j]*x[j]+w[j]*y[j]+.37*x[j]*b[(j+1)%3]
                              for j in range(3))) for x,y,_ in cells]
                norm = fsum(U)
                for (x,y,G),u in zip(cells,U):
                    out.setdefault((x,y,b),[]).append((alpha*F[n,b]/Z,u/norm,G))
        if len(out)!=174 or len(groups)!=70:
            raise RuntimeError("independent support mismatch")
        return out

    def parts(pair):
        py = sum(p for p,_,_ in pair)
        return py,sum(p*q for p,q,_ in pair)/py

    e = 1e-5
    baseline,plus,minus = (law(t) for t in (.27,.27+e,.27-e))
    pg_y = pg_b = partial = 0.
    for key,cell in baseline.items():
        G = cell[0][2]
        p,q = parts(cell)
        pp,qp = parts(plus[key])
        pm,qm = parts(minus[key])
        pg_y += G*q*(pp-pm)/(2*e)
        pg_b += G*p*(qp-qm)/(2*e)
        partial += G*sum(cell[z][0]*(plus[key][z][1]-minus[key][z][1]) for z in range(2))/(2*e)
    vals = (pg_y,pg_b,pg_y+pg_b,pg_y+partial)
    print("independent scalar oracle PG_Y=%.12g PG_B=%.12g total=%.12g wrong=%.12g" % vals,flush=True)
    ref = (.167260942793,.045394293996,.212655236788,.213998103145)
    if any(abs(x-y)>2e-8 for x,y in zip(vals,ref)):
        raise RuntimeError("frozen diagnostic failed")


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
    frozen_oracle()
    subprocess.run([cc,*flags,files[0],"-o",str(exe)],cwd=root,check=True)
    with (folder/"verification.log").open("w",encoding="utf-8") as log:
        with subprocess.Popen([str(exe),str(args.seed),str(args.draws),str(args.repeats)],
                              cwd=root,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                              text=True) as proc:
            for line in proc.stdout:
                log.write(line)
                print(line,end="",flush=True)
            return proc.wait()
