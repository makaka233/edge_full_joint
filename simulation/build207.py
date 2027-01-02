"""Build the shared event engine in this round's own results directory."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess

ROOT = Path("runs/results/REBUILD207")
LIB = ROOT / ("physical207.dll" if os.name == "nt" else "physical207.so")


def build(root=ROOT, lib=LIB):
    root.mkdir(parents=True, exist_ok=True)
    compiler = root / "compiler/ziglang" / ("zig.exe" if os.name == "nt" else "zig")
    if not compiler.is_file():
        compiler = ROOT / "compiler/ziglang" / compiler.name
    cc = [str(compiler), "c++"] if compiler.is_file() else [shutil.which("c++") or "zig"]
    if cc == ["zig"]:
        cc.append("c++")
    temp = (root / "tmp").resolve()
    temp.mkdir(exist_ok=True)
    env = dict(os.environ, TMP=str(temp), TEMP=str(temp), TMPDIR=str(temp),
               ZIG_GLOBAL_CACHE_DIR=str((root / "zig_global").resolve()),
               ZIG_LOCAL_CACHE_DIR=str((root / "zig_local").resolve()))
    subprocess.run([*cc, "-std=c++20", "-O3", "-fPIC", "-shared",
                    "simulation/edge205.cpp", "-o", str(lib)], env=env, check=True)
    print(lib, hashlib.sha256(lib.read_bytes()).hexdigest())


if __name__ == "__main__":
    build()
