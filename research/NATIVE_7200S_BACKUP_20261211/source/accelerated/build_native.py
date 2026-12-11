"""Build the unchanged exact-event engine on Windows or Linux.

Windows builds use scalar S inference, already supported by the original source.
No physics, network, reward, or demand parameters are changed by this script.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

from native_paths import build_directory, executable_path, library_path


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + '.pending')
    with temporary.open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(value, indent=2) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cxx", help="C++ compiler executable; zig.exe automatically uses its c++ driver")
    parser.add_argument("--output-dir", type=Path, help="Fresh build directory; existing artifacts/logs are never overwritten")
    args = parser.parse_args()
    if args.output_dir:
        os.environ["FAST_NATIVE_BUILD_DIR"] = str(args.output_dir.expanduser().resolve())
    out = build_directory()
    source = Path(__file__).resolve().parent
    compiler = args.cxx or os.environ.get("CXX")
    if not compiler:
        compiler = next((p for name in ("g++", "clang++", "cl", "zig")
                         if (p := shutil.which(name))), None)
    if not compiler:
        parser.error("No C++ compiler found. Supply --cxx <path-to-compiler> (GCC, Clang, MSVC or Zig).")
    resolved = shutil.which(compiler) or str(Path(compiler).resolve())
    if not Path(resolved).is_file():
        parser.error(f"Compiler not found: {compiler}")
    # Rebuilding in-place could leave an old success receipt next to a partial
    # binary after interruption. Require a fresh destination instead.
    protected = [out / name for name in ('build.log', 'build_status.json', 'build_manifest.json',
                                         'build_status.json.pending', 'build_manifest.json.pending')]
    protected += [library_path(), executable_path()]
    if any(path.exists() for path in protected):
        parser.error('Build output contains an earlier attempt. Use a new --output-dir; '
                     'previous logs and artifacts are preserved.')
    out.mkdir(parents=True, exist_ok=True)
    name = Path(resolved).stem.lower()
    driver = [resolved] + (["c++"] if name == "zig" else [])
    commands = []
    if name == "cl":
        common = ["/nologo", "/O2", "/std:c++17", "/EHsc", "/MD"]
        commands.append(driver + common + ["/LD", str(source / "native_api.cpp"),
                         "/Fe:" + str(library_path()), "/Fo:" + str(out / "native_api.obj")])
        commands.append(driver + common + [str(source / "native_exact.cpp"),
                         "/Fe:" + str(executable_path()), "/Fo:" + str(out / "native_exact.obj")])
    else:
        common = ["-O3", "-std=c++17"]
        if os.name != "nt":
            common.append("-fPIC")
        # Zig's C++ compiler is self-contained; do not require a system MinGW install.
        commands.append(driver + common + ["-shared", str(source / "native_api.cpp"),
                         "-o", str(library_path())])
        commands.append(driver + common + [str(source / "native_exact.cpp"),
                         "-o", str(executable_path())])
    started = time.monotonic()
    env = os.environ.copy()
    env.setdefault("ZIG_GLOBAL_CACHE_DIR", str(out / "zig-global-cache"))
    env.setdefault("ZIG_LOCAL_CACHE_DIR", str(out / "zig-local-cache"))
    log = out / "build.log"
    print("Scalar S inference build; no optional SciPy BLAS acceleration.", flush=True)
    env["FAST_NATIVE_BUILD_DIR"] = str(out)
    env["PYTHONPATH"] = str(source) + os.pathsep + env.get("PYTHONPATH", "")
    check_command = [sys.executable, '-B', '-X', 'utf8', '-c',
                     "from native_bridge import Runner; r=Runner('A'); "
                     "v=r.verify(); r.close(); print(v); assert v['code']==0"]
    status = dict(status='BUILDING', compiler=resolved, output_directory=str(out),
                  commands=commands, zero_arrival_check=check_command)
    atomic_json(out / 'build_status.json', status)
    try:
        version_command = ([resolved, 'version'] if name == 'zig' else
                           [resolved] if name == 'cl' else [resolved, '--version'])
        version = subprocess.run(version_command, cwd=out, env=env, capture_output=True,
                                 text=True, encoding='utf-8', errors='replace', timeout=20)
        with log.open('x', encoding='utf-8') as stream:
            stream.write('Compiler version: ' + version.stdout + version.stderr + '\n')
            for command in commands + [check_command]:
                shown = subprocess.list2cmdline(command)
                print(shown, flush=True)
                stream.write(shown + '\n')
                stream.flush()
                result = subprocess.run(command, cwd=out, env=env, stdout=stream,
                                        stderr=subprocess.STDOUT)
                if result.returncode:
                    raise RuntimeError(f'Build/check exited {result.returncode}; inspect {log}')
        manifest = dict(status='BUILT_AND_ZERO_ARRIVAL_CHECKED', compiler=resolved,
                        compiler_sha256=digest(Path(resolved)),
                        compiler_version=(version.stdout + version.stderr).strip(),
                        compiler_version_returncode=version.returncode,
                        platform=platform.platform(), python=sys.version,
                        commands=commands, scalar_inference=True,
                        zero_arrival_check=check_command,
                        physical_GS=0, full_physical_acceptance=False,
                        elapsed_seconds=time.monotonic()-started,
                        sources={p.name: digest(p) for p in
                                 (source / 'native_api.cpp', source / 'native_exact.cpp',
                                  source / 'scenario.hpp', source / 'native_bridge.py',
                                  source / 'native_paths.py', Path(__file__).resolve())},
                        artifacts={p.name: digest(p) for p in (library_path(), executable_path())})
        status.update(status='PASSED', elapsed_seconds=time.monotonic()-started)
        atomic_json(out / 'build_status.json', status)
        # The success receipt is the last committed build operation. A partial
        # artifact or BUILDING/FAILED status alone is never a success receipt.
        atomic_json(out / 'build_manifest.json', manifest)
    except BaseException as exc:
        status.update(status='FAILED_OR_INTERRUPTED', error=repr(exc),
                      elapsed_seconds=time.monotonic()-started)
        atomic_json(out / 'build_status.json', status)
        raise
    print(f"Native engine built and zero-arrival conservation check passed: {out}", flush=True)


if __name__ == "__main__":
    main()
