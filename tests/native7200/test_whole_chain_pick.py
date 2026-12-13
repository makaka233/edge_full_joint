"""Exercise Engine::pick directly on recorded nominal layouts at zero clock."""
import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest

from simulation.native.paths import RESULTS


def test_whole_chain_dispatch_at_zero_clock(tmp_path):
    zig = RESULTS / 'NATIVE_7200S_WINDOWS/toolchain/ziglang/zig.exe'
    compiler = str(zig) if zig.is_file() else shutil.which('zig')
    if compiler:
        driver = [compiler, 'c++']
    else:
        compiler = shutil.which('g++') or shutil.which('clang++')
        if not compiler:
            pytest.skip('Requires Zig, GCC or Clang to compile the C++ pick regression')
        driver = [compiler]
    source = Path(__file__).with_name('whole_chain_pick.cpp')
    binary = tmp_path / ('pick.exe' if os.name == 'nt' else 'pick')
    env = dict(os.environ, ZIG_GLOBAL_CACHE_DIR=str(tmp_path / 'zig-global'),
               ZIG_LOCAL_CACHE_DIR=str(tmp_path / 'zig-local'))
    subprocess.run([*driver, '-std=c++17', '-O0', str(source), '-o', str(binary)],
                   cwd=tmp_path, env=env, check=True)
    fixture = RESULTS / 'ENV_MIX_20261213/paired_8211_r0/identity.json'
    data = json.loads(fixture.read_bytes())
    svc = data['services']
    output = [0.] * 28
    for chain, terminal in zip(svc['services'], svc['terminal_output_bytes']):
        for a, b in zip(chain, chain[1:]):
            output[a] = svc['input'][b]
        output[chain[-1]] = terminal * 8e-6
    rows = [data['profile']['cpu'], svc['work'], svc['input'], output,
            *data['fixtures']['whole_home'], *data['fixtures']['whole_office']]
    inputs = '\n'.join(' '.join(map(str, row)) for row in rows) + '\n'
    run = subprocess.run([str(binary)], cwd=tmp_path, input=inputs, text=True,
                         stdout=subprocess.PIPE, check=True)
    print(run.stdout.strip())
    assert run.stdout.strip() == 'whole_home=1/320 whole_office=4/320 events=0 time=0'
