"""Single-core U8 descriptor matching on this Windows workstation.

Run from the checkout with python -B research/REBUILD184/benchmark.py.
Results characterize an exact operator, never an end-to-end application.
"""
import ctypes as ct
from datetime import datetime, timezone
from hashlib import sha256
from itertools import permutations
import json
import os
from pathlib import Path
import platform
import random
import re
import subprocess
import time
import winreg


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1]/'runs'/'results'
OUT = RESULTS/'REBUILD184'/'bench'
ZIG = RESULTS/'REBUILD173'/'toolchain'/'ziglang'/'zig.exe'
KERNEL = HERE/'kernels.cpp'
CORE = 2
N, M = 8192, 128
DIMS = (16, 32, 64, 128)
SEED = 184271
WARMUPS, ROUNDS = 2, 12
FLAGS = ('-std=c++17', '-O3', '-march=haswell', '-mavx2', '-ffreestanding',
         '-fno-exceptions', '-fno-rtti', '-fno-stack-protector', '-nostdlib')
BACKENDS = dict(scalar=['-fno-vectorize', '-fno-slp-vectorize'],
                auto=['-fvectorize', '-fslp-vectorize'], simd=['-DEXPLICIT_AVX2'])


def utc():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    h = sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def check(ok):
    if not ok:
        raise ct.WinError(ct.get_last_error())


def pin():
    # No other process, power plan or system timer is changed.
    api = ct.WinDLL('kernel32', use_last_error=True)
    api.GetCurrentProcess.restype = api.GetCurrentThread.restype = ct.c_void_p
    process = ct.c_void_p(api.GetCurrentProcess())
    thread = ct.c_void_p(api.GetCurrentThread())
    check(api.IsProcessorFeaturePresent(40))  # PF_AVX2_INSTRUCTIONS_AVAILABLE
    check(api.SetPriorityClass(process, 0x4000))  # BELOW_NORMAL_PRIORITY_CLASS
    check(api.SetProcessAffinityMask(process, ct.c_size_t(1 << CORE)))
    permitted, system = ct.c_size_t(), ct.c_size_t()
    check(api.GetProcessAffinityMask(process, ct.byref(permitted), ct.byref(system)))
    if permitted.value != 1 << CORE or api.GetCurrentProcessorNumber() != CORE:
        raise RuntimeError('The logical processor could not be isolated for this process')

    def cycles():
        v = ct.c_ulonglong()
        check(api.QueryThreadCycleTime(thread, ct.byref(v)))
        return v.value

    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, rf'HARDWARE\DESCRIPTION\System\CentralProcessor\{CORE}') as reg:
        model = winreg.QueryValueEx(reg, 'ProcessorNameString')[0].strip()
    info = dict(cpu=model, logical_processors=os.cpu_count(), pinned_logical_processor=CORE,
                process_affinity_mask=permitted.value, priority='below normal', kernel_threads=1,
                platform=platform.platform(), python=platform.python_version(), other_experiments_active=True)
    return cycles, info


def compile_all():
    env = dict(os.environ, ZIG_GLOBAL_CACHE_DIR=str(OUT/'zig-cache'),
               ZIG_LOCAL_CACHE_DIR=str(OUT/'zig-local'), TEMP=str(OUT), TMP=str(OUT))
    version = subprocess.check_output([ZIG, 'version'], cwd=OUT, env=env, text=True).strip()
    compiler = subprocess.check_output([ZIG, 'cc', '--version'], cwd=OUT, env=env, text=True)
    log = dict(zig=version, zig_sha256=digest(ZIG), compiler=compiler,
               kernel_sha256=digest(KERNEL), benchmark_sha256=digest(Path(__file__)), backends={})
    calls = {}
    for name, extra in BACKENDS.items():
        base = [str(ZIG), 'cc', *FLAGS, *extra, str(KERNEL)]
        commands = [base+['-shared', '-o', name+'.dll'], base+['-S', '-masm=intel', '-o', name+'.s']]
        with (OUT/(name+'.log')).open('w', encoding='utf8') as output:
            for cmd in commands:
                subprocess.run(cmd, cwd=OUT, env=env, check=True, stdout=output, stderr=subprocess.STDOUT)
        asm = (OUT/(name+'.s')).read_text('utf8')
        instructions = {op: len(re.findall(r'(?m)^\s*'+op+r'\b', asm))
                        for op in ('imul', 'vpmaddwd', 'vpmovzxbw', 'vpmulld', 'vpmovzxbd', 'vpsubw')}
        if name == 'simd' and not instructions['vpmaddwd']:
            raise RuntimeError('No signed 16-bit AVX multiply-add found in the specialized assembly')
        log['backends'][name] = dict(commands=commands, dll_sha256=digest(OUT/(name+'.dll')),
                                     instruction_counts=instructions)
        f = ct.CDLL(str(OUT/(name+'.dll'))).match
        f.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_uint, ct.c_uint, ct.c_uint]
        f.restype = None
        calls[name] = f
    return calls, log


def main():
    start = utc()
    cycles, hardware = pin()
    for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[key] = '1'
    import numpy as np
    OUT.mkdir(parents=True, exist_ok=True)
    calls, build = compile_all()
    order_rng = random.Random(SEED)
    sets, inputs = {}, {}
    for d in DIMS:
        rng = np.random.default_rng([SEED, d])
        q = rng.integers(0, 256, (N, d), dtype=np.uint8)
        t = rng.integers(0, 256, (M, d), dtype=np.uint8)
        # Also cover equality and the maximum possible signed difference.
        q[0], q[1], t[0], t[1] = 0, 255, 0, 255
        a, b = q.astype(np.int32), t.astype(np.int32)
        # Independent norm identity, in integer arithmetic outside every timed region.
        ref = (a*a).sum(1)[:, None]+(b*b).sum(1)[None, :]-2*(a@b.T)
        if ref.min() != 0 or ref.max() != d*255**2:
            raise ArithmeticError('invalid reference')
        ref = ref.astype(np.uint32)
        # Same arrays, alignment, sweep counts and one output buffer for all three kernels.
        out = np.empty_like(ref)
        args = q.ctypes.data, t.ctypes.data, out.ctypes.data, N, M, d
        sweeps = 512//d
        for name, f in calls.items():
            for _ in range(WARMUPS):
                out.fill(0xffffffff)
                f(*args)
                if not np.array_equal(ref, out):
                    raise ArithmeticError((d, name, 'warmup'))
        inputs[d] = dict(input_sha256=sha256(q.tobytes()+t.tobytes()).hexdigest(),
                         output_sha256=sha256(ref.tobytes()).hexdigest(),
                         sweeps_per_trial=sweeps, distances_per_trial=N*M*sweeps,
                         max_squared_distance=int(ref.max()))
        sets[d] = q, t, ref, out, args, sweeps
    ordering = {}
    for d in DIMS:
        order = list(permutations(calls))*(ROUNDS//6)
        order_rng.shuffle(order)
        ordering[d] = order
    trials = []
    for r in range(ROUNDS):
        dims = list(DIMS)
        order_rng.shuffle(dims)
        for d in dims:
            q, t, ref, out, args, sweeps = sets[d]
            for name in ordering[d][r]:
                fn = calls[name]
                out.fill(0xffffffff)
                wall0 = time.perf_counter_ns()
                cpu0 = time.thread_time_ns()
                c0 = cycles()
                for _ in range(sweeps):
                    fn(*args)
                dc = cycles()-c0
                cpu = time.thread_time_ns()-cpu0
                wall = time.perf_counter_ns()-wall0
                if not np.array_equal(ref, out):
                    raise ArithmeticError((d, name, 'timed result'))
                trials.append(dict(d=d, round=r+1, backend=name, cpu_ns=cpu, wall_ns=wall,
                                   cycles=dc, full_result_exact=True))
    def distribution(series):
        return dict(zip(('min', 'p25', 'median', 'p75', 'max'),
                        np.quantile(series, [0, .25, .50, .75, 1]).tolist()))
    summary = {}
    for d in DIMS:
        result = summary[d] = {}
        for name in calls:
            sample = [x for x in trials if x['d'] == d and x['backend'] == name]
            periods = inputs[d]['distances_per_trial']
            result[name] = info = {}
            for key in ('cpu_ns', 'wall_ns', 'cycles'):
                vals = [x[key]/periods for x in sample]
                med = distribution(vals)
                info[key+'_per_distance'] = med
                info[key+'_speedup_vs_scalar'] = (result['scalar'][key+'_per_distance']['median']/med['median']
                                                  if med['median'] else None)
            info['zero_cpu_samples'] = sum(x['cpu_ns'] == 0 for x in sample)
        print(d, 'speedup vs scalar (thread CPU / wall / cycles):',
              {k: [v[f+'_speedup_vs_scalar'] for f in ('cpu_ns', 'wall_ns', 'cycles')]
               for k, v in result.items()}, flush=True)
    report = dict(start_utc=start, end_utc=utc(), hardware=hardware, build=build, numpy=np.__version__,
                  workload='all-pairs exact squared L2 over synthetic uint8 descriptor rows',
                  query_count=N, template_count=M, inputs=inputs, seed=SEED,
                  warmup_sweeps_per_backend_dimension=WARMUPS, rounds=ROUNDS,
                  trial_order='shuffled dimensions and all six backend orders twice per dimension',
                  notes=[
                      'Single logical processor, one thread per call. Other experiments were running.',
                      'Each sample uses the same full dense matching workload across all backends.',
                      'All warmups and the final output of every timed sample checked against the integer norm identity.',
                      'Median time ratios are dimension-specific. Thread time can be quantized under Windows. Raw samples, cycles and elapsed time are retained.',
                      'No device transfer, queue, network, training, or whole-service benchmark. Do not assign these ratios directly to complete applications.'
                  ], thread_clock=vars(time.get_clock_info('thread_time')), summary=summary, trials=trials)
    (OUT/'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf8')


if __name__ == '__main__':
    main()
