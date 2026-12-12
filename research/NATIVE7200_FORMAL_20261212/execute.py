"""Windows formal engineering run. Use only the existing CLI and official gates."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / 'runs/results'
VAL = 'edge_joint.native7200.validation.'


def run(output, build, restart):
    audit = output / 'acceptance'
    audit.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, FAST_NATIVE_BUILD_DIR=str(build), PYTHONUTF8='1',
               PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               OPENBLAS_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
    stamp = str(time.time_ns())
    head = subprocess.check_output(['git','rev-parse','HEAD'], text=True, cwd=ROOT).strip()
    cli = ['scripts.native_7200s','--build-dir',build]

    def logged(name, *args):
        cmd = [sys.executable, '-B', '-u', '-m', *map(str,args)]
        path = audit / f'{name}_{stamp}.log'
        print(name, path, flush=True)
        started = time.time()
        with path.open('x',encoding='utf8') as log:
            proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        with (audit/'commands.jsonl').open('a',encoding='utf8') as f:
            print(json.dumps(dict(head=head,command=cmd,log=path.name,started=started,
                                  elapsed=time.time()-started,code=proc.returncode)),file=f)
        proc.check_returncode()
        return path

    if not restart and (audit/'commands.jsonl').exists():
        raise FileExistsError('Use a fresh output or --continue-run')
    logged('config', *cli,'audit-config','--output',audit/f'config_{stamp}.json')
    unit = logged('units', *cli,'check','tests/test_native_entry.py','tests/test_native_platform.py')
    p9 = audit/f'p9_{stamp}'
    folders = {n:output/f'formal{n}_seed13_14' for n in (168,336)}
    for seed in (13,14):
        # The CLI requires a fresh output for each train. Keep the seed roots isolated.
        logged(f'seed{seed}',VAL+'run_official_acceptance_sequential',
               '--output-root',output/str(seed),'--build-dir',build,'--seeds',seed,
               '--batch-gs','168','--skip-precheck')
        for n, folder in folders.items():
            source = output/str(seed)/folder.name
            files = [f for f in source.glob(f'seed{seed}_*') if f.suffix in {'.json','.csv','.txt'}]
            if n == 168:
                files.append(source/f'seed{seed}_checkpoints/gs00168/physical.bin')
            for f in files:
                dest = folder/f.relative_to(source)
                dest.parent.mkdir(exist_ok=True,parents=True)
                if dest.exists():
                    if dest.read_bytes()!=f.read_bytes():
                        raise ValueError(f'Conflicting evidence {dest}')
                else:
                    shutil.copyfile(f,dest)
            logged(f'single{seed}_{n}',VAL+'validate_official_metrics',folder,
                   '--steps',n,'--seeds',seed)
        if seed == 13:
            weights = output/'13'/folders[168].name/'seed13_evaluation.pt'
            print('Frozen S sha256',hashlib.sha256(weights.read_bytes()).hexdigest(),flush=True)
            logged('p9',VAL+'pair_p9','--output',p9,'--weights',weights)
    for n,folder in folders.items():
        logged(f'metrics{n}',VAL+'validate_official_metrics',folder,'--steps',n,'--seeds',13,14,
               '--output',audit/f'metrics{n}_{stamp}.json')
        logged(f'plot{n}',VAL+'plot_raw',folder,'--label',f'Official {n} GS',
               '--output',output/'figures'/stamp/str(n))
    logged('prefix',VAL+'verify_official',*folders.values())
    logged('gate',VAL+'release_gate','--strict','--unit-log',unit,'--p9-dir',p9,
           '--short-dir',folders[168],'--long-dir',folders[336],'--output',audit/f'gate_{stamp}.json')
    print('Strict engineering gate PASS',stamp,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build-dir',required=True,type=Path)
    parser.add_argument('--output',type=Path,default=RESULTS/Path(__file__).parent.name)
    parser.add_argument('--continue-run',action='store_true')
    a=parser.parse_args()
    if not __debug__ or ROOT!=Path.cwd() or RESULTS.resolve() not in a.output.resolve().parents:
        parser.error('Run at project root with assertions and an output beneath runs/results')
    run(a.output.resolve(),a.build_dir.resolve(),a.continue_run)
