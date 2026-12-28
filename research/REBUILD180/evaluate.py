"""Sequence the registered evaluations through the existing Agent-D entry point."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/'runs'/'results'/'REBUILD180'
SOURCES = ('G1','G2','P1','P2')
STEPS = (0,32,64,96,128,192,256,384,512)
SEEDS = (180811,180812,180813)
MAIN = (180921,180922,180923)
HARD = (178932,178933)


def evaluate(name, source, steps, seeds, periods, workers, temperature=None):
    folder = BASE/name
    if (folder/'summary.json').is_file():
        meta = json.loads((folder/'summary.json').read_text('utf8'))
        if (meta['complete'] and meta['source']==source and meta['steps']==list(steps)
                and meta['seeds']==list(seeds) and meta['periods']==periods
                and meta['temp']==temperature and meta['ablate']=='none'):
            return
        raise ValueError(name)
    args = [sys.executable, '-B', '-u', '-m', 'training.deployment', 'evaluate180',
            '--source', source, '--run', name, '--steps', *map(str,steps),
            '--seeds', *map(str,seeds), '--periods', str(periods), '--workers', str(workers)]
    if temperature is not None:
        args += ['--temp', str(temperature)]
    print(datetime.now(timezone.utc).isoformat(), name, flush=True)
    subprocess.run(args, cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    s = json.loads((folder/'summary.json').read_text('utf8'))
    print(name, [(k,round(v['mean_s'],6),v['pending_10k']) for k,v in s['aggregate'].items()],flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('part', choices=['dev', 'main', 'hard', 'reference'])
    p.add_argument('--workers', type=int, default=3)
    p.add_argument('--watch', action='store_true')
    p.add_argument('--sources', nargs='+', choices=SOURCES, default=SOURCES)
    args = p.parse_args()
    if args.part == 'reference':
        for name, seeds in [('main',MAIN),('hard',HARD)]:
            evaluate(name+'_178003','178003',[96],seeds,168,args.workers)
    elif args.part == 'dev':
        remaining = [(k, name) for k in STEPS for name in args.sources]
        while remaining:
            for k, name in list(remaining):
                if not (BASE/name/f'step_{k:04}.pt').is_file():
                    continue
                for panel, temp in [('dev',None),('const',.2)]:
                    evaluate(f'{panel}_{name}_{k:04}', name, [k], SEEDS, 6, args.workers, temp)
                remaining.remove((k,name))
            if not args.watch:
                break
            if remaining:
                time.sleep(30.)
    else:
        for name in args.sources:
            if not (BASE/name/'complete.json').exists():
                raise ValueError(f'incomplete {name}')
            evaluate(args.part+'_'+name, name, [512],
                     MAIN if args.part=='main' else HARD, 168, args.workers)


if __name__ == '__main__':
    main()
