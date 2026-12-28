"""Create the predeclared evaluation panels, always through training.deployment."""
from argparse import ArgumentParser
import json
import math
from pathlib import Path
import subprocess
import sys
from time import sleep


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT/'runs/results/REBUILD181B'
AGENTS = ('G1','L1','G2','L2')
DEV = (181811,181812,181813)
MAIN = (181921,181922,181923)
CHECKS = (0,32,64,128,256,384,512)
EXTENDED = (768,1000,1152,1280)
MATCHED = .18+.82*math.exp(-512/55.)


def run(src, step, main, n):
    name = (f'main_{src}' + (f'_{step:04d}' if step!=512 else '')
            if main else f'dev_{src}_{step:04d}')
    path = BASE/name/'summary.json'
    seeds = MAIN if main else DEV
    horizon = 168 if main else 12
    temperature = (MATCHED if step == 32 else None) if main else .2
    if not path.exists():
        cmd = [sys.executable,'-B','-u','-m','training.deployment','evaluate181','--run',name,
               '--source',src,'--step',str(step),'--periods',str(horizon),'--workers',str(n),
               '--seeds',*map(str,seeds)]
        if temperature is not None:
            cmd.extend(['--temp',str(temperature)])
        print('start', name, flush=True)
        subprocess.run(cmd, check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    a = json.loads(path.read_text('utf8'))
    cfg = a['config']
    if not (a['complete'] and cfg['source'] == src and cfg['modes'] == [7]
            and cfg['seeds'] == list(seeds) and cfg['step'] == step and cfg['periods'] == horizon
            and not cfg['fixed'] and not cfg['reference'] and cfg['temp'] == temperature):
        raise ValueError(name)
    v = a['aggregate']['7']
    print(name, round(v['mean_s'],6), v['severe'], v['peak'], flush=True)


if __name__ == '__main__':
    p = ArgumentParser()
    p.add_argument('panel', choices=('dev','main','extra','long','early'))
    p.add_argument('--watch', action='store_true')
    p.add_argument('--sources', choices=AGENTS, nargs='+', default=AGENTS)
    p.add_argument('--workers', type=int, default=3)
    args = p.parse_args()
    main = args.panel in ('main','long','early')
    checks = dict(dev=CHECKS, main=(512,), extra=EXTENDED, long=(1000,1280),early=(32,))[args.panel]
    wanted = [(src,k) for k in checks for src in args.sources if k<=512 or src.endswith('2')]
    while wanted:
        for src,k in list(wanted):
            if (BASE/src/f'step_{k:04d}.pt').exists():
                run(src,k,main,args.workers)
                wanted.remove((src,k))
        if not args.watch:
            break
        if wanted:
            sleep(30.)
