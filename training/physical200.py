"""Whole-system physical comparison. Never invokes learning."""
import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from training.physical199 import simulate, revision
from simulation.control199 import POLICIES
from simulation.world200 import make
from simulation.capacity199 import balanced
from simulation.joint200 import choose as joint
from simulation.control199 import choose as reference

ROOT = Path('runs/results/REBUILD200')
ARMS = ('balance','plus','chain','coupled','adaptive','packed','shared') + POLICIES


def decision(name, obs, prev=None):
    if prev is not None and name not in ('dynamic','adaptive'):
        return prev
    if name in ('packed','shared'):
        return joint(obs,whole=name=='packed',common=True)
    if name in ('chain','coupled','adaptive'):
        return joint(obs, prev, whole=name=='chain')
    if name in ('balance','plus'):
        return balanced(obs, split=name=='plus')
    return reference(name, obs, prev)


def run(args):
    seed, name, hours, folder, sha, profile = args
    from simulation.mixed200 import make as mixed
    from simulation.corpus200 import make as corpus
    factory = {'system200':make, 'mixed200':mixed, 'corpus200':corpus}[profile]
    return simulate(seed, name, hours*3600, folder, dll=(ROOT/'physical200.dll').resolve(),
                    sha=sha, profile=profile, generator=factory, policy=decision)['delay_ms']


def main(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument('--label',required=True)
    p.add_argument('--profile',choices=['system200','mixed200','corpus200'],default='system200')
    p.add_argument('--hours',type=int,required=True)
    p.add_argument('--seeds',nargs='+',type=int,required=True)
    p.add_argument('--arms',nargs='+',choices=ARMS,required=True)
    p.add_argument('--jobs',type=int,default=1)
    a=p.parse_args(argv)
    if (a.hours<=0 or a.hours%4 or Path(a.label).name!=a.label or a.label in ('','.','..')
            or len(set(a.seeds))!=len(a.seeds) or len(set(a.arms))!=len(a.arms)):
        p.error('specify unique systems, arms and a multiple of four hours')
    sha=revision()
    out=ROOT/a.label
    out.mkdir(parents=True,exist_ok=True)
    todo=[(seed,arm,a.hours,out,sha,a.profile) for seed in a.seeds for arm in a.arms]
    for seed,arm,*_ in todo:
        if any(out.glob(f'{seed}_{arm}.*')):
            raise FileExistsError(f'{seed}_{arm}')
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        futures={pool.submit(run,job):job for job in todo}
        errors=[]
        for f in as_completed(futures):
            if f.exception():
                errors.append((futures[f][:2],repr(f.exception())))
                print(errors[-1],flush=True)
        if errors:raise RuntimeError(errors)
