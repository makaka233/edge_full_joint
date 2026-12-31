"""Physical catalogue-size comparison only. No training dependency."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from simulation.catalog201 import make,eight
from training.physical199 import simulate,revision
from training.physical200 import decision

ROOT=Path('runs/results/REBUILD201')
ARMS=('packed','shared','balance','plus','chain','coupled','adaptive','prefix','split')


def run(args):
    seed,arm,profile,hours,folder,sha=args
    if profile in ('subscribers','nested'):
        from functools import partial
        from simulation.usage202 import make as source
        factory=partial(source,profile=profile)
    else:
        factory={'eight':eight,'diversity':make}[profile]
    return simulate(seed,arm,hours*3600,folder,dll=(ROOT/'physical201.dll').resolve(),
                    sha=sha,profile=profile,generator=factory,policy=decision)['delay_ms']


def main(argv=None, *, subscribers=False):
    p=argparse.ArgumentParser()
    profiles=('subscribers','nested') if subscribers else ('diversity','eight')
    p.add_argument('--profiles',nargs='+',choices=profiles,default=list(profiles[:1] if subscribers else profiles))
    p.add_argument('--seeds',nargs='+',type=int,required=True)
    p.add_argument('--arms',nargs='+',choices=ARMS,default=['packed','shared'])
    p.add_argument('--hours',type=int,required=True)
    p.add_argument('--jobs',type=int,default=1)
    p.add_argument('--suffix',default='')
    a=p.parse_args(argv)
    if (a.hours<=0 or a.hours%4 or a.jobs<1 or
            (a.suffix and not a.suffix.replace('_','').isalnum()) or
            any(len(set(x))!=len(x) for x in (a.seeds,a.arms,a.profiles))):
        p.error('unique conditions, positive jobs and a multiple of 4h required')
    sha=revision()
    todo=[]
    for seed in a.seeds:
        for profile in a.profiles:
            folder=(ROOT.with_name('REBUILD202') if subscribers else ROOT)/(profile+a.suffix)
            folder.mkdir(parents=True,exist_ok=True)
            for arm in a.arms:
                if any(folder.glob(f'{seed}_{arm}.*')):
                    raise FileExistsError((folder,seed,arm))
                todo.append((seed,arm,profile,a.hours,folder,sha))
    errors=[]
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        work={pool.submit(run,t):t for t in todo}
        for f in as_completed(work):
            if f.exception():
                errors.append((work[f][:3],repr(f.exception())))
                print(errors[-1],flush=True)
    if errors:raise RuntimeError(errors)
