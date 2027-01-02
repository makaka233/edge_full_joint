"""B panel: same matched replay as A, anchored to the observed guided history."""
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter,sleep
import sys,json,hashlib
from simulation.replay205b import ROOT,DLL,diagnose,save,revision

def run(panel,label):
    src=ROOT/panel
    run=json.loads((src/'run.json').read_text())
    seeds=run['config']['seeds']
    dest=ROOT/label
    dest.mkdir()
    start=perf_counter()
    meta=dict(sha=revision(),sha256=hashlib.sha256(DLL.read_bytes()).hexdigest(),
              seeds=seeds,panel=panel,anchor='guided')
    save(dest/'run.json',meta)
    with ProcessPoolExecutor(3) as pool:
        jobs={}
        while len(jobs)<len(seeds):
            for seed in seeds:
                if seed in jobs:continue
                name=src/f'{seed}_guided'
                if name.with_suffix('.failure').exists():raise RuntimeError(seed)
                if name.with_suffix('.json').exists():
                    jobs[seed]=pool.submit(diagnose,(seed,dest,panel,'guided','move'))
            if len(jobs)<len(seeds):
                if perf_counter()-start>3600:raise TimeoutError('waiting for panel')
                sleep(5)
        for job in jobs.values():job.result()
    meta['elapsed']=perf_counter()-start
    save(dest/'run.json',meta)
    print(meta)

if __name__=='__main__':run(*sys.argv[1:])
