"""Physics only. python -B -m training.deployment study195 --name ..."""
import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np

from simulation.catalog195 import draw
from simulation.world195 import OUT, ROOT, World, native
from training.controls195 import placement

MODES = ('whole','flat','rank','pair','free')


def save(path, value):
    with path.open('x', encoding='utf8') as f:
        json.dump(value, f, allow_nan=False, indent=2)


def evaluate(folder, spec, stream, mode, steps, seconds):
    tag = f"{spec['seed']}_{mode}"
    rows, arrays = [], {}
    start = perf_counter()
    try:
        layout = {}
        with World(spec, stream) as world:
            for t in range(steps):
                selected = (('pair','free','pair')[t%3] if mode=='switch' else mode)
                if selected not in layout:
                    layout[selected] = placement(spec, selected)
                    arrays['deployment_'+selected] = layout[selected]
                row = world.step(layout[selected] if t==0 or mode=='switch' else None,
                                 seconds=seconds)
                rows.append(row)
            rows.append(world.settle())
        last = rows[-1]
        if not np.array_equal(last['ready'],layout[selected]):
            raise RuntimeError('wrong final matrix')
        for key in world.layout:
            arrays[key] = np.stack([row.pop(key) for row in rows])
        np.savez_compressed(folder/(tag+'.npz'), **arrays)
        record = dict(mode=mode, seed=spec['seed'], nodes=spec['nodes'], stream=stream,
                      steps=steps, elapsed=perf_counter()-start, ledger=rows,
                      milliseconds=1000*last['residence']/last['requests'],
                      area_return=-last['area'])
        save(folder/(tag+'.json'),record)
        print(tag, round(record['milliseconds'],3), 'ms', int(last['requests']),
              'requests', round(record['elapsed'],2), 's', flush=True)
        return record
    except Exception as exc:
        save(folder/(tag+'_error.json'),dict(error=str(exc),finished_steps=len(rows),
             mode=mode,seed=spec['seed'],stream=stream,elapsed=perf_counter()-start))
        print(tag,'FAILED',str(exc)[:260],flush=True)
        return None


def main(argv):
    p = argparse.ArgumentParser()
    p.add_argument('--name', required=True)
    p.add_argument('--first',type=int, default=195010)
    p.add_argument('--systems',type=int, default=8)
    p.add_argument('--steps',type=int, default=1)
    p.add_argument('--seconds',type=int,default=7200)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--modes', nargs='+',choices=MODES+('switch',),default=MODES)
    a = p.parse_args(argv)
    if not a.name.replace('_','').isalnum() or min(a.systems,a.steps,a.seconds,a.workers)<=0:
        p.error('use a simple run name and positive sizes')
    if len(set(a.modes))!=len(a.modes):
        p.error('duplicate modes')
    folder = OUT / a.name
    folder.mkdir(parents=True,exist_ok=False)
    lib = native()
    sha = subprocess.check_output(['git','rev-parse','HEAD'],text=True,cwd=ROOT).strip()
    save(folder/'manifest.json',dict(args=vars(a),commit=sha,library=str(lib._name).split('native')[-1]))
    cases = []
    for index in range(a.systems):
        key = a.first+index
        spec = draw(key,(24,32,40,48)[key%4])
        save(folder/f'{key}_system.json',spec)
        cases.extend((folder,spec,10000000+key,k,a.steps,a.seconds) for k in a.modes)
    t = perf_counter()
    with ThreadPoolExecutor(a.workers) as pool:
        data = list(pool.map(lambda case:evaluate(*case),cases))
    if None in data:
        raise RuntimeError('incomplete panel, no aggregate')
    for seed in range(a.first,a.first+a.systems):
        if len({(r['ledger'][-1]['source_hi'],r['ledger'][-1]['source_lo'],r['ledger'][-1]['requests'])
                for r in data if r['seed']==seed})!=1:
            raise RuntimeError('different inputs')
    report = {}
    for k in a.modes:
        rows = [r['ledger'][-1] for r in data if r['mode']==k]
        def total(name):
            return sum(r[name] for r in rows)
        n = total('requests')
        report[k] = dict(requests=int(n),ms=total('area')*1000/n,peak=int(max(r['peak'] for r in rows)),
                         max_s=max(r['longest'] for r in rows),over_one_s=int(total('over_1s')),
                         cpu_ms=total('cpu')*1000/n,wired_ms=total('wired')*1000/n,
                         activation_ms=total('activation')*1000/n,
                         backbone_share=total('backbone_MB')/total('stage_MB'),
                         max_gap=max(r['dual_gap'] for r in rows))
    save(folder/'summary.json',dict(elapsed=perf_counter()-t,results=report))
    print(report,flush=True)
