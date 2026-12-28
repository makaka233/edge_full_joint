"""Frozen paired counterfactual for REBUILD181B, with no policy updates.

Keep the 26 learned base coefficients of each full model. Suppress all
other learned outputs, rerun every decision and allow queues to evolve.
"""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import json
import math
from time import monotonic

import torch

from agents.policy181 import load, Shared
from training.run181 import ROOT, _digest, _publish, engine, flow, provenance


def contrast(dll, pool, source, step, main):
    label = (f'main_{source}' + (f'_{step:04d}' if step != 512 else '')
             if main else f'dev_{source}_{step:04d}')
    panel = json.loads((ROOT/label/'summary.json').read_text('utf8'))
    h = 168 if main else 12
    seeds = [181921,181922,181923] if main else [181811,181812,181813]
    path = ROOT/source/f'step_{step:04d}.pt'
    if not (panel['complete'] and panel['dll_sha256']==_digest(dll)
            and panel['weight']==_digest(path) and panel['variant']=='gat'
            and panel['config']['periods']==h and panel['config']['modes']==[7]
            and panel['config']['seeds']==seeds and not panel['config']['fixed']
            and not panel['config']['reference'] and panel['config']['source']==source
            and panel['config']['step']==step and len(panel['flows'])==len(seeds)):
        raise ValueError(label)
    full = load(path)
    reduced = Shared().eval().requires_grad_(False)
    reduced.base.copy_(full.base.detach())
    reduced.set_temperature(panel['temperature'])
    folder = ROOT/'base_only'/label
    folder.mkdir(parents=True,exist_ok=False)
    t0 = monotonic()
    tasks = [pool.submit(flow,folder,dll,reduced,7,s,h,False) for s in seeds]
    results = [v.result() for v in tasks]
    for a,b in zip(panel['flows'],results):
        if (a['seed']!=b['seed'] or a['inputs']!=b['inputs'] or a['n']!=b['n']
                or a['sha256']!=_digest(ROOT/label/a['path'])):
            raise ValueError('unmatched physical inputs')
        b['sha256'] = _digest(folder/b['path'])
        b['intact_s'] = a['mean_s']
        b['intact_severe'] = a['severe']
    mean = math.fsum(f['request_s'] for f in results)/sum(f['n'] for f in results)
    original = panel['aggregate']['7']
    out = dict(**provenance(dll), source=source, step=step, label=label,
               temperature=panel['temperature'], intact=original, weight=panel['weight'],
               base_mean_s=mean, advantage_full_ms=1000*(mean-original['mean_s']),
               base_severe=sum(v['severe'] for v in results), flows=results, seconds=monotonic()-t0)
    _publish(folder/'comparison.json',out)
    print(label,round(original['mean_s']*1000,3),round(mean*1000,3),
          original['severe'],out['base_severe'],flush=True)


if __name__ == '__main__':
    p=ArgumentParser()
    p.add_argument('panel',choices=('dev','main'))
    p.add_argument('step',type=int,choices=(32,512,1000,1280))
    p.add_argument('--sources',choices=('G1','G2'),nargs='+',default=None)
    p.add_argument('--workers',type=int,default=2)
    args=p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    dll=engine()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for src in args.sources or (['G1','G2'] if args.step<=512 else ['G2']):
            contrast(dll,pool,src,args.step,args.panel=='main')
