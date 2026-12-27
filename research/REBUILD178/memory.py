"""Independent frozen input interventions. The live world is never cleared."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import subprocess
from time import monotonic

import numpy as np
import torch

from training.assess178 import _directory, _rollout, _write, _policy, _compare
from training.flow178 import engine


class Intervene:
    def __init__(self, policy, condition):
        self.net = policy
        self.condition = condition

    def draw(self, state, draw, previous):
        # Leave physical capacities, live topology and actual simulator intact.
        s = dict(state)
        if self.condition == 'no_events':
            previous = None
        elif self.condition == 'no_history':
            s['history'] = np.zeros_like(s['history'])
            s['valid'] = np.zeros_like(s['valid'])
        else:
            raise ValueError(self.condition)
        return self.net.draw(s, draw, previous)


def run(args):
    start = monotonic()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    root = _directory(args.run)
    base = _directory(args.baseline)
    config = json.loads((base/'run.json').read_text('utf8'))
    full = json.loads((base/'summary.json').read_text('utf8'))
    if len(config['steps']) != 1 or not full['complete']:
        raise ValueError('Requires a completed single-checkpoint panel')
    step, = config['steps']
    weights = _directory(config['source'])/f'step_{step:04d}.pt'
    dll = engine()
    if (hashlib.sha256(weights.read_bytes()).hexdigest()!=config['weights'][str(step)]
            or hashlib.sha256(dll.read_bytes()).hexdigest()!=config['dll_sha256']):
        raise ValueError('Weights or DLL changed')
    net = _policy(weights)
    root.mkdir(exist_ok=False)
    _write(root/'run.json',dict(baseline=args.baseline,original=config,settings=vars(args),
           commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()))
    panels = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for name in ('no_events','no_history'):
            directory = root/name
            directory.mkdir()
            agent = Intervene(net,name)
            futures = [pool.submit(_rollout,directory,dll,agent,step,seed,config['periods'],
                                   start+args.seconds) for seed in config['seeds']]
            episodes = [f.result() for f in futures]
            if not all(e['complete'] for e in episodes):
                raise RuntimeError('Incomplete intervention')
            match = _compare(base,directory,full['episodes'],episodes)
            count = []
            for seed in config['seeds']:
                for t in range(config['periods']):
                    file = f'step_{step:04d}_seed_{seed}_t{t:03d}.npz'
                    with np.load(base/file) as a,np.load(directory/file) as b:
                        d = int((a['x']!=b['x']).sum())
                    if not t and d:
                        raise RuntimeError('Intervention changed the cold start')
                    count.append(d)
            panels[name] = dict(paired=match,changed_cells=count,episodes=episodes)
            print(name,match['after']['mean_s'],match['after']['peak_pending'],
                  match['wins'],sum(d>0 for d in count),flush=True)
    _write(root/'summary.json',dict(panels=panels,seconds=monotonic()-start))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--baseline',required=True)
    p.add_argument('--run',required=True)
    p.add_argument('--seconds',type=int,default=900)
    p.add_argument('--workers',type=int,default=2)
    run(p.parse_args())
