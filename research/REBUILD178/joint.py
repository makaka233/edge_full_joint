"""Frozen 178B intervention on the learned mean of set-dependent route coefficients.

This is an evaluation of functional dependence, not a separately trained baseline.
No endpoint, simulator state, generated action, or label is modified.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
from time import monotonic

import torch

from agents.policy178 import Policy, ROUTE_FIELDS
from training.assess178 import _compare, _directory, _rollout, _write
from training.flow178 import engine


class Centered(Policy):
    def __init__(self, state, fields):
        super().__init__(route=True)
        self.load_state_dict(state)
        self.eval().requires_grad_(False)
        self.keep = torch.tensor([n not in fields for n in ROUTE_FIELDS])

    def forward(self, features):
        mu, site, stage = super().forward(features)
        # Distribution has the same stochastic innovations and support as before.
        # Only the learned coefficient means are zeroed, never the actions.
        return mu*self.keep, site, stage


def run(args):
    start = monotonic()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    folder = _directory(args.run)
    base = _directory(args.baseline)
    config = json.loads((base/'run.json').read_text('utf8'))
    data = json.loads((base/'summary.json').read_text('utf8'))
    if not data['complete']:
        raise ValueError('Incomplete reference')
    step, = config['steps']
    path = _directory(config['source']) / f'step_{step:04d}.pt'
    dll = engine()
    if (hashlib.sha256(path.read_bytes()).hexdigest()!=config['weights'][str(step)]
            or hashlib.sha256(dll.read_bytes()).hexdigest()!=config['dll_sha256']):
        raise RuntimeError('Changed checkpoint or physics')
    state = torch.load(path,map_location='cpu',weights_only=True)['net']
    if int(state['anneal'])!=step:
        raise ValueError('Expected a 178B checkpoint')
    conditions = dict(set_routes=['coverage_delta','mandatory_wire','nearest_previous','nearest_following'],
                      all_routes=list(ROUTE_FIELDS[13:20]))
    folder.mkdir(exist_ok=False)
    _write(folder/'run.json',dict(settings=vars(args),original=config,conditions=conditions,
           commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
           script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    panels = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for label,names in conditions.items():
            agent = Centered(state,names)
            directory = folder/label
            directory.mkdir()
            jobs=[pool.submit(_rollout,directory,dll,agent,step,seed,config['periods'],
                              start+args.seconds) for seed in config['seeds']]
            episodes=[job.result() for job in jobs]
            if not all(e['complete'] for e in episodes):
                raise RuntimeError('Unsettled comparison')
            match=_compare(base,directory,data['episodes'],episodes)
            panels[label]=dict(paired=match,episodes=episodes)
            print(label,match['after']['mean_s'],match['after']['peak_pending'],match['scenarios'],flush=True)
    _write(folder/'summary.json',dict(panels=panels,seconds=monotonic()-start))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--baseline',required=True)
    p.add_argument('--run',required=True)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--seconds',type=int,default=900)
    run(p.parse_args())
