"""Frozen diagnostic, not an initialization path for training. Never pick actions by cost."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import sys

import torch

from agents.policy180 import load_actor
from agents.policy181 import Shared
from training.eval180 import _digest, _flow, _publish

BASE = Path(__file__).resolve().parents[2]/'runs/results/REBUILD180'
OUT = BASE.parent/'REBUILD181B'/'ablate180'


def evaluate(src, k, dll, pool):
    panel = json.loads((BASE/f'const_{src}_{k:04d}'/'summary.json').read_text('utf8'))
    path = BASE/src/f'step_{k:04d}.pt'
    assert panel['temp']==.2 and panel['dll_sha256']==_digest(dll)
    assert panel['weights'][str(k)]==_digest(path) and panel['periods']==6
    old = load_actor(path)
    reduced = Shared().eval().requires_grad_(False)
    reduced.base.copy_(old.base.detach())
    reduced.set_temperature(.2)
    out = OUT/f'{src}_{k:04d}'
    out.mkdir(parents=True)
    fut = [pool.submit(_flow, out, dll, (reduced,.2), k, seed, 6, 'none') for seed in panel['seeds']]
    flows = [f.result() for f in fut]
    for a, b in zip(panel['flows'], flows):
        assert a['seed']==b['seed'] and a['arrived']==b['arrived'] and a['input_digest']==b['input_digest']
    mean = sum(f['request_s'] for f in flows)/sum(f['arrived'] for f in flows)
    item = dict(source=src,step=k,weights=panel['weights'],seeds=panel['seeds'],temperature=.2,
                original=panel['aggregate'][str(k)],without_high_dimensional_heads=mean,
                severe=sum(f['pending_10k'] for f in flows),per_flow=flows)
    _publish(out/'comparison.json',item)
    print(src,k,round(item['original']['mean_s'],6),round(mean,6),item['severe'],flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    dll = BASE/'agentd179_6f073c000eb4315d.dll'
    assert _digest(dll)=='307c89395f6bff83073a2c714a6b7cbca1975c0f82b0f7b2dbbc0ff6b8a3d630'
    with ThreadPoolExecutor(max_workers=3) as workers:
        for k in (32,64,192):
            for name in ('G1','G2'):
                evaluate(name,k,dll,workers)
