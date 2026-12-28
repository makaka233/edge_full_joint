"""Replay only the two observed late G2 severe batches. Never fit or select."""
from argparse import ArgumentParser
import json
import math

import numpy as np
import torch

from agents.policy181 import load, Shared
from training.run179 import archive, prev_phys, read_tracks, rollout
from training.run181 import engine, World, _digest, _publish, ROOT, provenance


def main():
    p=ArgumentParser()
    p.add_argument('--base-only',action='store_true')
    args=p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    dll = engine()
    parent = ROOT/'G2'
    runs = [json.loads(z) for z in (parent/'updates.jsonl').read_text('utf8').splitlines()]
    severe = [r['step'] for r in runs[1000:] if r['pending_10k']]
    assert severe == [1266,1267] and len(runs) == 1280
    out = ROOT/('late_failures_base' if args.base_only else 'late_failures')
    out.mkdir()
    scene = json.loads((parent/'run.json').read_text('utf8'))['scenes'][316]
    records = []
    _publish(out/'run.json', dict(**provenance(dll), scene=scene, steps=severe,base_only=args.base_only))
    with World(dll,scene,12,7) as live:
        prev = None
        for k in (1265,1266,1267):
            row = runs[k-1]
            tracks = read_tracks(parent/row['trace'])
            assert row['stream']==316 and live.metrics()==row['check']['start_metrics']
            for key,t in live.observe().items():
                np.testing.assert_array_equal(t, tracks[0][0]['s'][key])
            if prev is not None:
                for key,t in prev.items():
                    np.testing.assert_array_equal(t, tracks[0][0]['prev'][key])
            if k in severe:
                block = dict(row['block'],carrier=None)
                for name, step, seed in [('G2',k-1,181002),('G2',1280,181002),('L2',1280,181002),
                                         ('G2',1280,181997),('L2',1280,181997)]:
                    path = ROOT/name/f'step_{step:04d}.pt'
                    if args.base_only and (name!='G2' or step!=1280):
                        continue
                    net = load(path)
                    if args.base_only:
                        reduced=Shared().eval().requires_grad_(False)
                        reduced.base.copy_(net.base.detach())
                        reduced.set_temperature(float(net.temperature))
                        net=reduced
                    if step!=1280:
                        net.train().requires_grad_(True)
                    paths,_,_,audit = rollout(net,dll,seed,k,block,live,prev)
                    for p,p0 in zip(paths,tracks):
                        for b,b0 in zip(p,p0):
                            assert b['fp'][0]==b0['fp'][0] and b['y']['arrived']==b0['y']['arrived']
                            if step!=1280:
                                np.testing.assert_array_equal(b['action']['actions'],b0['action']['actions'])
                                assert b['y']['cost']==b0['y']['cost']
                    start=audit['start_metrics']
                    n=audit['arrivals']//4 + start['pending']
                    values=[float(p[-1]['y']['delay']-start['delay'])/n for p in paths]
                    if step!=1280:
                        np.testing.assert_allclose(values,row['individual'],rtol=1e-12,atol=1e-12)
                    stats = archive(out/f'b{k}_{name}_{step}_{seed}.npz',paths)
                    rec=dict(**stats, step=step, source=name, draw_seed=seed, batch=k,base_only=args.base_only,
                             observations_reproduced=True, arrival_fingerprints_matched=True,
                             mean_s=math.fsum(values)/4, paired=values, weights=_digest(path),
                             start_pending=start['pending'], conservation=audit['conservation_max'])
                    records.append(rec)
                    print(k,name,step,seed,round(rec['mean_s'],5),stats['pending_peak'],
                          stats['pending_10k'],flush=True)
            if k!=1267:
                for item in tracks[row['block']['carrier']]:
                    prev=prev_phys(live.step(item['action']['x']))
    _publish(out/'comparison.json',dict(scene=scene,results=records))


if __name__=='__main__':
    main()
