"""Export inference tensors only and verify draws against recorded decisions."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from agents.policy180 import load_actor
from agents.policy181 import load
from training.run179 import read_tracks

BASE = Path(__file__).resolve().parents[2]/'runs'/'results'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export(study, name, step):
    folder = BASE/study/name
    src = folder/f'step_{step:04d}.pt'
    run = json.loads((folder/'run.json').read_text('utf8'))
    dest = BASE/study/'inference'
    dest.mkdir(exist_ok=True)
    path = dest/f'{name}_{step:04d}.pt'
    loader = load if study=='REBUILD181B' else load_actor
    data = torch.load(src, weights_only=True, map_location='cpu')
    if data['step'] != step or run['init'] != 'random' or run['config']['variant'] != data['variant']:
        raise ValueError('checkpoint identity')
    payload = {k:data[k] for k in ('net','variant','step')}
    if not path.exists():
        tmp = path.with_suffix('.tmp')
        torch.save(payload,tmp)
        os.replace(tmp,path)
    actual = torch.load(path, weights_only=True, map_location='cpu')
    if (actual.keys() != payload.keys() or actual['variant']!=payload['variant']
            or actual['step']!=payload['step']):
        raise ValueError('export metadata')
    torch.testing.assert_close(payload['net'], actual['net'], rtol=0, atol=0)
    before, after = loader(src), loader(path)
    seen = 0
    error = replay_error = frozen_error = 0.
    frozen_changes = 0
    for k in sorted({1, 2, 32, step}):
        # draw is no_grad in both modes. Reconstruct the parameter flags of
        # collection exactly. Also report the independent frozen inference check.
        frozen = loader(folder/f'step_{k-1:04d}.pt')
        behaviour = loader(folder/f'step_{k-1:04d}.pt').train().requires_grad_(True)
        for trajectory in read_tracks(folder/f'episode_{k:04d}.npz'):
            for row in trajectory:
                kwargs = dict(sign=row['sign'], categorical_seed=row['category'])
                obs, prev = row['s'], row['prev']
                ref = row['action']
                fresh = behaviour.draw(obs,row['seed'],prev,**kwargs)
                replay = behaviour.draw(obs,row['seed'],prev,record=ref,**kwargs)
                frozen_replay = frozen.draw(obs,row['seed'],prev,record=ref,**kwargs)
                frozen_draw = frozen.draw(obs,row['seed'],prev,**kwargs)
                frozen_changes += int(not np.array_equal(frozen_draw['actions'],ref['actions']))
                a = before.draw(obs,row['seed'],prev,**kwargs)
                b = after.draw(obs,row['seed'],prev,**kwargs)
                for key in ('actions','x','z','logp','logz'):
                    np.testing.assert_array_equal(a[key],b[key])
                for key in ('actions','x'):
                    np.testing.assert_array_equal(fresh[key],ref[key])
                for key in ('logp','logz'):
                    error=max(error,float(np.max(np.abs(np.asarray(fresh[key])-ref[key]))))
                    replay_error=max(replay_error,float(np.max(np.abs(np.asarray(replay[key])-ref[key]))))
                    frozen_error=max(frozen_error,float(np.max(np.abs(np.asarray(frozen_replay[key])-ref[key]))))
                seen += 1
    if max(error, replay_error) > 1.e-7:
        raise ArithmeticError('seeded reproduction')
    report = dict(file=path.name, inference_sha256=sha(path), source_sha256=sha(src),
                  source_commit=run['version'], study=study, run=name, seed=run['config']['seed'],
                  variant=data['variant'], step=step, draws=seen, exported_policy_exact=True,
                  seeded_reproduction_max_log_error=error, optimizer_in_export=False,
                  behaviour_max_log_error=replay_error, frozen_record_max_log_error=frozen_error,
                  frozen_seeded_sequence_changes=frozen_changes)
    path.with_suffix('.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(path.name, seen, error, sha(path),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('study',choices=['REBUILD180','REBUILD181B'])
    p.add_argument('names',nargs='+',choices=['G1','G2','P1','P2','L1','L2'])
    p.add_argument('--step',type=int,choices=(512,1000,1280),default=512)
    args=p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for name in args.names:
        export(args.study,name,args.step)
