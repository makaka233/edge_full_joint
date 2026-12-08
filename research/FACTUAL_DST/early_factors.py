"""Exchange entire scheduler states between 0 and 32 GS at fixed D/T checkpoints."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from edge_joint import matched_service as native
from edge_joint.joint_report import physical_evaluation
from research.D_LEARNED.evaluate import restored
from scripts import exp115_train, exp115_parallel
from scripts.prepare_joint_inputs import prepare
from .evaluate import CASES, SEEDS, _worker_init, checksum, encode_hashes


def run(spec):
    root,out,seed,name,dt_gs,s_gs=spec
    snaps=root/'native'/'snapshots'/str(seed)
    path=out/f'{name}_{seed}_dt{dt_gs}_s{s_gs}.json'
    if path.exists():
        raise FileExistsError(path)
    with TemporaryDirectory(dir=out) as tmp:
        native.ROOT=Path(tmp)/'plans'
        dfile,sfile=snaps/f'{dt_gs}.pt',snaps/f'{s_gs}.pt'
        learner,dt_id=restored(dfile)
        donor,s_id=restored(sfile)
        learner.s=donor.s
        if (dt_id['seed'],s_id['seed'],dt_id['training_gs'],s_id['training_gs'])!=(seed,seed,dt_gs,s_gs):
            raise ValueError('Incorrect early crossover identity')
        es,ix,count=CASES[name]
        case=exp115_train.make_case(es,'test',ix,h=168)
        with patch.object(exp115_parallel,'plan_guard',lambda _:nullcontext()):
            result=physical_evaluation(learner,case,native.read('runs/results/EXP112/protocol.json')['candidate'],periods=count)
        m=result['metrics']
        ref=json.loads((root/'frozen'/f'native_{seed}_0_{name}'/'summary.json').read_text())
        if (m['requests'],result['trace_hash'],encode_hashes(result['external_step_hashes']))!=(ref['requests'],ref['trace'],ref['external']):
            raise ValueError('Mismatched early crossover request sequence')
        row=dict(seed=seed,case=name,dt_gs=dt_gs,s_gs=s_gs,reward=m['reward'],mean_ms=1000*m['task_penalized'],
                 p99_ms=1000*m['p99'],fee=m['total'],severe=m['severe'],censored=m['censored'],
                 requests=m['requests'],trace=ref['trace'],external=ref['external'],
                 dt_weights=checksum(dfile),s_weights=checksum(sfile))
        temp=Path(tmp)/'record.json'
        temp.write_text(json.dumps(row,indent=2))
        os.replace(temp,path)
        print(path.name,row['mean_ms'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--workers',type=int,default=1)
    a=p.parse_args()
    prepare(); a.output.mkdir(parents=True,exist_ok=True)
    jobs=[(a.root,a.output,seed,c,ds,ss) for c in ('923','924') for seed in SEEDS for ds,ss in ((0,32),(32,0))]
    with ProcessPoolExecutor(max_workers=a.workers,initializer=_worker_init) as pool:
        list(pool.map(run,jobs))
