"""Separate early parameter learning from reducing sampling temperature on a specified path."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from edge_joint import matched_service as native
from edge_joint.joint_report import physical_evaluation
from research.D_LEARNED.evaluate import restored
from research.FACTUAL_DST.evaluate import CASES, SEEDS, _worker_init, encode_hashes
from research.S_LEARNED.joint import COLD_TEMPERATURE
from scripts import exp115_parallel, exp115_train
from scripts.prepare_joint_inputs import prepare


def run(job):
    seed,case_key,archive,output=job
    src=archive/'native'/'snapshots'/str(seed)/'32.pt'
    before=json.loads((archive/'early'/f'{case_key}_{seed}_dt32_s0.json').read_text())
    after=json.loads((archive/'frozen'/f'native_{seed}_32_{case_key}'/'summary.json').read_text())
    with TemporaryDirectory(dir=output) as tmp:
        native.ROOT=Path(tmp)/'plans'
        learner,_=restored(src)
        if learner.s.online.cold_temperature!=0.:
            raise RuntimeError('Unexpected native trained scheduler temperature')
        learner.s.online.cold_temperature=learner.s.target.cold_temperature=COLD_TEMPERATURE
        case_seed,idx,periods=CASES[case_key]
        case=exp115_train.make_case(case_seed,'test',idx,h=168)
        with patch.object(exp115_parallel,'plan_guard',lambda _:nullcontext()):
            out=physical_evaluation(learner,case,native.read('runs/results/EXP112/protocol.json')['candidate'],periods=periods)
        ident=(out['metrics']['requests'],out['trace_hash'],encode_hashes(out['external_step_hashes']))
        for r in (before,after):
            if ident!=(r['requests'],r['trace'],r['external']):
                raise ValueError('Early learning measurements use different requests')
        m=out['metrics']
        middle=dict(reward=m['reward'],mean_ms=m['task_penalized']*1000,p99_ms=m['p99']*1000,
                    fee=m['total'],severe=m['severe'],censored=m['censored'])
        record=dict(seed=seed,case=case_key,dt_gs=32,temperatures=[COLD_TEMPERATURE,COLD_TEMPERATURE,0.],
                    requests=ident[0],external=ident[2],s0_original_temperature=before,
                    s32_original_temperature=middle,s32_greedy=after)
        (output/f'{seed}_{case_key}.json').write_text(json.dumps(record,indent=2,allow_nan=False))
        print(seed,case_key,'fixed-temperature ms change',middle['mean_ms']-before['mean_ms'],flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--archive',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    prepare()
    args.output.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=2,initializer=_worker_init) as pool:
        list(pool.map(run,[(s,c,args.archive,args.output) for s in SEEDS for c in ('923','924')]))
