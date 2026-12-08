"""Independent full-horizon comparison of return-trained D with its no-auxiliary and native controls."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
from . import evaluate as common
from research.FACTUAL_DST import evaluate as frozen
from research.PAIRED_DISPATCH.opportunity import csv_rows,write_json
from scripts.prepare_joint_inputs import prepare
import csv
import json
import numpy as np

DEMANDS={'931':(20390519,931),'932':(20390520,932)}
PROTOCOL=dict(demands=DEMANDS,seeds=common.SEEDS,gs=64,periods=168,
    arms=['original','centered','return_credit'],dispatch=['physical','joint'],
    primary='Mean native reward and request-weighted penalized latency versus original and centered, per seed and case; report all.',
    requirements='No additional severe windows, deadline censoring, drops or terminal backlog in either seed on either fresh demand.',
    physical='Install the actual first D matrix and keep it with a common causal scheduler.',
    joint='Return the three frozen modules to normal joint inference with the original cold-S settings.')


def run(job):
    with patch.object(common,'WORKLOADS',DEMANDS):
        common.run_one(job)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('output','original','centered','return-credit'):
        p.add_argument('--'+name,required=True,type=Path)
    p.add_argument('--methods',nargs='+',choices=PROTOCOL['arms'],default=PROTOCOL['arms'])
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--summarize',action='store_true')
    a=p.parse_args()
    prepare()
    dest=a.output.resolve()
    dest.mkdir(parents=True,exist_ok=True)
    write_json(dest/'registration.json',PROTOCOL)
    jobs=[common.Job(getattr(a,arm).resolve(),dest,f'{arm}_{mode}',seed,64,case,arm,mode,168)
          for arm in a.methods for seed in common.SEEDS for case in DEMANDS for mode in PROTOCOL['dispatch']]
    if not a.summarize:
        with ProcessPoolExecutor(max_workers=a.workers,initializer=frozen._worker_init) as pool:
            list(pool.map(run,jobs))
        return
    assert set(a.methods)==set(PROTOCOL['arms'])
    for job in jobs:
        metadata = json.loads(job.checkpoint.with_suffix('.json').read_bytes())
        treatment = job.source_arm
        expected_arm = 'direct-matrix' if treatment == 'original' else 'prior-free-matrix'
        if metadata['arm'] != expected_arm or bool(metadata.get('return_only_credit', False)) != (treatment == 'return_credit'):
            raise ValueError(f'Wrong training arm for {job.folder}')
        if treatment != 'original':
            spec = metadata['deployment_specification']
            if spec['initial_active_probability'] != .25 or not spec.get('centered_initial_scores', False):
                raise ValueError(f'Wrong initialization for {job.folder}')
    receipt=frozen.verify(jobs,cases={c:(s,i,168) for c,(s,i) in DEMANDS.items()})
    write_json(dest/'verification.json',receipt)
    data=[]
    for j in jobs:
        rec=json.loads((j.folder/'summary.json').read_bytes())
        with (j.folder/'windows.csv').open() as f:
            windows=list(csv.DictReader(f))
        replicas=[int.from_bytes(bytes.fromhex(w['active_matrix']),'big').bit_count() for w in windows]
        if j.dispatch=='physical':
            assert len({w['active_matrix'] for w in windows})==1
        data.append(dict(method=j.source_arm,dispatch=j.dispatch,case=j.case,seed=j.seed,
                         opening_replicas=replicas[0],mean_replicas=float(np.mean(replicas)),
                         **{k:rec[k] for k in ('reward','mean_ms','p99_ms','fee','severe','censored','dropped',
                                               'terminal','worst_reward','requests','trace','external','weights')}))
    csv_rows(dest/'outcomes.csv',data)


if __name__=='__main__':
    main()
