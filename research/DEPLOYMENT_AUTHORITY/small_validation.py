"""Follow-up at the lower probe amplitude on the same 931/932 traces as the primary test."""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from research.FACTUAL_DST import evaluate as frozen
from research.PAIRED_DISPATCH.opportunity import csv_rows, write_json
from scripts.prepare_joint_inputs import prepare
from . import evaluate as common
from .return_validation import DEMANDS, run

REGISTRATION = {
    "comparison": "Repeat all eight 168-window frozen cells of 931/932 on the 0.20 training configuration.",
    "scope": "Secondary follow-up on previously evaluated cases. No new independent demand or change to the decoder or reward.",
    "decision": "Per seed and case, compare original mean reward, mean penalized latency, fees, severe windows, censoring, drops and terminal backlog with original, centered, and the 0.60 control. Quantify auxiliary risks separately."
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--controls", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--summarize", action="store_true")
    args=parser.parse_args()
    prepare()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    write_json(out/'registration.json', REGISTRATION)
    jobs = [common.Job(args.root.resolve(),out,f'return_small_{mode}',seed,64,case,'return_small',mode,168)
            for seed in common.SEEDS for case in DEMANDS for mode in ('physical','joint')]
    if not args.summarize:
        with ProcessPoolExecutor(max_workers=args.workers,initializer=frozen._worker_init) as pool:
            list(pool.map(run,jobs))
        return
    receipt = frozen.verify(jobs,cases={case:(seed,index,168) for case,(seed,index) in DEMANDS.items()})
    with (args.controls/'outcomes.csv').open() as f:
        refs = {(int(row['seed']),row['case'],row['dispatch'],row['method']):row for row in csv.DictReader(f)}
    records = []
    for job in jobs:
        meta = json.loads(job.checkpoint.with_suffix('.json').read_bytes())
        spec = meta['deployment_specification']
        if not (meta['return_only_credit'] and np.isclose(meta['return_probe_amplitude'], .2)
                and spec['centered_initial_scores'] and spec['initial_active_probability'] == .25):
            raise ValueError(f'Missing registered low-amplitude parameters in {job.checkpoint}')
        result = json.loads((job.folder/'summary.json').read_bytes())
        with (job.folder/'windows.csv').open() as f:
            windows = list(csv.DictReader(f))
        if job.dispatch == 'physical' and len({w['active_matrix'] for w in windows}) != 1:
            raise ValueError('First placement did not stay fixed')
        for method in ('original','centered','return_credit'):
            ref = refs[job.seed,job.case,job.dispatch,method]
            if any(str(result[k]) != ref[k] for k in ('case','seed','requests','trace','external')):
                raise ValueError('Request or environment mismatch')
        copies=[int(w['active_matrix'],16).bit_count() for w in windows]
        records.append(dict(method='return_small',dispatch=job.dispatch,case=job.case,seed=job.seed,
                            opening_replicas=copies[0],mean_replicas=float(np.mean(copies)),**{k:result[k] for k in
                            ('reward','mean_ms','p99_ms','fee','severe','censored','dropped','terminal','worst_reward','requests','trace','external','weights')}))
    csv_rows(out/'outcomes.csv',records)
    write_json(out/'verification.json',receipt)


if __name__ == '__main__':
    main()
