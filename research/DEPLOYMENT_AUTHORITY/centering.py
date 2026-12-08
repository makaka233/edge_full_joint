"""Prospective evaluation of a resource-independent random matrix initialization."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from unittest.mock import patch
from . import evaluate as shared
from research.FACTUAL_DST import evaluate as frozen
from research.PAIRED_DISPATCH.opportunity import write_json
from scripts.prepare_joint_inputs import prepare

PROTOCOL=json.loads(Path(__file__).with_name('centered_protocol.json').read_bytes())


def replay(job):
    with patch.object(shared,'WORKLOADS',PROTOCOL['unseen']):
        shared.run_one(job)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('neutral','centered','sparser','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--phase',choices=['run','summarize'],default='run')
    a=p.parse_args()
    prepare()
    out=a.output.resolve()
    out.mkdir(parents=True,exist_ok=True)
    jobs=[]
    for method in ('centered','sparser','neutral'):
        for seed in shared.SEEDS:
            for case in PROTOCOL['unseen']:
                for gs,n in ((0,16),(64,16),(64,168)):
                    jobs.append(shared.Job(getattr(a,method).resolve(),out,f'{method}_joint{n}',seed,gs,
                                           case,method,'joint',n))
    if a.phase=='run':
        with ProcessPoolExecutor(max_workers=a.workers,initializer=frozen._worker_init) as pool:
            list(pool.map(replay,jobs))
    else:
        with patch.object(shared,'WORKLOADS',PROTOCOL['unseen']),patch.object(shared,'PROTOCOL',PROTOCOL):
            shared.summarize(jobs,out)
        write_json(out/'registration.json',PROTOCOL)


if __name__=='__main__':
    main()
