"""Matched deployment-only and joint tests on independently specified arrivals."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import csv
from dataclasses import dataclass
import json
from pathlib import Path
from statistics import NormalDist
from unittest.mock import patch

import numpy as np
import torch
from research.D_LEARNED.evaluate import restored
from research.FACTUAL_DST import evaluate as frozen
from research.S_LATENCY.dispatch import DispatchWeights, policy_context
from research.PAIRED_DISPATCH.opportunity import csv_rows, write_json
from scripts.prepare_joint_inputs import prepare

PROTOCOL = json.loads(Path(__file__).with_name('protocol.json').read_bytes())
SEEDS = PROTOCOL['seeds']
WORKLOADS = PROTOCOL['additional_workloads']
PROBABILITY = {'neutral': .5, 'sparser': .25, 'stress': .125}


@dataclass(frozen=True)
class Job(frozen.Job):
    source_arm: str
    dispatch: str
    periods: int

    @property
    def checkpoint(self):
        return self.root/'snapshots'/str(self.seed)/f'{self.gs}.pt'


def cases(periods):
    return {key:(seed,i,periods) for key,(seed,i) in WORKLOADS.items()}


def jobs_for(arm,root,out):
    if arm == 'rule':
        return [Job(root,out,'cap10.5',SEEDS[0],0,c,arm,'rule',168) for c in WORKLOADS]
    plans=[]
    for seed in SEEDS:
        for case in WORKLOADS:
            for gs in ((0,) if arm=='stress' else (0,32,64)):
                plans.append(Job(root,out,f'{arm}_physical16',seed,gs,case,arm,'physical',16))
            if arm in PROBABILITY:
                plans.append(Job(root,out,f'{arm}_cold16',seed,0,case,arm,'cold',16))
            if arm!='stress':
                plans.append(Job(root,out,f'{arm}_joint168',seed,64,case,arm,'joint',168))
    return plans


def run_one(job):
    normal = frozen.physical_evaluation
    def restore(path):
        learner,metadata=restored(path)
        if (metadata['seed'],metadata['training_gs'])!=(job.seed,job.gs) or not learner.s.cold_start:
            raise ValueError('Unexpected source')
        if job.gs==0 and job.source_arm in PROBABILITY:
            cut=-.75*NormalDist().inv_cdf(PROBABILITY[job.source_arm])
            if job.source_arm=='stress':
                assert abs(learner.d.finish.item())<1e-7
                with torch.no_grad():
                    learner.d.finish.fill_(cut)
            if not np.isclose(learner.d.finish.item(),cut,rtol=0,atol=1e-7):
                raise ValueError('Incorrect initial threshold')
        return learner
    def controlled(learner,case,config,**options):
        with ExitStack() as stack:
            if job.dispatch=='physical':
                stack.enter_context(patch.object(learner.s,'observe_dispatch',None))
                stack.enter_context(policy_context(learner,DispatchWeights()))
            if job.dispatch in ('physical','cold'):
                options['policy']='keep'
            return normal(learner,case,config,**options)
    with patch.object(frozen,'physical_evaluation',controlled):
        frozen.evaluate(job,cases=cases(job.periods),restore_candidate=restore,show_reward=False)
    print(job.arm,job.seed,job.gs,job.case,flush=True)


def summarize(jobs,out):
    rows=[]
    for length in (16,168):
        group=[j for j in jobs if j.periods==length]
        receipt=frozen.verify(group,cases=cases(length))
        write_json(out/f'verified_{length}.json',receipt)
        for j in group:
            rec=json.loads((j.folder/'summary.json').read_bytes())
            with (j.folder/'windows.csv').open() as f:
                windows=list(csv.DictReader(f))
            masks=np.vstack([np.unpackbits(np.frombuffer(bytes.fromhex(w['active_matrix']),dtype='uint8')) for w in windows])
            raw=[float(w['reward_raw']) for w in windows]
            if j.dispatch in ('physical','cold') and (masks!=masks[0]).any():
                raise ValueError('KEEP failed to retain initial placement')
            rows.append(dict(source=j.source_arm,dispatch=j.dispatch,periods=length,case=j.case,seed=j.seed,
                             gs=j.gs,opening_replicas=int(masks[0].sum()),mean_replicas=float(masks.sum(1).mean()),
                             worst_raw=min(raw),p05_raw=float(np.quantile(raw,.05)),**{k:rec[k] for k in
                             ('reward','mean_ms','p99_ms','fee','severe','censored','dropped','terminal','requests',
                              'weights','trace','external','windows_sha256')}))
    csv_rows(out/'outcomes.csv',rows)
    write_json(out/'verification.json',dict(cells=len(rows),physical_windows=sum(r['periods'] for r in rows),
               model_seeds=SEEDS,workloads=WORKLOADS,protocol=PROTOCOL))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('output','native','neutral','sparser'):
        p.add_argument('--'+name,type=Path,required=True)
    allowed=['native','neutral','sparser','stress','rule']
    p.add_argument('--arms',nargs='+',choices=allowed,default=allowed)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--summarize',action='store_true')
    a=p.parse_args()
    prepare()
    out=a.output.resolve()
    out.mkdir(parents=True,exist_ok=True)
    roots={'native':a.native,'neutral':a.neutral,'sparser':a.sparser,'stress':a.neutral,'rule':a.native}
    jobs=[j for arm in a.arms for j in jobs_for(arm,roots[arm].resolve(),out)]
    if a.summarize:
        if set(a.arms)!=set(allowed):
            p.error('The final summary requires all arms')
        summarize(jobs,out)
    else:
        with ProcessPoolExecutor(max_workers=a.workers,initializer=frozen._worker_init) as pool:
            list(pool.map(run_one,jobs))


if __name__=='__main__':
    main()
