"""Isolate the value of a trained native deployment and timing under one common physical scheduler."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
from unittest.mock import patch

from research.D_LEARNED.evaluate import restored
from research.S_LATENCY.dispatch import DispatchWeights, policy_context
from scripts.prepare_joint_inputs import prepare
from .evaluate import CASES, SEEDS, frozen


MODES=('native704_physicalS','keep704_physicalS')
METRICS=('reward','mean_ms','p99_ms','fee','severe','censored','dropped','terminal')


@dataclass(frozen=True)
class Job(frozen.Job):
    @property
    def checkpoint(self):
        return self.root/'snapshots'/str(self.seed)/f'{self.gs}.pt'


def evaluate(job):
    physical=frozen.physical_evaluation
    def matched(learner,case,spec,**kwargs):
        with patch.object(learner.s,'observe_dispatch',None),policy_context(learner,DispatchWeights()):
            return physical(learner,case,spec,policy='keep' if job.arm.startswith('keep') else 'joint',**kwargs)
    def restore(path):
        learner,ident=restored(path)
        if (ident['seed'],ident['training_gs'])!=(job.seed,job.gs) or not learner.s.cold_start:
            raise ValueError('Expected the original cold training checkpoint')
        return learner
    with patch.object(frozen,'physical_evaluation',matched):
        frozen.evaluate(job,cases=CASES,restore_candidate=restore)


def validate(job,state):
    if (state.get('kind'),state.get('seed'),state.get('checkpoint_gs'))!=('frozen_snapshot',job.seed,job.gs):
        raise ValueError('Different D/T source')


def read_csv(path):
    with path.open() as f:return list(csv.DictReader(f))


def write_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)


def fixed_curve(root,native,output,checkpoints,workers,verify_only):
    prepare();output.mkdir(parents=True,exist_ok=True)
    jobs=[Job(native,output,f'keep{gs}_physicalS',s,gs,c) for gs in checkpoints for s in SEEDS for c in ('923','924')]
    if not verify_only:
        with ProcessPoolExecutor(max_workers=workers,initializer=frozen._worker_init) as pool:
            list(pool.map(evaluate,jobs))
    cap=[Job(native,root/'frozen','cap10.5',SEEDS[0],0,c) for c in ('923','924')]
    receipt=frozen.verify(jobs+cap,cases=CASES,validate_snapshot=validate)
    rows=[]
    for job in jobs:
        r=json.loads((job.folder/'summary.json').read_text())
        if r['redeploy'] or receipt['cells'][job.folder.name]['actual_placement_changes']:
            raise ValueError('KEEP-only deployment curve changed its initial matrix')
        rows.append(dict(case=job.case,seed=job.seed,gs=job.gs,arm=job.arm,**{m:r[m] for m in METRICS}))
    write_csv(output/'keep_physicalS_requested_checkpoints.csv',rows)
    (output/'keep_curve_verification.json').write_text(json.dumps(receipt,indent=2))


def run(root,native,output,workers,verify_only):
    prepare(); output.mkdir(parents=True,exist_ok=True)
    jobs=[Job(native,output,arm,seed,704,c) for c in ('923','924') for seed in SEEDS for arm in MODES]
    if not verify_only:
        with ProcessPoolExecutor(max_workers=workers,initializer=frozen._worker_init) as pool:
            list(pool.map(evaluate,jobs))
    cap=[Job(native,root/'frozen','cap10.5',SEEDS[0],0,c) for c in ('923','924')]
    receipt=frozen.verify(jobs+cap,cases=CASES,validate_snapshot=validate)
    registry={}; output_rows=[]; differences=[]; old_controls=[]
    for cj in cap:
        case=cj.case
        ref=json.loads((cj.folder/'summary.json').read_text());cap_rows=read_csv(cj.folder/'windows.csv')
        ids=[(r['period'],r['requests'],r['external_sha256'],r['trace_sha256']) for r in cap_rows]
        for seed in SEEDS:
            x=root/'rule_factorial'/f'{case}_{seed}_learned_physical'
            prev=json.loads(x.with_suffix('.json').read_text());earlier=read_csv(x.with_suffix('.csv'))
            if (prev['weights']!=frozen.checksum(native/'snapshots'/str(seed)/'32.pt') or
                    (prev['external'],prev['trace'],prev['requests'])!=(ref['external'],ref['trace'],ref['requests']) or
                    [(r['period'],r['requests'],r['external'],r['trace']) for r in earlier]!=ids or
                    len({r['matrix'] for r in earlier})!=1):
                raise ValueError('Different learned 32-GS layout source, requests, or initial-only timing')
            if (not math.isclose(prev['reward'],sum(float(r['raw_reward']) for r in earlier)/168,abs_tol=1e-8) or
                    not math.isclose(prev['mean_ms'],sum(float(r['penalized_ms'])*int(r['requests']) for r in earlier)/ref['requests'],abs_tol=1e-8)):
                raise ValueError('Inconsistent previous learned D32 unit dispatch measurements')
            old_controls.append(dict(seed=seed,case=case,summary=frozen.checksum(x.with_suffix('.json')),
                                     windows=frozen.checksum(x.with_suffix('.csv')),weights=prev['weights']))
            regs={'cap10.5':dict(ref,redeploy=0,changes=0),'keep32_physicalS':dict(prev,redeploy=0,changes=0)}
            starts=[]
            for mode in MODES:
                j=Job(native,output,mode,seed,704,case);r=json.loads((j.folder/'summary.json').read_text());
                win=read_csv(j.folder/'windows.csv');starts.append(win[0]['active_matrix'])
                cell=receipt['cells'][j.folder.name];r['changes']=cell['actual_placement_changes']
                if mode==MODES[1] and (r['changes'] or r['redeploy']):raise ValueError('KEEP reference changed placement')
                regs[mode]=r
            if len(set(starts))!=1:raise ValueError('Timing interventions did not share initial layout')
            for mode,row in regs.items():
                output_rows.append(dict(case=case,seed=seed,arm=mode,**{k:row[k] for k in (*METRICS,'redeploy','changes')}))
            for a,b in ((MODES[0],'cap10.5'),(MODES[0],'keep32_physicalS'),(MODES[1],'cap10.5'),
                        (MODES[1],'keep32_physicalS'),(MODES[0],MODES[1])):
                differences.append(dict(case=case,seed=seed,arm=a,reference=b,**{k:regs[a][k]-regs[b][k] for k in METRICS}))
            registry[f'{case}/{seed}']=starts[0]
    write_csv(output/'physical_metrics.csv',output_rows);write_csv(output/'matched_contrasts.csv',differences)
    receipt.update(new_episodes=8,new_physical_windows=1344, common_scheduler='DispatchWeights(1,1,1)',
                   identical_initial_layout_704=registry,verified_archived_32gs=old_controls)
    (output/'verification.json').write_text(json.dumps(receipt,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--native',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--workers',type=int,choices=(1,2),default=2)
    p.add_argument('--gs',type=int,nargs='+',choices=(0,32,64,176,368,704),
                   help='Additional KEEP-only checkpoints. Omit for the direct 704-GS timing and placement controls.')
    p.add_argument('--verify-only',action='store_true');a=p.parse_args()
    if a.gs:
        fixed_curve(a.root.resolve(),a.native.resolve(),a.output.resolve(),sorted(set(a.gs)),a.workers,a.verify_only)
    else:
        run(a.root.resolve(),a.native.resolve(),a.output.resolve(),a.workers,a.verify_only)
