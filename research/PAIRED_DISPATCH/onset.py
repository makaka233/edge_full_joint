"""Record the untouched native warmup every eight windows and replay matched onset curves."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

from edge_joint import matched_service as native
from research.D_LEARNED.policy import install
from research.DST_ZERO_FRONTIER.train import Experiment
from research.S_LEARNED.joint import enable_outcome
from scripts import train_paired_joint as original
from scripts.prepare_joint_inputs import prepare
from research.FACTUAL_DST import evaluate as frozen
from .evaluate import Job

PROTOCOL=json.loads(Path(__file__).with_name('onset_protocol.json').read_text())
CASES={str(index):(seed,index,horizon) for seed,index,horizon in PROTOCOL['workloads']}
POINTS=(0,8,16,24,32)


def record(root, archive, seed, cold):
    folder=root/'training'/str(seed)
    if (folder/'verified.json').is_file():
        return
    folder.mkdir(parents=True,exist_ok=True)
    original.configure(folder)
    learner=native.Learners(seed)
    enable_outcome(learner,cold_start=cold,cold_sampling='resident-count' if cold else 'uniform')
    install(learner)
    spec=native.read('runs/results/EXP112/protocol.json')['candidate']
    snapshots=root/'snapshots'/str(seed)
    study=Experiment('direct-matrix',snapshots,folder,set(POINTS))
    exposure=[]
    def record_state():
        study.snapshot(learner,learner.steps)
        exposure.append(dict(gs=learner.steps,temperature=learner.s.online.cold_temperature,
                             labels=learner.s.groups_measured,s_updates=learner.s.updates))
    record_state()
    ds=original.episode
    def intermediate(*args,**kwargs):
        result=ds(*args,**kwargs)
        if learner.steps<32:
            record_state()
        return result
    with patch.object(original,'episode',intermediate):
        original.warmup(seed,root/'training',folder,spec,learner=learner,save=False)
    study.refit_direct(learner,spec,-1,32)
    record_state()
    for gs in (0,32):
        current=json.loads((snapshots/f'{gs}.json').read_text())
        reference=json.loads((archive/'snapshots'/str(seed)/f'{gs}.json').read_text())
        for field in ('hashes','counts','scheduler_specification'):
            if current[field]!=reference[field]:
                raise ValueError(f'Warmup reproduction mismatch for {gs} {field}')
    native.write(folder/'verified.json',dict(seed=seed,cold=cold,endpoints_checked=[0,32],exposure=exposure))


def evaluate(root, seed, cold):
    out=root/'frozen'
    out.mkdir(exist_ok=True,parents=True)
    frozen._worker_init()
    jobs=[Job(root,out,'native',seed,g,c,root) for g in POINTS for c in CASES]
    if cold and seed==PROTOCOL['seeds'][0]:
        jobs += [Job(root,out,'cap10.5',seed,0,c,root) for c in CASES]
    for j in jobs:
        if not (j.folder/'summary.json').exists():
            frozen.evaluate(j,cases=CASES,show_reward=False)
    frozen.verify(jobs,cases=CASES)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('record','evaluate'))
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--arm',choices=('cold','off'),required=True)
    p.add_argument('--seed',type=int,required=True)
    a=p.parse_args()
    prepare()
    root=a.root.resolve()/a.arm
    if a.phase=='record':
        record(root,a.archive.resolve(),a.seed,a.arm=='cold')
    else:
        evaluate(root,a.seed,a.arm=='cold')
