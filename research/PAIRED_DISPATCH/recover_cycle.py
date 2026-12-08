"""Replay a complete physical cycle from its full optimizer, replay and RNG checkpoint."""
import argparse
from pathlib import Path

import torch
from edge_joint import matched_service as native
from edge_joint.adaptive_storage import append, publish, run_lock
from edge_joint.paired_runner import timing_episode
from edge_joint.system_timing import configure_system_timing
from research.S_LEARNED.joint import enable_outcome
from scripts.prepare_joint_inputs import prepare
from scripts.train_paired_joint import configure
from .scheduler import install
from .train import Study, record_dispatch_pairs


def run(root,seed):
    worker=root/'candidate'/str(seed)
    prepare()
    with run_lock(worker):
        configure(worker)
        state=torch.load(worker/'last.pt',map_location='cpu',weights_only=False)
        if (state['kind'],state['seed'],state['cycle'],state['checkpoint_gs'])!=('paired_dispatch_training',seed,0,368):
            raise ValueError('This recovery requires the complete first physical cycle')
        learner=native.Learners(seed,scales=state['scales'])
        enable_outcome(learner,cold_start=True,cold_sampling='resident-count')
        install(learner)
        learner.restore(state['state'])
        if learner.counts()['S']!=1600 or learner.hashes()!=native.read(worker/'snapshots'/'368.json')['hashes']:
            raise ValueError('Recovered learner differs from the first-cycle terminal')
        del state
        configure_system_timing(learner.t,'risk',learner.t.system_credit['delay_weight'],bounded_queue=True)
        experiment=Study('direct-matrix',worker/'snapshots',worker,{704})
        spec=native.read('runs/results/EXP112/protocol.json')['candidate']
        with record_dispatch_pairs(learner,worker,1):
            actual,stopped,extra=timing_episode(learner,root/'training',worker,spec,'paired',1,
                shadow_periods=0,train_periods=168,online_improvements=True,experiment=experiment)
        gs=learner.steps+168+actual
        append(worker/'cycles.jsonl',[dict(cycle=1,gs=gs,periods=actual,timing_pair_windows=extra,stopped=stopped)])
        if not stopped:
            if gs!=704 or actual!=168:
                raise RuntimeError('Unexpected recovery terminal')
            publish(worker/'last.pt',dict(kind='paired_dispatch_training',seed=seed,checkpoint_gs=gs,
                cycle=1,scales=learner.t.scales,state=learner.state()))
        native.write(worker/'finished.json',dict(seed=seed,gs=gs,stopped=stopped,counts=learner.counts(),
                                              hashes=learner.hashes()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--seed',type=int,required=True)
    a=p.parse_args()
    run(a.root.resolve(),a.seed)
