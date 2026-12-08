"""Regenerate the original 64 windows including its real training replay and all RNGs."""
import argparse
from pathlib import Path

from edge_joint import matched_service as native
from edge_joint.adaptive_storage import publish, run_lock
from edge_joint.paired_runner import train_before_shadow
from edge_joint.system_timing import configure_system_timing
from research.D_LEARNED.policy import install
from research.DST_ZERO_FRONTIER.train import Experiment
from research.S_LEARNED.joint import enable_outcome
from scripts.prepare_joint_inputs import prepare
from scripts.train_paired_joint import configure, warmup


def generate(root, seed):
    root=root.resolve()
    folder=root/'candidate'/str(seed)
    folder.mkdir(parents=True, exist_ok=True)
    with run_lock(folder):
        path=folder/'prefix64.pt'
        if path.exists():
            raise FileExistsError(path)
        prepare()
        configure(folder)
        spec=native.read('runs/results/EXP112/protocol.json')['candidate']
        learner=native.Learners(seed)
        enable_outcome(learner,cold_start=True,cold_sampling='resident-count')
        install(learner)
        experiment=Experiment('direct-matrix',folder/'snapshots',folder,{0,32,64})
        experiment.snapshot(learner,0)
        warmup(seed,root/'training',folder,spec,learner=learner,save=False)
        experiment.refit_direct(learner,spec,-1,32)
        experiment.snapshot(learner,32)
        configure_system_timing(learner.t,'risk',native.read('configs/experiment.json')['cost_model']['delay_weight'])
        train_before_shadow(learner,root/'training',folder,spec,'paired')
        experiment.refit_direct(learner,spec,-1,64)
        experiment.snapshot(learner,64)
        publish(path,dict(seed=seed,checkpoint_gs=64,scales=learner.t.scales,state=learner.state()))
        print('Protected prefix',seed,learner.counts(),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',required=True,type=Path)
    parser.add_argument('--seed',required=True,type=int)
    args=parser.parse_args()
    generate(args.root,args.seed)
