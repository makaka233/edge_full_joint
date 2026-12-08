"""From-zero pretraining of the original cold-start dispatch and direct placement."""
import argparse
from pathlib import Path

import torch

from edge_joint import matched_service as native
from edge_joint.adaptive_storage import publish, run_lock
from edge_joint.paired_runner import train_before_shadow
from edge_joint.system_timing import configure_system_timing
from research.D_LEARNED.policy import install as install_placement
from research.DST_ZERO_FRONTIER.train import Experiment
from research.S_LEARNED.joint import enable_outcome
from scripts.prepare_joint_inputs import prepare
from scripts.train_paired_joint import configure, warmup


def generate(seed, directory):
    prepare()
    directory.mkdir(parents=True, exist_ok=True)
    with run_lock(directory):
        configure(directory)
        spec = native.read("runs/results/EXP112/protocol.json")["candidate"]
        learner = native.Learners(seed)
        enable_outcome(learner, cold_start=True, cold_sampling="resident-count")
        install_placement(learner)
        study = Experiment("direct-matrix", directory/"snapshots", directory, {0,32,64})
        study.snapshot(learner, 0)
        warmup(seed, directory, directory, spec, learner=learner, save=False)
        study.refit_direct(learner, spec, -1, 32)
        study.snapshot(learner, 32)
        configure_system_timing(learner.t, "risk", native.read("configs/experiment.json")["cost_model"]["delay_weight"])
        train_before_shadow(learner, directory, directory, spec, "paired")
        study.refit_direct(learner, spec, -1, 64)
        study.snapshot(learner, 64)
        # The legacy stage FIFO is not read by the outcome-ranker loss. Preserve
        # its actual label replay and optimizers, without serializing the unused FIFO.
        state = learner.state(include_scheduler_replay=False)
        state["s"] = learner.s.state_dict(include_history=True)
        publish(directory/"training64.pt", dict(seed=seed, gs=64, scales=learner.t.scales,
            state=state, inactive_sreplay_count=len(learner.sreplay)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--root",type=Path,required=True)
    a=p.parse_args()
    generate(a.seed, a.root.resolve()/str(a.seed))
