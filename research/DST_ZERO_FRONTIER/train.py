"""Train from identical random starts under the registered 368-GS first cycle."""
import argparse
from pathlib import Path

import torch

from edge_joint import matched_service as native
from edge_joint.adaptive_storage import append, publish, run_lock
from edge_joint.paired_runner import run, training_period_limit
from edge_joint.system_timing import configure_system_timing
from scripts.joint_compare_frozen import file_hash
from scripts.prepare_joint_inputs import prepare
from scripts.train_paired_joint import configure, warmup


DIRECT_ARM = "direct-matrix"
DIRECT_SHORT_GS = 176
DIRECT_EXTRA_SNAPSHOTS = (32, 64, 112, 144, 176)
COLD_SCHEDULER = "cold-outcome-ranker"
UNIFORM_SCHEDULER = "uniform-outcome-ranker"
SCHEDULERS = ("native", "causal-ddqn", "outcome-ranker", UNIFORM_SCHEDULER, COLD_SCHEDULER)
DEFAULT_SNAPSHOTS = (0, 96, 192, 368, 704, 1712, 3056, 4400)


def valid_budget(arm, windows, scheduler=None):
    effective = scheduler or default_scheduler(arm)
    short = arm == DIRECT_ARM or (arm == "location" and effective == "outcome-ranker")
    return (short and windows == DIRECT_SHORT_GS) or (windows >= 368 and (windows - 368) % 16 == 0)


def default_scheduler(arm):
    return "outcome-ranker" if arm == DIRECT_ARM else "native"


class Experiment:
    def __init__(self, arm, folder, worker, endpoints):
        self.arm = arm
        self.folder = folder
        self.worker = worker
        self.endpoints = endpoints
        self.position = None
        if arm == "location":
            from .online import OnlineLocation
            self.position = OnlineLocation()

    def fit(self, learner, candidate, gs):
        if self.position is not None:
            self.position.fit(learner, candidate, gs, self.worker)

    def refit_direct(self, learner, candidate, cycle, period):
        from research.D_LEARNED.credit import online_update
        report = online_update(learner, candidate, self.worker, cycle, period)
        gs = learner.steps if cycle < 0 else learner.steps + 168*cycle + period
        append(self.worker/"online_deployment.jsonl", [dict(report, gs=gs, cycle=cycle, period=period)])

    def training_state(self):
        return dict(version=1, arm=self.arm, position=self.position.state() if self.position else None)

    def restore(self, record):
        if record.get("version") != 1 or record["arm"] != self.arm:
            raise ValueError("Cannot switch the registered placement treatment on continuation")
        if self.position is not None:
            self.position.restore(record["position"])

    def snapshot(self, learner, gs):
        if gs not in self.endpoints:
            return
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.folder / f"{gs}.pt"
        if path.exists():
            raise FileExistsError(path)
        counts = learner.counts()
        state = learner.state(include_scheduler_replay=False)
        # Only inference snapshots omit the scheduler training replay. last.pt
        # at a full episode boundary retains the complete replay and all optimizers.
        publish(path, dict(checkpoint_gs=gs, seed=learner.seed, state=state,
                           scales=learner.t.scales, kind="frozen_snapshot", original_counts=counts))
        digest = file_hash(path)
        metadata = dict(seed=learner.seed, gs=gs, counts=counts, hashes=learner.hashes(),
                        checkpoint_sha256=digest, arm=self.arm)
        if hasattr(learner.s, "specification"):
            metadata["scheduler_specification"] = learner.s.specification()
        if self.position is not None:
            head_path = path.with_suffix(".head.pt")
            publish(head_path, dict(version=1, checkpoint_sha256=digest, model_seed=learner.seed,
                                    training_gs=gs, state_dict=self.position.head.state_dict()))
            metadata.update(position_updates=self.position.fits, position_hash=self.position.fingerprint(),
                            head_sha256=file_hash(head_path))
        native.write(path.with_suffix(".json"), metadata)


def train(args):
    prepare()
    base = args.root.resolve()
    worker = base / "training" / "workers" / "paired" / str(args.seed)
    worker.mkdir(parents=True, exist_ok=True)
    with run_lock(worker):
        configure(worker)
        candidate = native.read("runs/results/EXP112/protocol.json")["candidate"]
        learner = native.Learners(args.seed)
        scheduler_type = getattr(args, "scheduler", None) or default_scheduler(args.arm)
        if scheduler_type in ("outcome-ranker", UNIFORM_SCHEDULER, COLD_SCHEDULER):
            from research.S_LEARNED.joint import enable_outcome
            enable_outcome(learner, cold_start=scheduler_type != "outcome-ranker",
                           cold_sampling="resident-count" if scheduler_type == COLD_SCHEDULER else "uniform")
        elif scheduler_type == "causal-ddqn":
            from research.S_LATENCY.neural import enable_neural
            enable_neural(learner)
        endpoints = set(args.snapshots if args.snapshots is not None else DEFAULT_SNAPSHOTS)
        if args.arm == DIRECT_ARM:
            from research.D_LEARNED.policy import install
            install(learner)
            if args.snapshots is None:
                endpoints.update(DIRECT_EXTRA_SNAPSHOTS)
        exp = Experiment(args.arm,base / "snapshots" / str(args.seed),worker,endpoints | {args.windows})
        if exp.position is not None:
            exp.position.attach(learner)
        start = 0
        if args.continue_from:
            saved = torch.load(args.continue_from,map_location="cpu",weights_only=False)
            if (saved.get("kind") in ("frozen_snapshot","handover","budget_boundary")
                    or saved["stopped"] or saved["seed"] != args.seed or not saved["online_improvements"]
                    or not saved["staged_timing"] or saved["checkpoint_gs"] != saved["state"]["steps"]+168*(saved["cycle"]+1)):
                raise ValueError("Expected a complete earlier joint cycle of the same seed")
            scheduler_state = saved["state"]["s"]
            spec = scheduler_state.get("outcome_ranker", {})
            saved_type = (COLD_SCHEDULER if spec.get("cold_sampling") == "resident-count" else
                          UNIFORM_SCHEDULER if spec.get("cold_start") else
                          "outcome-ranker" if "outcome_ranker" in scheduler_state else
                          "causal-ddqn" if "causal_dispatch" in scheduler_state else "native")
            if saved_type != scheduler_type:
                raise ValueError("Continuation must use the original scheduler type")
            learner.restore(saved["state"])
            exp.restore(saved["joint_location"])
            start = saved["cycle"] + 1
            training_period_limit(saved["checkpoint_gs"],args.windows)
            del saved
        else:
            if (worker/"started.json").exists() or (worker/"initial.json").exists():
                raise FileExistsError(worker)
            exp.snapshot(learner,0)
            warmup(args.seed,base/"training",worker,candidate,learner=learner,save=False)
        if not start and args.arm == DIRECT_ARM:
            exp.refit_direct(learner,candidate,-1,32)
            exp.snapshot(learner,32)
        if not start:
            configure_system_timing(learner.t,"risk",native.read("configs/experiment.json")["cost_model"]["delay_weight"])
        run(learner,base/"training",worker,candidate,"paired",1,start_cycle=start,staged_timing=True,
            until_gs=args.windows,online_improvements=True,experiment=exp)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scheduler", choices=SCHEDULERS, default=None)
    p.add_argument("--arm",required=True,choices=("native","location",DIRECT_ARM))
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--windows",type=int,default=368)
    p.add_argument("--snapshots",type=int,nargs="+",default=None)
    p.add_argument("--continue-from",type=Path)
    args=p.parse_args()
    if not valid_budget(args.arm, args.windows, args.scheduler):
        p.error("Use 368 GS plus complete blocks of 16, or 176 GS for direct-matrix or the location/outcome-ranker comparison")
    train(args)
