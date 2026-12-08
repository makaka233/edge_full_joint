"""Train from identical random starts under the registered 368-GS first cycle."""
import argparse
import math
from pathlib import Path

import torch

from edge_joint import matched_service as native
from edge_joint.adaptive_storage import append, publish, run_lock
from edge_joint.paired_runner import run, training_period_limit, train_before_shadow
from edge_joint.system_timing import configure_system_timing
from research.D_LEARNED.credit import PERTURBATION
from scripts.joint_compare_frozen import file_hash
from scripts.prepare_joint_inputs import prepare
from scripts.train_paired_joint import configure, warmup


DIRECT_ARM = "direct-matrix"
PRIOR_FREE_ARM = "prior-free-matrix"
MATRIX_ARMS = (DIRECT_ARM, PRIOR_FREE_ARM)
DIRECT_SHORT_GS = 176
DIRECT_EXTRA_SNAPSHOTS = (32, 64, 112, 144, 176)
COLD_SCHEDULER = "cold-outcome-ranker"
UNIFORM_SCHEDULER = "uniform-outcome-ranker"
SCHEDULERS = ("native", "causal-ddqn", "outcome-ranker", UNIFORM_SCHEDULER, COLD_SCHEDULER)
DEFAULT_SNAPSHOTS = (0, 96, 192, 368, 704, 1712, 3056, 4400)


def valid_budget(arm, windows, scheduler=None):
    effective = scheduler or default_scheduler(arm)
    short = arm in MATRIX_ARMS or (arm == "location" and effective == "outcome-ranker")
    return (arm in MATRIX_ARMS and windows == 64) or (short and windows == DIRECT_SHORT_GS) or (windows >= 368 and (windows - 368) % 16 == 0)


def default_scheduler(arm):
    return COLD_SCHEDULER if arm in MATRIX_ARMS else "native"


def resumed_scheduler(scheduler_state):
    if "outcome_ranker" in scheduler_state:
        spec = scheduler_state["outcome_ranker"]
        if spec.get("cold_sampling") == "resident-count":
            return COLD_SCHEDULER
        if spec.get("cold_start"):
            return UNIFORM_SCHEDULER
        return "outcome-ranker"
    return "causal-ddqn" if "causal_dispatch" in scheduler_state else "native"


class Experiment:
    def __init__(self, arm, folder, worker, endpoints, *, return_only_credit=False, return_probe_amplitude=None):
        if return_only_credit and arm != PRIOR_FREE_ARM:
            raise ValueError("Return-only deployment credit requires the prior-free matrix actor")
        if return_probe_amplitude is not None and (not return_only_credit or
                not math.isfinite(return_probe_amplitude) or return_probe_amplitude <= 0):
            raise ValueError("A finite positive probe amplitude requires return-only deployment credit")
        self.return_probe_amplitude = PERTURBATION if return_probe_amplitude is None else return_probe_amplitude
        self.return_only_credit = return_only_credit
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
        if self.return_only_credit:
            from research.DEPLOYMENT_AUTHORITY.return_credit import online_update
            log_name = "return_deployment_updates.jsonl"
        elif self.arm == DIRECT_ARM:
            from research.D_LEARNED.credit import online_update
            log_name = "online_deployment.jsonl"
        else:
            raise ValueError("No registered deployment refit for this treatment")
        options = {"perturbation": self.return_probe_amplitude} if self.return_only_credit else {}
        report = online_update(learner, candidate, self.worker, cycle, period, **options)
        gs = learner.steps if cycle < 0 else learner.steps + 168*cycle + period
        append(self.worker/log_name, [dict(report, gs=gs, cycle=cycle, period=period)])

    def credit_metadata(self):
        if self.return_only_credit:
            return dict(return_only_credit=True, return_probe_amplitude=self.return_probe_amplitude)
        return {}

    def training_state(self):
        record = dict(version=1, arm=self.arm, position=self.position.state() if self.position else None)
        return dict(record, **self.credit_metadata())

    def restore(self, record):
        if (record.get("version") != 1 or record["arm"] != self.arm
                or record.get("return_only_credit", False) != self.return_only_credit
                or record.get("return_probe_amplitude", PERTURBATION) != self.return_probe_amplitude):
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
        credit_tag = self.credit_metadata()
        publish(path, dict(**credit_tag, checkpoint_gs=gs, seed=learner.seed, state=state,
                           scales=learner.t.scales, kind="frozen_snapshot", original_counts=counts))
        digest = file_hash(path)
        metadata = dict(seed=learner.seed, gs=gs, counts=counts, hashes=learner.hashes(),
                        checkpoint_sha256=digest, arm=self.arm, **credit_tag)
        if self.arm == PRIOR_FREE_ARM:
            metadata["deployment_specification"] = learner.d.specification()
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
        saved = None
        previous_scheduler = None
        if args.continue_from:
            saved = torch.load(args.continue_from, map_location="cpu", weights_only=False)
            if (saved.get("kind") in ("frozen_snapshot", "handover", "budget_boundary")
                    or saved["stopped"] or saved["seed"] != args.seed or not saved["online_improvements"]
                    or not saved["staged_timing"] or saved["checkpoint_gs"] != saved["state"]["steps"]+168*(saved["cycle"]+1)):
                raise ValueError("Expected a complete earlier joint cycle of the same seed")
            previous_scheduler = resumed_scheduler(saved["state"]["s"])
        scheduler_type = getattr(args, "scheduler", None) or previous_scheduler or default_scheduler(args.arm)
        if previous_scheduler is not None and scheduler_type != previous_scheduler:
            raise ValueError("Continuation must use the original scheduler type")
        if scheduler_type in ("outcome-ranker", UNIFORM_SCHEDULER, COLD_SCHEDULER):
            from research.S_LEARNED.joint import enable_outcome
            enable_outcome(learner, cold_start=scheduler_type != "outcome-ranker",
                           cold_sampling="resident-count" if scheduler_type == COLD_SCHEDULER else "uniform")
        elif scheduler_type == "causal-ddqn":
            from research.S_LATENCY.neural import enable_neural
            enable_neural(learner)
        endpoints = set(args.snapshots if args.snapshots is not None else DEFAULT_SNAPSHOTS)
        prior_setting = getattr(args,'initial_active_probability',None)
        centered = getattr(args,'center_initial_scores',False)
        if centered and args.arm != PRIOR_FREE_ARM:
            raise ValueError('Score centering is an initialization of the prior-free actor')
        if prior_setting is not None and (not 0 < prior_setting < 1 or args.arm != PRIOR_FREE_ARM):
            raise ValueError('The initial active probability is specific to the prior-free arm and must lie in (0,1)')
        if args.arm in MATRIX_ARMS:
            from research.D_LEARNED.policy import install, install_prior_free
            if args.arm == DIRECT_ARM:
                install(learner)
            else:
                if saved is not None:
                    original = saved['state'].get('d_architecture',{})
                    if original.get('kind')!=PRIOR_FREE_ARM:
                        raise ValueError('Continuation requires the same placement architecture')
                    known = original['initial_active_probability']
                    if prior_setting is not None and prior_setting != known:
                        raise ValueError('Continuation must use the original initial active probability')
                    prior_setting=known
                    original_centered = original.get('centered_initial_scores',False)
                    if centered and not original_centered:
                        raise ValueError('Cannot change score initialization on continuation')
                    centered = original_centered
                install_prior_free(learner,initial_active_probability=.5 if prior_setting is None else prior_setting,
                                   centered_initial_scores=centered)
            if args.snapshots is None:
                endpoints.update(DIRECT_EXTRA_SNAPSHOTS)
        return_only = getattr(args, "return_only_credit", None)
        probe_amplitude = getattr(args, "return_probe_amplitude", None)
        if saved is not None:
            stored_credit = saved["joint_location"].get("return_only_credit", False)
            if return_only is not None and return_only != stored_credit:
                raise ValueError("Continuation must preserve the original return-credit treatment")
            return_only = stored_credit
            if stored_credit:
                stored_amplitude = saved["joint_location"].get("return_probe_amplitude", PERTURBATION)
                if probe_amplitude is not None and probe_amplitude != stored_amplitude:
                    raise ValueError("Continuation must preserve the registered probe amplitude")
                probe_amplitude = stored_amplitude
        exp = Experiment(args.arm,base / "snapshots" / str(args.seed),worker,endpoints | {args.windows},
                         return_only_credit=bool(return_only), return_probe_amplitude=probe_amplitude)
        if exp.position is not None:
            exp.position.attach(learner)
        start = 0
        if saved is not None:
            learner.restore(saved["state"])
            exp.restore(saved["joint_location"])
            start = saved["cycle"] + 1
            training_period_limit(saved["checkpoint_gs"],args.windows)
            del saved
        else:
            if (worker/"started.json").exists() or (worker/"initial.json").exists():
                raise FileExistsError(worker)
            exp.snapshot(learner,0)
            def intermediate(current):
                if args.arm in MATRIX_ARMS and current.steps < 32:
                    exp.snapshot(current,current.steps)
            warmup(args.seed,base/"training",worker,candidate,learner=learner,save=False,after_episode=intermediate)
        if not start and (args.arm == DIRECT_ARM or exp.return_only_credit):
            exp.refit_direct(learner,candidate,-1,32)
        if not start and args.arm in MATRIX_ARMS:
            exp.snapshot(learner,32)
        if not start:
            configure_system_timing(learner.t,"risk",native.read("configs/experiment.json")["cost_model"]["delay_weight"])
        if args.windows==64 and not start:
            train_before_shadow(learner,base/"training",worker,candidate,"paired",exp.snapshot)
            if args.arm==DIRECT_ARM or exp.return_only_credit:
                exp.refit_direct(learner,candidate,-1,64)
            exp.snapshot(learner,64)
            native.write(worker/'finished.json',dict(checkpoint_gs=64,stopped=False,kind='completed_pre_timing_prefix',
                         seed=learner.seed,counts=learner.counts(),deployment=learner.d.specification(),
                         **exp.credit_metadata(),
                         scheduler=learner.s.specification() if hasattr(learner.s,'specification') else scheduler_type))
            return
        run(learner,base/"training",worker,candidate,"paired",1,start_cycle=start,staged_timing=True,
            until_gs=args.windows,online_improvements=True,experiment=exp)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scheduler", choices=SCHEDULERS, default=None)
    p.add_argument("--arm",required=True,choices=("native","location",*MATRIX_ARMS))
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--windows",type=int,default=368)
    p.add_argument("--snapshots",type=int,nargs="+",default=None)
    p.add_argument("--continue-from",type=Path)
    p.add_argument("--return-probe-amplitude", type=float, help="Physical return-only training perturbation (default 0.60)")
    p.add_argument("--return-only-credit",action="store_true",default=None,help="Fit random raw-feature score directions with paired physical system returns")
    p.add_argument("--center-initial-scores",action="store_true",help="Remove random stage and node score offsets at initialization only")
    p.add_argument("--initial-active-probability",type=float,help="Initial positive unconstrained-logit probability in the prior-free actor (default 0.5)")
    args=p.parse_args()
    if not valid_budget(args.arm, args.windows, args.scheduler):
        p.error("Use 368 GS plus complete blocks of 16, 64/176 GS for matrix actors, or 176 GS for location/outcome-ranker")
    train(args)
