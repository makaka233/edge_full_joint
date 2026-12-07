"""Learn deployment positions from the current joint learner's physical training outcomes."""
from dataclasses import replace
from hashlib import sha256

import numpy as np
import torch

from edge_joint.adaptive_storage import append, random_state, restore_random
from edge_joint.adaptive_training import decode_placement, matrix_hex
from research.DST_ARCHITECTURE_AUDIT.matrix_search import optimize_matrix
from research.DST_ARCHITECTURE_AUDIT.score_projection import placement_quotas
from research.DST_PLACEMENT_LEARNING.experiment import opening, settle_arm
from research.DST_PLACEMENT_LEARNING.model import LocationHead, location_features
from research.DST_PLACEMENT_LEARNING.refit import MeasuredOpening, fit_structured
from scripts.exp115_train import make_case


TRAIN_POPULATION = 20270512
FIRST_INDEX = 61000
HISTORY = 12
CASES_PER_FIT = 4


class OnlineLocation:
    def __init__(self):
        self.head = LocationHead()
        self.fits = 0
        self.history = []

    def attach(self, learner):
        learner.cfg = replace(learner.cfg, location_transform=self.deploy)

    def fingerprint(self):
        return sha256(self.head.weight.detach().cpu().numpy().tobytes()).hexdigest()

    def deploy(self, env, native):
        if self.fits == 0:
            return native
        return self.head.layout(location_features(env, native), native, env.spec, env.capacity)

    def measure(self, learner, candidate, case, period):
        # Prefix and both-window payoffs use the *current* D, S and T.
        env, _, _, _, observation, _ = opening(learner, case, candidate, period)
        with torch.no_grad():
            raw = decode_placement(replace(learner.cfg,location_transform=None),env,
                                   learner.d(env).numpy(),case["decoder"]).matrix
        features = location_features(env,raw)
        actual = self.head.layout(features, raw, env.spec, env.capacity)
        if not np.array_equal(actual, observation["candidate"]):
            raise AssertionError("Head forecast differs from the joint training decoder")
        target, path = optimize_matrix(env, raw)
        halfway = raw.copy()
        for move in path["moves"][:(len(path["moves"])+1)//2]:
            halfway[move["stage"], [move["source"],move["dest"]]] = (False,True)
        quota = placement_quotas(raw, env.capacity)
        arms, labels, reference = {}, {}, None
        extra_windows = period-1  # factual prefix used to construct these layouts
        receipts = []
        for name, layout in (("native",raw),("midpoint",halfway),("endpoint",target),("own",actual)):
            key = matrix_hex(layout)
            labels[name] = key
            if key in arms:
                continue
            if not np.array_equal(placement_quotas(layout, env.capacity), quota):
                raise ValueError("Deployment comparisons must retain each stage's original prices")
            if np.any(layout.T @ env.spec > env.capacity + 1e-8):
                raise ValueError("Physical position arm exceeds host capacity")
            arm = settle_arm(learner, case, candidate, period, layout, matrix_hex(actual))
            if reference is None:
                reference = arm
            elif (any(arm[k]!=reference[k] for k in ("prefix","requests","trace"))
                    or not np.allclose(arm["holding"],reference["holding"],atol=1e-10,rtol=0)
                    or (period==1 and not np.allclose(arm["switching"],reference["switching"],atol=1e-10,rtol=0))):
                raise ValueError("Branches differ in opening, demand or holding price")
            arms[key] = (layout,arm["reward"])
            extra_windows += period-1+2
            receipts.append(arm)
        measured = MeasuredOpening(features, raw, env.spec.copy(), env.capacity.copy(), list(arms.values()))
        return measured, dict(case=case,period=period,labels=labels,measurements=receipts,
                              auxiliary_physical_windows=extra_windows)

    def fit(self, learner, candidate, gs, worker):
        rng, actions = random_state(), learner.s.actions
        before = learner.hashes()
        head_before = self.fingerprint()
        receipts = []
        try:
            for i in range(CASES_PER_FIT):
                case = make_case(TRAIN_POPULATION, "DS", FIRST_INDEX + self.fits * CASES_PER_FIT + i, h=8)
                context, record = self.measure(learner,candidate,case,1+i%2)
                self.history.append(context)
                receipts.append(record)
            self.history = self.history[-HISTORY:]
            report = fit_structured(self.head, self.history)
            self.fits += 1
        finally:
            restore_random(rng)
            learner.s.actions = actions
        if before != learner.hashes():
            raise RuntimeError("Position-only fit changed a base policy")
        if not torch.isfinite(self.head.weight).all():
            raise RuntimeError("Nonfinite deployment position coefficients")
        append(worker/"position_updates.jsonl",[dict(gs=gs,fit=self.fits,head_before=head_before,
               head_after=self.fingerprint(),base_hashes=before,history=len(self.history),report=report,
               auxiliary_physical_windows=sum(r["auxiliary_physical_windows"] for r in receipts),openings=receipts)])
        print("position",gs,self.fits,report["informative_pairs"],flush=True)

    def state(self):
        return dict(fits=self.fits, head=self.head.state_dict(), history=[
            dict(features=c.features,native=c.native,sizes=c.sizes,capacities=c.capacities,arms=c.arms)
            for c in self.history],fingerprint=self.fingerprint())

    def restore(self, state):
        self.head.load_state_dict(state["head"])
        self.fits = state["fits"]
        self.history = [MeasuredOpening(**c) for c in state["history"]]
        if self.fingerprint()!=state["fingerprint"] or len(self.history)>HISTORY:
            raise ValueError("Invalid saved deployment position state")
