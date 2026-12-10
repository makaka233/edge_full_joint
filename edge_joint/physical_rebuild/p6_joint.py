"""P6 experimental D/S/T policy execution on the P4 exact 7200-second queue.

Frozen P4 execution is the default. P7/P8 training is explicitly opt-in and
may use only physically settled, arrival-owned rewards.
No synthetic 8-window restarts, false terminations, or 24-second estimates.
"""
from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
import json
import math

import numpy as np
import torch


def matrix_identity(matrix):
    return sha256(np.asarray(matrix, dtype=np.bool_).tobytes()).hexdigest()


@dataclass(frozen=True)
class PeriodDecision:
    period: int
    action: str
    proposal_sha256: str
    old_layout_sha256: str
    policy_identity: str
    observation: tuple | None = None


class SettledPhysicalCredit:
    """Exactly-once physical rewards match the executed action, NOT a rejected D proposal."""
    def __init__(self):
        self.pending = {}
        self.released = set()
        self.next_period = 0

    def admit(self, decision: PeriodDecision):
        if (decision.period != self.next_period or decision.period in self.pending
                or decision.period in self.released):
            raise ValueError("Physical decision missing, duplicate or out of order")
        if decision.action not in ("BOOTSTRAP", "KEEP", "REDEPLOY"):
            raise ValueError("Unsupported action")
        self.pending[decision.period] = decision
        self.next_period += 1

    def settle(self, rewards):
        receipts = []
        for row in rewards:
            p = int(row["period"])
            if p in self.released or p not in self.pending:
                raise RuntimeError("Duplicate or unregistered physical reward")
            if row.get("score_type") not in ("FULL_PHYSICAL_ARRIVAL_PERIOD",
                                            "FULL_PHYSICAL_STREAMED_ARRIVAL_PERIOD"):
                raise ValueError("Synthetic, partial or sampled macro reward is forbidden")
            d = self.pending[p]
            if (row["decision"] != d.action or
                    row["decision_identity"] != d.policy_identity):
                raise RuntimeError("Physical action or policy provenance mismatch")
            value = float(row["reward_raw"])
            if not math.isfinite(value):
                raise ValueError("Nonfinite physical reward")
            receipts.append(dict(period=p, action=d.action,
                proposal_sha256=d.proposal_sha256, old_layout_sha256=d.old_layout_sha256,
                policy_identity=d.policy_identity, observation=d.observation,
                reward_raw=value, score_type=row["score_type"],
                released_at_physical_seconds=float(row["released_at_physical_seconds"]),
                requests=int(row["requests"]), timed_out=int(row["timed_out"]),
                holding_cost=float(row["holding_cost"]), switch_cost=float(row["switch_cost"])))
        if len({r["period"] for r in receipts}) != len(receipts):
            raise RuntimeError("Repeated reward in one physical settlement")
        for receipt in receipts:
            p = receipt["period"]
            self.pending.pop(p)
            self.released.add(p)
        return receipts


def native_t_observation(runner, candidate, *, previous, anchor, changed, executed):
    """Build original 74-coordinate T state from live P4 resources and scored ledger.

    Retired request objects are never resurrected. Last-period statistics come
    from P4's physical accountant, not the old 24s request list.
    """
    from scripts.exp084_run import features, slog
    from scripts.exp085_run import compact
    sim, env = runner.sim, runner.sim.env
    sim.refresh_pressure()
    if getattr(sim, "cpu_requests", None) is None:
        raise RuntimeError("Need tracked CPU-stage resources at the physical decision")
    p = runner.period + 1
    x, _audit = features(env, sim, env.w.node_demand(), candidate,
                         dict(previous=previous, anchor=anchor,
                              changed=changed, executed=executed), p)
    stats = [0., 0., 0.]
    if runner.period:
        last = runner.scores.periods.get(runner.period - 1)
        if last is None:
            raise RuntimeError("Missing previous real physical cohort")
        stats = [last.requests, last.requests-last.completed-last.timed_out,
                 last.completed_delay_sum_seconds]
    phase = float(getattr(env.w, "macro_time", sim.now)) / 86400. * (2*np.pi)
    # Historical T input is 53 observed features + 20 lifecycle features
    # + ONE 168-period remaining-horizon coordinate = 74 in total.
    # T's 168-period learning horizon rolls over; the P4 physical queue does not.
    elapsed = runner.period % 168
    remaining = (168. - elapsed) / 167.
    if runner.period and elapsed == 0:
        remaining = 1.0
    obs = np.r_[compact(x), np.sin(phase), np.cos(phase), slog(stats),
                env.w.user_plan.summary(env.w.plan_period),
                remaining].astype(np.float32)
    if obs.shape != (74,) or not np.isfinite(obs).all():
        raise ValueError("T requires 74 finite live-state features")
    return obs


class ContinuousJointPhysicalRollout:
    """Execute complete D, native S, and native T against ONE continuous P4 sim.

    Frozen by default. Optional P7/P8 gradients use exactly this physical queue.
    """
    def __init__(self, runner, learners, *, t_observation=None):
        if runner.period != 0:
            raise ValueError("Start from the real initial boundary")
        if runner.sim.collect or runner.sim.system_credit:
            raise RuntimeError("Cannot silently run legacy finite S replay in P4")
        if getattr(runner.sim, "cpu_requests", None) is None:
            raise RuntimeError("P4 must enable live placement resource tracking")
        self.runner, self.learners = runner, learners
        self.t_observation = t_observation or native_t_observation
        self.ledger = SettledPhysicalCredit()
        self.previous = self.anchor = None
        self.changed = self.executed = 1
        self.training_updates = 0
        self.s_learning = None
        self.dt_learning = None

    def enable_native_s_training(self, *, seed, capacity=32768,
                                 updates_per_macro=1, samples_per_update=64,
                                 min_experience=64):
        """Opt in to real stage-only S learning, after physical P7 construction."""
        from .p7_s_learning import OnlineSUpdate
        if self.s_learning is not None:
            raise RuntimeError("S training can only be attached once")
        if not hasattr(self.runner.sim, "drain_stage_samples"):
            raise RuntimeError("S online learning requires a P7 stage-streaming simulator")
        self.s_learning=OnlineSUpdate(
            self.learners.s, seed=seed, capacity=capacity,
            updates_per_macro=updates_per_macro,
            samples_per_update=samples_per_update,
            min_experience=min_experience)
        return self.s_learning

    def enable_native_dt_training(self, *, seed, **kwargs):
        from .p8_learning import OnlineDTCredit
        if self.dt_learning is not None:
            raise RuntimeError('D/T training can only be attached once')
        self.dt_learning = OnlineDTCredit(self.learners, seed=seed, **kwargs)
        return self.dt_learning

    @torch.no_grad()
    def proposal(self, period):
        from edge_d.world import stable_seed
        from edge_joint.adaptive_training import decode_placement
        sim, L = self.runner.sim, self.learners
        sim.refresh_pressure()
        sim.env.old = sim.deployment.copy()
        key = stable_seed("P6-full7200-D", L.seed, period)
        if self.dt_learning is not None:
            matrix = self.dt_learning.propose(sim.env, period, decode_key=key)
        else:
            scores = L.d(sim.env).detach().cpu().numpy()
            matrix = decode_placement(L.cfg, sim.env, scores, key).matrix
        matrix = np.asarray(matrix, dtype=bool)
        if (matrix.shape != sim.deployment.shape or not matrix.any(axis=1).all()
                or np.any(matrix.T @ sim.env.spec > sim.env.capacity + 1e-8)):
            raise ValueError("D proposed an illegal full matrix")
        return matrix

    @torch.no_grad()
    def run_period(self, arrivals, *, expected_tape_sha256, epsilon_t=None,
                   epsilon_s=None, on_settled=None):
        from edge_d.world import stable_seed
        runner, L = self.runner, self.learners
        sim, p = runner.sim, runner.period
        if self.ledger.next_period != p:
            raise RuntimeError("Policy and physical clocks diverged")
        if not expected_tape_sha256:
            raise ValueError("Certified complete external arrival digest required")
        sim.env.old = sim.deployment.copy()
        opening_demand = sim.env.w.node_demand().copy()
        old_sha = matrix_identity(sim.deployment)
        # The D bootstrap proposal is already installed at simulator construction.
        # Recomputing it with a different pre-install observation is invalid.
        candidate = sim.deployment.copy() if p == 0 else self.proposal(p)
        obs = None
        if p == 0:
            action = "BOOTSTRAP"
            self.anchor = opening_demand.copy()
        else:
            obs = self.t_observation(runner, candidate, previous=self.previous,
                       anchor=self.anchor, changed=self.changed, executed=self.executed)
            if len(obs) != 74 or not np.isfinite(obs).all():
                raise ValueError("T observation is not finite 74-dimensional")
            teps = (self.dt_learning.t_exploration(p) if epsilon_t is None
                    and self.dt_learning is not None else
                    0. if epsilon_t is None else float(epsilon_t))
            if not 0. <= teps <= 1.:
                raise ValueError('T epsilon outside [0,1]')
            move = int(L.t.act(list(obs), teps)[0])
            if move not in (0, 1):
                raise ValueError("T must select KEEP or REDEPLOY")
            action = "REDEPLOY" if move else "KEEP"
        rng = np.random.default_rng(stable_seed("P6-full7200-S", L.seed, p))
        seps = (max(.05, .25-.20*min(1.,p/5040.)) if epsilon_s is None
                and self.s_learning is not None else
                0. if epsilon_s is None else float(epsilon_s))
        if not 0. <= seps <= 1.:
            raise ValueError('S epsilon outside [0,1]')
        sim.scheduler = L.s.scheduler(rng, seps)
        sim.scheduler_observation = getattr(L.s, "observe_dispatch", None)
        sim.version = int(L.s.version)
        # Cross-period stages keep the S version at the actual dispatch.
        sim.collection_step = p
        sim.window_index = p
        proposal_sha = matrix_identity(candidate)
        if self.dt_learning is not None and p:
            self.dt_learning.observe_decision(p, action, obs, proposal_sha, old_sha)
        identity = sha256(json.dumps(dict(period=p, seed=L.seed, hashes=L.hashes(),
                    proposal=proposal_sha, action=action), sort_keys=True).encode()).hexdigest()
        decision = PeriodDecision(p, action, proposal_sha, old_sha, identity,
                                  None if obs is None else tuple(map(float, obs)))
        result = runner.step_macro(arrivals, action=action,
                       candidate=candidate if action == "REDEPLOY" else None,
                       decision_identity=identity, tape_complete=True,
                       expected_tape_sha256=expected_tape_sha256, advance_demand=True)
        if result["meta"]["period"] != p or result["meta"]["action"] != action:
            raise RuntimeError("The physical engine executed a different decision")
        if abs(sim.now - (p+1)*runner.macro_seconds) > 1e-6:
            raise RuntimeError("Physical clock reset or skipped")
        self.ledger.admit(decision)
        credits = self.ledger.settle(result["released_rewards"])
        if self.dt_learning is not None:
            self.dt_learning.settle(credits)
        if on_settled is not None:
            for row in credits:
                on_settled(row)
        # The engine has already advanced demand: preserve the PRE-decision
        # demand for T's next drift calculation.
        if action == "REDEPLOY":
            self.executed = p+1
            if matrix_identity(sim.deployment) != old_sha:
                self.changed = p+1
                self.anchor = opening_demand.copy()
        self.previous = opening_demand.copy()
        s_learning_report = None
        if self.s_learning is not None:
            # run_period has no_grad for physical decisions; optimizers MUST
            # explicitly rebuild a gradient tape for actual sampled transitions.
            with torch.enable_grad():
                s_learning_report = self.s_learning.advance(sim, p)
            self.training_updates += s_learning_report["S_optimizer_steps"]
        dt_report = None
        if self.dt_learning is not None:
            with torch.enable_grad():
                dt_report = self.dt_learning.finish_period(p)
            self.training_updates += int(dt_report["T_update"] is not None)
            self.training_updates += sum("loss" in x for x in dt_report["D_updates"])
        return dict(physical=dict(period=p, physical_start=p*runner.macro_seconds,
                         physical_end=sim.now, physical_trajectory_id=f"P6:{L.seed}",
                         action=action, proposal_sha256=proposal_sha,
                         active_layout_sha256=matrix_identity(sim.deployment),
                         external_tape_sha256=result["meta"]["tape_sha256"],
                         pending_reward_periods=sorted(self.ledger.pending),
                         training_updates=self.training_updates,
                         exact_physical=True), settled_credits=credits,
                    s_learning=s_learning_report, dt_learning=dt_report)


def build_p4_joint_rollout(learners, env, *, archive_root, timeout_seconds,
                           collect_stage_samples=False, stage_capacity=4096):
    """Install D's own legal matrix, then retain one real P4 simulator."""
    from edge_d.world import stable_seed
    from edge_joint.adaptive_training import decode_placement
    from edge_joint.adaptive_physics import switch_cost
    from .p4_streaming import StreamingFastPeriodSimulator
    from .p4_runner import BoundedMacroRunner
    from .p7_stages import OnlineStageStreamingSimulator
    if abs(float(env.w.c.period_seconds) - 7200.) > 1e-6:
        raise ValueError("Expected a real 7200-second environment")
    with torch.no_grad():
        scores = learners.d(env).detach().cpu().numpy()
    layout = decode_placement(learners.cfg, env, scores,
                stable_seed("P6-full7200-D", learners.seed, 0)).matrix
    rng = np.random.default_rng(stable_seed("P6-full7200-S", learners.seed, 0))
    if collect_stage_samples and not hasattr(learners.s, "team_q"):
        raise ValueError("P7 replay currently supports native masked-DDQN S only")
    sim_type = OnlineStageStreamingSimulator if collect_stage_samples else StreamingFastPeriodSimulator
    stage_options = (dict(stage_capacity=stage_capacity,
                          stage_seed=stable_seed("P7-stage-sample",learners.seed))
                     if collect_stage_samples else {})
    sim = sim_type(env, layout, learners.s.scheduler(rng, 0.),
                 1, int(learners.s.version), False,
                 request_timeout_seconds=timeout_seconds, observe_placement=True,
                 **stage_options)
    sim.scheduler_observation = getattr(learners.s, "observe_dispatch", None)
    cost = switch_cost(env, np.zeros_like(layout, dtype=bool), layout)
    runner = BoundedMacroRunner(sim, archive_root=archive_root,
           scheduler_identity="P6-frozen-S", environment_identity="P6-full7200-DST",
           initial_install_cost=cost)
    return ContinuousJointPhysicalRollout(runner, learners)
