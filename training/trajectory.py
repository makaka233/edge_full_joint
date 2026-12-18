"""Run one cohort of independent environments up to shared decision boundaries."""
from concurrent.futures import as_completed
from dataclasses import asdict, dataclass, field
from time import perf_counter

import numpy as np

from agents.deployment.inference import live_check, sample
from training.environment import Environment, Report


def advance(env, action, scale, horizon):
    prev = env.report()
    start = perf_counter()
    layout = action["decision"]["layout"]
    done = env.step(layout)
    elapsed = perf_counter() - start
    now = env.report()
    if (done != now.done or now.arrived != now.completed + now.pending
            or now.area < prev.area or not prev.time < now.time <= prev.time + 7200
            or (prev.time >= horizon * 7200 and now.arrived != prev.arrived)):
        raise RuntimeError("inconsistent clock or cohort accounting")
    if done:
        if now.time < horizon * 7200 or now.pending or now.age:
            raise RuntimeError("premature settlement")
    else:
        if now.time != prev.time + 7200:
            raise RuntimeError("unexpected decision boundary")
        raw, _ = env.observe()
        actual = raw[6144:6848].reshape(22, 32)
        np.testing.assert_array_equal(actual, layout)
        if env.occupancy and now.time <= horizon * 7200:
            # The newest eight bins cover this entire scored period. This
            # identity also includes outstanding jobs from earlier periods.
            area = raw[7016:7016+8*256].sum()*900
            np.testing.assert_allclose(area, now.area-prev.area, rtol=1e-9, atol=1e-7)
            assert round(raw[:8*256].sum()*900) == now.arrived-prev.arrived
    if env.occupancy:
        action["arrivals"] = now.arrived-prev.arrived
        action["audit"] = env.audit()
    action.update(simulation_s=elapsed, cost=(now.area - prev.area) / scale,
                  report=asdict(now), tail=prev.time >= horizon * 7200)
    return now


def advance_joint(env, action, scale, horizon):
    """Charge the settlement area to the last decision. Never sample a tail action."""
    before = env.report()
    current = advance(env, action, scale, horizon)
    action["boundary_pending"] = current.pending
    while current.time >= horizon * 7200 and not current.done:
        tail = {"decision": action["decision"]}
        current = advance(env, tail, scale, horizon)
        if tail["arrivals"] or not tail["tail"]:
            raise RuntimeError("invalid settlement")
        action.update(cost=(current.area - before.area) / scale, report=asdict(current),
                      audit=tail["audit"], tail_seconds=current.time - horizon*7200,
                      simulation_s=action["simulation_s"] + tail["simulation_s"])
    action["audit"].update(env.breakdown())
    return current


@dataclass
class Lane:
    seed: int
    policy_seed: int
    report: Report = field(default_factory=lambda: Report(0., 0, 0, 0, 0., 0., False))
    steps: list = field(default_factory=list)
    history: list = field(default_factory=list)
    rng_state: dict | None = None
    boundary: tuple | None = None
    snapshot: str | None = None
    frame: np.ndarray | None = None

    def open(self, stack, dll, cfg, folder):
        if self.report.done:
            return None
        extended = cfg.get("ratio_mc", False) or cfg.get("joint", False)
        env = stack.enter_context(Environment(dll, self.seed, cfg["window_periods"],
                                              occupancy=extended))
        if self.snapshot:
            env.restore(folder / self.snapshot)
            obs, n = env.observe()
            raw, valid = self.boundary
            np.testing.assert_allclose(obs, raw, rtol=1e-10, atol=1e-10, equal_nan=True)
            if valid != n or env.report() != self.report:
                raise RuntimeError("restored state differs from recorded boundary")
            if cfg.get("joint"):
                np.testing.assert_array_equal(env.resources(), self.frame)
        elif self.report.time:
            raise RuntimeError("missing physical snapshot")
        return env

    def choose(self, env, model, check, *, frame=None, reference=None):
        rng = np.random.default_rng(self.policy_seed)
        if self.rng_state is not None:
            rng.bit_generator.state = self.rng_state
        remaining = max(0., 1.-self.report.time/(7200*env.periods))
        action = sample(env.observe(), model, rng, check, remaining, frame=frame,
                        reference=reference)
        if env.occupancy:
            action["remaining"] = remaining
        self.rng_state = rng.bit_generator.state
        return action

    def record(self, action, report, scale):
        self.steps.append(action)
        self.report = report
        summary = {k: v for k, v in action.items()
                   if k not in ("observation", "decision", "frame", "global_h")}
        summary["replicas"] = int(action["decision"]["layout"].sum())
        self.history.append(summary)
        area = sum(s["cost"] for s in self.history) * scale
        np.testing.assert_allclose(area, report.area, rtol=1e-12)

    def save(self, env, folder, slot, joint=False):
        self.snapshot = self.boundary = None
        if not self.report.done:
            self.snapshot = f"slot{slot}-seed{self.seed}.state"
            env.save(folder / self.snapshot)
            self.boundary = env.observe()
            if joint:
                self.frame = env.resources()

    def result(self):
        r = self.report
        return dict(seed=self.seed, policy_seed=self.policy_seed, steps=self.history,
                    peak_pending=max((s.get("boundary_pending", s["report"]["pending"])
                                      for s in self.history), default=0),
                    mean_ms=1000 * r.delay / r.arrived if r.done and r.arrived else None,
                    report=asdict(r))


def step_all(pool, lanes, envs, model, check, cfg, reference=None, *, fixed=None):
    jobs = {}
    for lane, env in zip(lanes, envs):
        if lane.report.done:
            continue
        if cfg.get("joint"):
            if lane.report.time >= cfg["window_periods"] * 7200:
                raise RuntimeError("one settlement period exhausted")
            frame = env.resources()
            if fixed is None:
                action = lane.choose(env, model, live_check(check, frame), frame=frame,
                                     reference=reference)
            else:
                layout = fixed(lane.seed, frame)
                live_check(check, frame).validate(layout)
                action = dict(frame=frame, decision=dict(layout=layout))
            if (cfg.get("prefix_ppo") or cfg.get("prefix_a2c") or cfg.get("branch47")
                    or cfg.get("matching48")):
                import hashlib
                action["frame_sha"] = hashlib.sha256(frame.tobytes()).hexdigest()
            run_step = advance_joint
        else:
            action = lane.choose(env, model, check)
            run_step = advance
        job = pool.submit(run_step, env, action, cfg["cost_scale"], cfg["window_periods"])
        jobs[job] = lane, action
    for job in as_completed(jobs):
        lane, action = jobs[job]
        r = job.result()
        lane.record(action, r, cfg["cost_scale"])
        print(f"seed={lane.seed} step={len(lane.history)} pending={r.pending} "
              f"cost={action['cost']:.6f} done={r.done} wall={action['simulation_s']:.2f}", flush=True)
