"""P6 exact macro attribution and continuous same-simulator contract."""
from types import SimpleNamespace

import numpy as np
import pytest

from edge_joint.physical_rebuild.p6_joint import (
    ContinuousJointPhysicalRollout, PeriodDecision, SettledPhysicalCredit,
    matrix_identity,
)


def reward(p, action, identity):
    return dict(period=p, decision=action, decision_identity=identity,
                score_type="FULL_PHYSICAL_STREAMED_ARRIVAL_PERIOD",
                reward_raw=-2.0, released_at_physical_seconds=7200.*(p+2),
                requests=11, timed_out=1, holding_cost=.2, switch_cost=0.)


def test_physical_reward_belongs_to_arrival_period_not_current_T_action():
    book = SettledPhysicalCredit()
    book.admit(PeriodDecision(0, "BOOTSTRAP", "d0", "old", "id0"))
    book.admit(PeriodDecision(1, "KEEP", "d1", "old", "id1"))
    assert book.settle([]) == []
    r = book.settle([reward(0, "BOOTSTRAP", "id0")])
    assert (r[0]["period"], r[0]["action"]) == (0, "BOOTSTRAP")
    with pytest.raises(RuntimeError, match="Duplicate"):
        book.settle([reward(0, "BOOTSTRAP", "id0")])
    r = book.settle([reward(1, "KEEP", "id1")])
    assert r[0]["action"] == "KEEP" and r[0]["proposal_sha256"] == "d1"
    assert not book.pending


def test_reward_batch_atomicity_and_provenance_rejection():
    book = SettledPhysicalCredit()
    book.admit(PeriodDecision(0, "KEEP", "d0", "o0", "id0"))
    book.admit(PeriodDecision(1, "REDEPLOY", "d1", "o1", "id1"))
    bad = reward(1, "REDEPLOY", "id1")
    bad["score_type"] = "24s_estimate"
    with pytest.raises(ValueError, match="Synthetic"):
        book.settle([reward(0, "KEEP", "id0"), bad])
    assert set(book.pending) == {0, 1} and not book.released
    with pytest.raises(RuntimeError, match="provenance"):
        book.settle([reward(1, "REDEPLOY", "wrong_identity")])
    assert len(book.settle([reward(1, "REDEPLOY", "id1"),
                            reward(0, "KEEP", "id0")])) == 2


class DummyDemand:
    def __init__(self):
        self.period = 0

    def node_demand(self):
        return np.full((2, 1), float(self.period + 1))

    def advance(self):
        self.period += 1


class DummyRunner:
    def __init__(self):
        self.period = 0
        self.macro_seconds = 7200.
        self.sim = SimpleNamespace(collect=False, system_credit=False,
            cpu_requests=set(), now=0.,
            deployment=np.array([[True, False], [False, True]]),
            env=SimpleNamespace(w=DummyDemand()))
        self.executed = {}

    def step_macro(self, arrivals, *, action, candidate, decision_identity,
                   tape_complete, expected_tape_sha256, advance_demand):
        assert tape_complete and advance_demand
        assert expected_tape_sha256 == "verified"
        p = self.period
        self.executed[p] = (action, decision_identity)
        if candidate is not None:
            self.sim.deployment = candidate.copy()
        self.sim.now += self.macro_seconds
        self.sim.env.w.advance()
        self.period += 1
        released = []
        if p > 0:
            previous_action, identity = self.executed[p-1]
            released.append(reward(p-1, previous_action, identity))
        return dict(meta=dict(period=p, action=action, tape_sha256="verified"),
                    released_rewards=released)


class DummyScheduler:
    version = 2

    def scheduler(self, rng, epsilon):
        return lambda obs, mask: 0


class DummyT:
    def __init__(self):
        self.n = 0

    def act(self, obs, eps):
        self.n += 1
        return (1 if self.n == 1 else 0, [0., 1.], None)


def test_three_macro_steps_share_one_physical_queue(monkeypatch):
    runner = DummyRunner()
    learner = SimpleNamespace(seed=21, s=DummyScheduler(), t=DummyT(),
                              hashes=lambda: dict(D="d", S_online="s", T="t"))
    bridge = ContinuousJointPhysicalRollout(runner, learner,
        t_observation=lambda *args, **kw: np.zeros(74, dtype=np.float32))
    new = np.array([[False, True], [True, False]])
    monkeypatch.setattr(bridge, "proposal", lambda p: new.copy())
    completed = []
    steps = [bridge.run_period([], expected_tape_sha256="verified",
                              on_settled=completed.append) for _ in range(3)]
    assert [s["physical"]["physical_end"] for s in steps] == [7200, 14400, 21600]
    assert [s["physical"]["action"] for s in steps] == ["BOOTSTRAP", "REDEPLOY", "KEEP"]
    assert [c["period"] for c in completed] == [0, 1]
    assert steps[-1]["physical"]["pending_reward_periods"] == [2]
    assert len({s["physical"]["physical_trajectory_id"] for s in steps}) == 1
    assert steps[1]["physical"]["active_layout_sha256"] == matrix_identity(new)
    assert bridge.training_updates == 0
    assert bridge.previous.tolist() == [[3.], [3.]]
    assert bridge.anchor.tolist() == [[2.], [2.]]


def test_refuse_legacy_collection_and_unverified_arrivals():
    runner = DummyRunner()
    learner = SimpleNamespace(seed=21, s=DummyScheduler(), t=DummyT(),
                              hashes=lambda: {})
    runner.sim.collect = True
    with pytest.raises(RuntimeError, match="legacy"):
        ContinuousJointPhysicalRollout(runner, learner)
    runner.sim.collect = False
    bridge = ContinuousJointPhysicalRollout(runner, learner)
    with pytest.raises(ValueError, match="Certified"):
        bridge.run_period([], expected_tape_sha256="")
    assert runner.period == 0 and bridge.ledger.next_period == 0
