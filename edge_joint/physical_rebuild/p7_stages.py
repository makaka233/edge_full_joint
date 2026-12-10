"""P7: bounded, physical-event S replay for exact continuous 7200s simulation.

The parent P4 engine still has collect=False: this observer does not invoke
legacy finite-episode replay or truncate requests at a macro boundary. A
stage's experience is emitted only when its real next stage, completion or
deadline has physically happened. A uniform reservoir prevents request count
from becoming RAM growth during the 7200s interval.
"""
from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
import math

import numpy as np

from edge_d._engine.edge_rl.physics import STransition
from .p4_streaming import StreamingFastPeriodSimulator


@dataclass(frozen=True)
class SamplingReceipt:
    observed: int
    selected: int
    terminal: int
    timed_out: int
    first_dispatches: int
    last_digest: str


class StageTransitionReservoir:
    """Uniform sample without replacement from ALL settled stage transitions.

    Nothing samples by reward sign, episode success or deployed-node count.
    Policy version and dispatch clock remain those at the original decision.
    """
    def __init__(self, capacity=4096, seed=0):
        if not isinstance(capacity, int) or capacity <= 0:
            raise ValueError("Positive integer stage reservoir capacity required")
        self.capacity = capacity
        self.rng = np.random.default_rng(seed)
        self.entries = []
        self.count = self.terminal = self.timed_out = 0
        self.digest = sha256()

    def offer(self, transition, *, timed_out=False):
        if not isinstance(transition, STransition):
            raise TypeError("Only actual stage transitions can enter P7")
        if not math.isfinite(float(transition.reward)):
            raise ValueError("Nonfinite stage reward")
        if transition.truncated or (timed_out and not transition.terminated):
            raise ValueError("Do not truncate a live stage at a macro boundary")
        if transition.action < 0 or not transition.mask[transition.action]:
            raise ValueError("Stage replay has an illegal action")
        self.count += 1
        self.terminal += int(transition.terminated)
        self.timed_out += int(timed_out)
        self.digest.update(
            f"{transition.request_id}:{transition.stage_index}:{transition.collection_step}:"
            f"{transition.action}:{float(transition.reward):.12g}:"
            f"{int(transition.terminated)}:{int(timed_out)}\n".encode())
        if len(self.entries) < self.capacity:
            self.entries.append(transition)
        else:
            i = int(self.rng.integers(self.count))
            if i < self.capacity:
                self.entries[i] = transition

    def drain(self):
        receipt = SamplingReceipt(
            observed=self.count, selected=len(self.entries), terminal=self.terminal,
            timed_out=self.timed_out, first_dispatches=0,
            last_digest=self.digest.hexdigest())
        chosen = self.entries
        self.entries = []
        self.count = self.terminal = self.timed_out = 0
        self.digest = sha256()
        return chosen, receipt


class OnlineStageStreamingSimulator(StreamingFastPeriodSimulator):
    """P4's exact simulator with opt-in physical stage completion observation.

    On-policy decision identity is captured at dispatch, even when the next
    stage/timeout occurs AFTER a D/S parameter update at a 7200s boundary.
    """
    def __init__(self, *args, stage_capacity=4096, stage_seed=0, **kwargs):
        self.stage_reservoir = StageTransitionReservoir(stage_capacity,stage_seed)
        self._stage_versions = {}
        self._timeout_recording = set()
        self.total_stages_observed = 0
        super().__init__(*args, **kwargs)
        if self.collect or self.system_credit:
            raise RuntimeError("P7 uses exact external stage replay, not legacy S collection")

    def ready(self, request, previous=None):
        if getattr(request, "lifecycle_status", "ACTIVE") != "ACTIVE":
            return
        # The original engine invokes self.record(previous) BEFORE it assigns
        # the following stage's new pending decision.
        super().ready(request, previous)
        pending = request.pending
        if pending is None:
            raise RuntimeError("Live stage ready has no dispatch decision")
        key = (request.id, pending[4])
        if key in self._stage_versions:
            raise RuntimeError("Duplicate live stage decision")
        self._stage_versions[key] = (int(self.version), int(self.collection_step))

    def cancel_request(self, request_id):
        """Mark the actual pending stage timeout BEFORE the parent calls record()."""
        request = self.requests[int(request_id)]
        if getattr(request, "lifecycle_status", "ACTIVE") != "ACTIVE":
            return super().cancel_request(request_id)
        if request.pending is not None:
            self._timeout_recording.add(int(request_id))
        try:
            return super().cancel_request(request_id)
        finally:
            self._timeout_recording.discard(int(request_id))

    def record(self, request, pending, next_obs, next_mask, terminated):
        if self.collect:
            raise RuntimeError("Do not enable legacy P4 collection in P7")
        obs, mask, action, ready, stage_index = pending
        key = (request.id, stage_index)
        if key not in self._stage_versions:
            raise RuntimeError("A stage finished without its original dispatch identity")
        version, dispatch_clock = self._stage_versions[key]
        duration = float(self.now - ready)
        if duration < -1e-9:
            raise RuntimeError("Physical stage finished before dispatch")
        cost = (float(request.stage_credit) if self.resource_credit
                else max(0.0, duration))
        is_timeout = int(request.id) in self._timeout_recording
        if is_timeout:
            if not terminated:
                raise RuntimeError("Request timeout must terminate its stage")
            cost += float(self.c.censor_penalty_seconds)
        scale = float(self.c.latency_ref_seconds)
        if not math.isfinite(cost) or scale <= 0:
            raise ValueError("Invalid physical stage credit scale")
        item = STransition(
            obs=np.asarray(obs, dtype=np.float32).copy(),
            mask=np.asarray(mask, dtype=np.bool_).copy(),
            action=int(action), reward=-cost/scale,
            next_obs=np.asarray(next_obs, dtype=np.float32).copy(),
            next_mask=np.asarray(next_mask, dtype=np.bool_).copy(),
            terminated=bool(terminated), truncated=False, version=version,
            collection_step=dispatch_clock, request_id=int(request.id),
            stage_index=int(stage_index), window_index=0)
        self.stage_reservoir.offer(item, timed_out=is_timeout)
        self.total_stages_observed += 1
        del self._stage_versions[key]

    def drain_stage_samples(self):
        """Call after a fully committed P4 macro; no physical state is reset."""
        selected, summary = self.stage_reservoir.drain()
        return selected, dict(observed=summary.observed,
            selected=summary.selected, terminal=summary.terminal,
            timed_out=summary.timed_out, hash=summary.last_digest,
            pending_decisions=len(self._stage_versions),
            total_observed=self.total_stages_observed)

    def assert_stage_openings(self):
        live = {(r.id,r.pending[4]) for r in self.requests
                if getattr(r,"lifecycle_status","ACTIVE") == "ACTIVE"
                and r.pending is not None}
        if live != set(self._stage_versions):
            raise AssertionError("Cross-period stage dispatch versions are missing or stale")
        return len(live)
