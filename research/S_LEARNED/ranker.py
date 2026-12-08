"""Action values learned from measured differences between alternative dispatches."""
from contextlib import contextmanager
import hashlib
from pathlib import Path
import struct
from unittest.mock import patch

import numpy as np
import torch
from torch import nn


# Durations are expressed in tenths of a second. Every output coefficient,
# including those on uninteracting inputs, is a learned model parameter.
FEATURE_NAMES = (
    "task_work_over_cpu_capacity", "input_size_times_route_seconds_per_mbit",
    "resident_work_over_capacity", "committed_work_over_capacity", "route_pending_time",
    "resident_job_count", "largest_link_pending_time",
    "next_replica_route_time", "next_high_cpu_replica_route_time",
    "next_middle_cpu_replica_route_time", "next_low_cpu_replica_route_time",
    "second_next_replica_route_time", "own_work", "has_next_stage",
)


def _layout_features(sim, service, index):
    # Distances to the nearest installed replica in each CPU-capacity stratum are
    # observations. No node scores, downstream optimization or decisions are computed.
    current = sim.deployment.tobytes()
    cache = getattr(sim, "_ranker_layout_features", None)
    if cache is None or cache[0] != current:
        cache = (current, {})
        sim._ranker_layout_features = cache
    key = (service, index)
    if key not in cache[1]:
        chain = sim.c.services[service]
        cols = np.zeros((len(sim.cpu), 5), dtype=np.float32)
        if index + 1 < len(chain):
            stage = chain[index + 1]
            size = sim.w.stages[stage, 1]
            caps = sim.w.nodes[:, 0]
            low, high = np.quantile(caps, [1/3, 2/3])
            legal = sim.deployment[stage]
            for col, tier in enumerate((legal, legal & (caps >= high),
                                        legal & (caps >= low) & (caps < high), legal & (caps < low))):
                if tier.any():
                    cols[:, col] = 10. * size * sim.w.path_seconds_per_mbit[:, tier].min(axis=1)
        if index + 2 < len(chain):
            stage = chain[index + 2]
            cols[:, 4] = (10. * sim.w.stages[stage, 1] *
                          sim.w.path_seconds_per_mbit[:, sim.deployment[stage]].min(axis=1))
        cache[1][key] = cols
    return cache[1][key]


def candidate_features(sim, request, obs, mask):
    """Per-node measurements available at dispatch. No future arrivals are used."""
    if obs.shape != (len(mask), 24):
        raise ValueError("Expected the staged simulator's original 24-column observation")
    out = np.empty((len(mask), len(FEATURE_NAMES)), dtype=np.float32)
    out[:, 0] = (obs[:, 8] * 2) / (obs[:, 0] * 20) * 10
    out[:, 1] = 10 * obs[:, 5]
    out[:, 2:5] = 10 * np.expm1(obs[:, 16:19])
    out[:, 5] = obs[:, 1] * 10
    out[:, 6] = 10 * np.expm1(obs[:, 19])
    out[:, 7:12] = _layout_features(sim, request.arrival.service, request.index)
    out[:, 12] = obs[:, 8]
    out[:, 13] = obs[:, 15]
    return out


def request_gumbels(seed, sim, request, n):
    """Common random numbers for one request/stage, independent of dispatch order and host mask."""
    a = request.arrival
    identity = struct.pack("<qqqdqqqq", int(seed), int(getattr(sim.w, "traffic_key", 0)),
                           int(request.id), float(a.time), int(a.user), int(a.access),
                           int(a.service), int(request.index))
    key = int.from_bytes(hashlib.blake2b(identity, digest_size=8, person=b"cold-S-v1").digest(), "little")
    return np.random.default_rng(key).gumbel(size=n).astype(np.float32)


class LearnedRanker(nn.Module):
    """Shared node encoder; a linear term and a nonlinear term are jointly trainable."""
    def __init__(self, seed, *, cold_start=False):
        super().__init__()
        self.seed = int(seed)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed)
            self.linear = nn.Linear(len(FEATURE_NAMES), 1, bias=False)
            self.encoder = nn.Linear(len(FEATURE_NAMES), 24)
            self.output = nn.Linear(24, 1, bias=False)
            if cold_start:
                nn.init.zeros_(self.linear.weight)
                nn.init.zeros_(self.output.weight)
        self.cold_temperature = 0.
        self.cold_sampling = "uniform"
        self._inference = None

    def train(self, mode=True):
        if mode:
            self._inference = None
        return super().train(mode)

    def load_state_dict(self, state_dict, *args, **kwargs):
        self._inference = None
        return super().load_state_dict(state_dict, *args, **kwargs)

    def forward(self, x):
        return (self.linear(x) + self.output(torch.tanh(self.encoder(x)))).squeeze(-1)

    def freeze(self):
        # Small per-event forwards are much cheaper without tensor conversions.
        # Export the actual learned affine matrices; NumPy and Torch use the same map.
        self.eval()
        self._inference = tuple(t.detach().cpu().numpy().copy() for t in (
            self.linear.weight[0], self.encoder.weight.T, self.encoder.bias, self.output.weight[0]))
        return self

    def costs(self, x):
        if self._inference is None:
            self.freeze()
        linear, encoder, bias, output = self._inference
        return x @ linear + np.tanh(x @ encoder + bias) @ output

    def sampled_costs(self, features, noise=None):
        costs = self.costs(features)
        if self.cold_temperature == 0:
            return costs
        if noise is None or noise.shape != costs.shape:
            raise ValueError("Expected one request-keyed random value per legal host")
        if self.cold_sampling == "resident-count":
            # The sixth existing observation is the number of jobs resident on this CPU.
            # Its soft prior has full support and drops out at the end of warm-up.
            noise = noise - np.log1p(features[:,5])
        return costs - self.cold_temperature * noise

    def dispatch_costs(self, sim, request, mask, legal, features):
        noise = (request_gumbels(self.seed, sim, request, len(mask))[legal]
                 if self.cold_temperature else None)
        return self.sampled_costs(features[legal], noise)

    def choose(self, sim, request, obs, mask):
        legal = np.flatnonzero(mask)
        if not len(legal):
            raise ValueError("Scheduling requires at least one deployed replica")
        if len(legal) == 1:
            return int(legal[0])
        features = candidate_features(sim, request, obs, mask)
        costs = self.dispatch_costs(sim, request, mask, legal, features)
        return int(legal[np.argmin(costs)])


def build_policy(seed, model_path=None):
    model = LearnedRanker(seed)
    if model_path is not None:
        saved = torch.load(Path(model_path), map_location="cpu", weights_only=True)
        if (saved["kind"] != "learned_dispatch_v1" or tuple(saved["features"]) != FEATURE_NAMES
                or saved["seed"] != int(seed)):
            raise ValueError("Incompatible scheduling policy, feature schema, or initialization seed")
        model.load_state_dict(saved["state_dict"])
        model.cold_temperature = float(saved.get("cold_temperature", 0.))
        model.cold_sampling = saved.get("cold_sampling", "uniform")
        if model.cold_sampling not in ("uniform", "resident-count"):
            raise ValueError("Unknown cold dispatch sampler")
        if not np.isfinite(model.cold_temperature) or model.cold_temperature < 0:
            raise ValueError("Invalid saved dispatch temperature")
    return model.freeze()


@contextmanager
def policy_context(learner, model):
    from scripts import exp088_run as physics
    current = []

    class Observed(physics.ForkableMeasuredSimulator):
        def ready(self, request, previous=None):
            current.append((self, request))
            try:
                return super().ready(request, previous)
            finally:
                current.pop()

    def scheduler(rng, epsilon=0.):
        if epsilon:
            raise ValueError("Frozen evaluation requires greedy actions")

        def choose(obs, mask):
            sim, request = current[-1]
            learner.s.actions += 1
            return model.choose(sim, request, obs, mask)

        return choose

    # An outcome-trained checkpoint already has its own observation adapter.
    # This external policy builds its features once from the raw simulator columns.
    with (patch.object(physics, "ForkableMeasuredSimulator", Observed),
          patch.object(learner.s, "observe_dispatch", None, create=True),
          patch.object(learner.s, "scheduler", scheduler)):
        yield
