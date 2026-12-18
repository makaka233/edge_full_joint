"""Single-draw deployment from a live boundary. Keep the RNG across decisions."""
from dataclasses import asdict
from time import perf_counter

import numpy as np
import torch

from .feasibility import Feasibility
from .model import AgentD
from .joint import JointAgentD
from .observation import encode, resources
from .policy import decode, path_log_prob
from .prefix import PrefixAgentD, draw


@torch.no_grad()
def sample(observation, model, rng, check, remaining=1., *, frame=None, reference=None):
    if rng is None:
        raise ValueError("deployment requires a policy random stream")
    start = perf_counter()
    if isinstance(model, PrefixAgentD):
        order = rng.permutation(32)
        ctx = model.prepare(encode(*observation), resources(frame), order)
        encoded = perf_counter()
        path, lp, error = draw(model, ctx, order, check, rng)
        return dict(observation=observation, decision=path, frame=frame, log_prob=lp,
                    global_h=ctx.global_h.numpy(), replay_error=error,
                    network_s=encoded-start, policy_s=perf_counter()-encoded)
    if frame is None:
        scores, value = model(encode(*observation), remaining)
        feedback = model.feedback_cpu
    else:
        live = resources(frame)
        scores, value = model(encode(*observation), live, remaining, reference)
        feedback = live.feedback_cpu
    end_network = perf_counter()
    decision = decode(scores.numpy(), check, rng, feedback)
    log_prob = path_log_prob(scores, decision, feedback).item()
    action = dict(observation=observation, decision=asdict(decision), log_prob=log_prob,
                  value=None if value is None else value.item(), network_s=end_network - start,
                  policy_s=perf_counter() - end_network)
    if frame is not None:
        action.update(frame=frame, reference=reference)
    return action


def live_check(catalog, frame):
    return Feasibility(resources(frame).nodes[:, 1:].numpy(), catalog.stages[:, 6:])


def load_weights(model, path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    _load_state(model, state)


def _load_state(model, state):
    for name, value in model.named_buffers():
        if name not in state or not torch.equal(value, state[name]):
            raise ValueError(f"model / environment mismatch in {name}")
    model.load_state_dict(state)
    model.eval()


class Deployer:
    def __init__(self, catalog, weights, policy_seed, *, routes=None):
        state = torch.load(weights, map_location="cpu", weights_only=True)
        self.catalog = catalog
        self.rng = np.random.default_rng(policy_seed)
        self.live = routes is not None
        if self.live != ("routes" in state):
            raise ValueError("weight / environment architecture mismatch")
        if self.live:
            if "capacity48" in state and "bilinear" in state:
                from .matching import MatchingActor
                self.model = MatchingActor(catalog, routes)
            elif "capacity47" in state:
                from .branch import BranchAgentD
                self.model = BranchAgentD(catalog, routes)
            elif "match.0.weight" in state:
                rows = state["stage_head.1.weight"].shape == (22, 64)
                self.model = PrefixAgentD(catalog, routes, stage_rows=rows)
            else:
                self.model = JointAgentD(catalog, routes)
        else:
            self.model = AgentD(catalog, feedback="stage_bias" in state, center="mean_logit" in state,
                                occupancy=state["history.0.weight"].shape[1] == 72)
            self.check = Feasibility(catalog.nodes[:, 1:], catalog.stages[:, 6:])
        _load_state(self.model, state)

    def act(self, observation, frame=None):
        if self.live != (frame is not None):
            raise ValueError("deployment requires matching resource inputs")
        check = live_check(self.catalog, frame) if self.live else self.check
        return sample(observation, self.model, self.rng, check, frame=frame)["decision"]["layout"]
