"""Single-draw deployment from a live boundary. Keep the RNG across decisions."""
from dataclasses import asdict
from time import perf_counter

import numpy as np
import torch

from .feasibility import Feasibility
from .model import AgentD
from .observation import encode
from .policy import decode, path_log_prob


@torch.no_grad()
def sample(observation, model, rng, check):
    if rng is None:
        raise ValueError("deployment requires a policy random stream")
    start = perf_counter()
    scores, value = model(encode(*observation))
    end_network = perf_counter()
    decision = decode(scores.numpy(), check, rng)
    log_prob = path_log_prob(scores, decision).item()
    return dict(observation=observation, decision=asdict(decision), log_prob=log_prob,
                value=value.item(), network_s=end_network - start,
                policy_s=perf_counter() - end_network)


def load_weights(model, path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    for name, value in model.named_buffers():
        if not torch.equal(value, state[name]):
            raise ValueError(f"model / environment mismatch in {name}")
    model.load_state_dict(state)
    model.eval()


class Deployer:
    def __init__(self, catalog, weights, policy_seed):
        self.model = AgentD(catalog)
        load_weights(self.model, weights)
        self.check = Feasibility(catalog.nodes[:, 1:], catalog.stages[:, 6:])
        self.rng = np.random.default_rng(policy_seed)

    def act(self, observation):
        return sample(observation, self.model, self.rng, self.check)["decision"]["layout"]
