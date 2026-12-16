"""Centralized graph Actor-Critic, optionally with independent stage offsets."""
import torch
from torch import nn

from .observation import Inputs


def layer(inputs, outputs):
    return nn.Sequential(nn.Linear(inputs, outputs), nn.ReLU())


def scaled(values):
    # Scale each static field by its catalog maximum.
    return values / values.amax(0).clamp_min(1e-8)


class DirectedLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.message = layer(66, 32)
        self.update = layer(128, 64)

    def forward(self, h, src, dst, edges):
        def aggregate(sender, receiver):
            msg = self.message(torch.cat((h[sender], edges), dim=1))
            return h.new_zeros((len(h), 32)).index_add_(0, receiver, msg)

        incoming = aggregate(src, dst)
        outgoing = aggregate(dst, src)
        return self.update(torch.cat((h, incoming, outgoing), dim=1))


class AgentD(nn.Module):
    def __init__(self, catalog, *, feedback=False, center=False, occupancy=False):
        super().__init__()
        links = torch.as_tensor(catalog.links, dtype=torch.float32)
        stages = torch.as_tensor(catalog.stages, dtype=torch.float32)
        service = stages[:, 0].long()
        stage_features = torch.cat((nn.functional.one_hot(service, 8), scaled(stages[:, 1:])), dim=1)
        self.register_buffer("stage_features", stage_features)
        self.register_buffer("service", service)
        self.register_buffer("capacity", scaled(torch.as_tensor(catalog.nodes, dtype=torch.float32)))
        self.register_buffer("src", links[:, 0].long())
        self.register_buffer("dst", links[:, 1].long())
        self.register_buffer("bandwidth", scaled(links[:, 2:]))
        self.occupancy = occupancy
        history_size = 72 if occupancy else 48
        self.history = layer(history_size, 16)
        self.node = layer(156, 64)
        self.graph = nn.ModuleList([DirectedLayer(), DirectedLayer()])
        self.stage = layer(15, 16)
        self.actor = nn.Sequential(layer(161, 64), nn.Linear(64, 1))
        self.critic = nn.Sequential(layer(65 if occupancy else 64, 64), nn.Linear(64, 1))
        # Create after the shared layers to preserve the original initialization.
        self.stage_bias = nn.Parameter(torch.zeros(len(stages))) if feedback else None
        cpu = torch.as_tensor(catalog.nodes[:, 0], dtype=torch.float64)
        self.register_buffer("feedback_cpu", cpu / cpu.max() if feedback else None)
        self.mean_logit = None
        if center:
            if not feedback:
                raise ValueError("centered policy requires stage feedback")
            fits = (catalog.stages[:, None, -2:] <= catalog.nodes[:, 1:]).all(-1)
            if not fits.any():
                raise ValueError("no stage fits any host")
            self.register_buffer("fits", torch.as_tensor(fits))
            # The encoded cold start has no history, old placement or load.
            # Initialize from this same network before enabling centering.
            empty = Inputs(torch.zeros(32, 8, history_size), torch.zeros(32, 22),
                           torch.zeros(32, 3), torch.zeros(len(links), 1))
            with torch.no_grad():
                initial, _ = self(empty)
                self.mean_logit = nn.Parameter(initial[self.fits].mean())

    def forward(self, obs: Inputs, remaining=1.):
        p = self.history(obs.history)
        h = self.node(torch.cat((p.flatten(1), self.capacity, obs.old, obs.work), dim=1))
        edges = torch.cat((self.bandwidth, obs.link), dim=1)
        for graph_layer in self.graph:
            h = graph_layer(h, self.src, self.dst, edges)
        global_h = h.mean(0)
        stage = self.stage(self.stage_features)
        pairs = torch.cat((
            h[:, None, :].expand(-1, 22, -1),
            global_h.expand(32, 22, -1),
            stage[None, :, :].expand(32, -1, -1),
            p[:, self.service, :],
            obs.old[:, :, None],
        ), dim=2)
        logits = self.actor(pairs).squeeze(-1).T.contiguous()
        if self.stage_bias is not None:
            logits = logits + self.stage_bias[:, None]
        if self.mean_logit is not None:
            # Center before decoding, independently of the random prefix.
            logits = logits + (self.mean_logit - logits[self.fits].mean())
        critic_input = global_h
        if self.occupancy:
            if not 0 <= remaining <= 1:
                raise ValueError("invalid remaining fraction")
            critic_input = torch.cat((global_h, global_h.new_tensor([remaining])))
        return logits, self.critic(critic_input).squeeze(-1)
