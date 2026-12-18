"""REBUILD47. Single-draw placement. Prediction heads are training-only."""
import torch
from torch import nn

from .model import layer
from .prefix import END, PrefixAgentD


def scalar(inputs):
    head = nn.Sequential(layer(inputs, 64), nn.Linear(64, 1))
    nn.init.zeros_(head[-1].weight)
    nn.init.zeros_(head[-1].bias)
    return head


def joint_log_probs(priority, match, mask):
    """END has unit mass. Normalize the prior only over feasible additions."""
    allowed = mask[:, :END]
    # END-only rows must not evaluate log_softmax on a vector of minus infinity.
    prior = priority.expand_as(match).double()
    prior = prior.masked_fill(~allowed & allowed.any(1, keepdim=True), -torch.inf)
    logits = prior.log_softmax(1) + match.double()
    logits = torch.cat((logits, logits.new_zeros(len(mask), 1)), dim=1)
    return logits.masked_fill(~mask, -torch.inf).log_softmax(1)


class BranchAgentD(PrefixAgentD):
    def __init__(self, catalog, routes):
        super().__init__(catalog, routes, branch=True)
        self.register_buffer("capacity47", torch.tensor([40., 640.]))
        self.beta = nn.Parameter(torch.zeros(END))
        self.demand = scalar(64)
        self.placement = scalar(160)
        self.adjustment = scalar(230)

    def node_scale(self):
        return torch.cat((self.nodes_base[:, 0].amax().view(1), self.capacity47))

    def prepare(self, obs, frame, order):
        ctx = super().prepare(obs, frame, order)
        z = ctx.fixed[0, :, :32]
        costs = self.stages_base[:, 6:]
        eligible = (frame.nodes[:, None, 1:] >= costs).all(2).float()
        count = eligible.sum(0)

        def mean(x):
            return (x * eligible[..., None]).sum(0) / count[:, None]

        center = mean(ctx.joint)
        diff = ctx.joint - center
        priority = self.beta + self.demand(torch.cat((z, center), 1)).flatten()
        features = torch.cat((z.expand(32, -1, -1), ctx.hosts[:, None].expand(-1, END, -1),
                              ctx.joint, diff), 2)
        m = self.placement(features)
        return ctx._replace(priority=priority, location_score=(m - mean(m)).squeeze(-1),
                            relative=torch.cat((z.expand(32, -1, -1), diff), 2))

    def distribution(self, ctx, j, mask, u, c):
        inputs = torch.cat((u, c[:, None].expand(-1, END, -1), ctx.relative[j]), 2)
        e = 1.246601247 + ctx.location_score[j] + self.adjustment(inputs).squeeze(-1)
        return joint_log_probs(ctx.priority, e, mask)

    def readout(self, ctx, j, selected, mask):
        u, c = self.prefix_features(ctx, j, selected, mask)
        return self.distribution(ctx, j, mask, u, c)


class BranchPredictor(nn.Module):
    """Only pre-action features. No actor gradient through either readout."""
    def __init__(self):
        super().__init__()
        self.add = scalar(320)
        self.stop = scalar(288)

    def forward(self, u, c, global_h, mask, rho, horizon, remaining):
        side = c.new_tensor([rho, horizon / 4, remaining])
        shared = torch.cat((c.detach(), global_h.detach().expand(len(c), -1),
                            mask.float(), side.expand(len(c), -1)), 1)
        terms = torch.cat((u.detach(), shared[:, None].expand(-1, END, -1)), 2)
        return torch.cat((self.add(terms).squeeze(-1), self.stop(shared)), 1).double()
