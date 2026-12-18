"""One stochastic, feasible path through a graph of stage placements (REBUILD35)."""
from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .joint import GraphEncoder
from .model import layer

END = 22


def branches(check, room, future, missing, covered, column):
    """If END is viable every local fit is viable. Otherwise prove each addition."""
    stop = check.suffix(future, tuple(missing))
    legal = np.zeros(len(check.needs) + 1, dtype=bool)
    legal[-1] = stop
    for i, (ram, disk) in enumerate(check.needs):
        if column[i] or ram > room[0] or disk > room[1]:
            continue
        if stop:
            legal[i] = True
        else:
            left = missing.copy()
            if not covered[i]:
                left[check.kind[i]] -= 1
            residual = (room[0] - ram, room[1] - disk)
            legal[i] = check.suffix(tuple(sorted((*future, residual))), tuple(left))
    if not legal.any():
        raise RuntimeError("no legal continuation")
    return legal


def log_distribution(add, stage, mask):
    """Rows are paths' internal decisions. END-only rows have no stage softmax."""
    valid, stop = mask[:, :END], mask[:, END]
    any_add = valid.any(1)
    free = any_add & stop
    a = add.double()
    # Provide finite dummy inputs only on rows discarded by the final mask.
    scores = stage.double().masked_fill(~valid & any_add[:, None], -torch.inf)
    lp = scores.log_softmax(1) + (F.logsigmoid(a) * free)[:, None]
    end_lp = F.logsigmoid(-a) * free
    return torch.cat((lp, end_lp[:, None]), 1).masked_fill(~mask, -torch.inf)


class Context(NamedTuple):
    # Indexed by current host j, stage i, and (for messages) other host v.
    fixed: torch.Tensor
    hosts: torch.Tensor
    joint: torch.Tensor
    room: torch.Tensor
    messages: torch.Tensor
    sources: torch.Tensor
    progress: torch.Tensor
    global_h: torch.Tensor
    # Optional REBUILD47 features computed once per external decision.
    priority: torch.Tensor | None = None
    location_score: torch.Tensor | None = None
    relative: torch.Tensor | None = None


class StageRows(nn.Module):
    """One row per stage, shared over hosts. Input [..., stage, feature]."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(22, 64))
        self.register_parameter("bias", None)

    def forward(self, z):
        return (z * self.weight).sum(-1, keepdim=True)


class PrefixAgentD(GraphEncoder):
    def __init__(self, catalog, routes, *, stage_rows=False, branch=False):
        super().__init__(catalog, routes)
        self.first = layer(16 + 3, 16)
        self.location = layer(32 + 3, 16)
        self.incoming = layer(32 + 3, 16)
        self.outgoing = layer(32 + 3, 16)
        self.alternative = layer(32 + 3, 16)
        # z, h, g, demand path, future hosts and count, RAM/SSD requirement
        fixed = 32 + 64 + 32 + 16 + 16 + 1 + 2
        # Three selected-host messages and counts, residual, covered/selected/legal
        self.match = layer(fixed + 3 * 17 + 2 + 3, 32)
        context = 64 + 2 + 1 + 32 + 32 + 3
        self.branch = branch
        if branch:
            return  # BranchAgentD owns its readouts and separate training predictor.
        self.continue_head = nn.Sequential(layer(context, 64), nn.Linear(64, 1))
        self.stage_rows = stage_rows
        self.stage_head = nn.Sequential(layer(32 + context, 64),
                                        StageRows() if stage_rows else nn.Linear(64, 1))
        self.critic = nn.Sequential(layer(130, 64), nn.Linear(64, 1))
        for head in (self.continue_head, self.stage_head, self.critic):
            nn.init.zeros_(head[-1].weight)
            if head[-1].bias is not None:
                nn.init.zeros_(head[-1].bias)
        nn.init.constant_(self.continue_head[-1].bias, 1.246601247)

    def prepare(self, obs, frame, order):
        h, z, g, fits, global_h, hist, backlog, stages = self.graph_features(obs, frame)
        rank = torch.as_tensor(order).long().argsort()
        nodes = frame.nodes.float() / self.node_scale()
        future = (rank[:, None] < rank[None, :])[:, None, :] & fits[None]
        options = self.alternative(torch.cat((g, nodes.expand(22, -1, -1)), 2))
        later = torch.einsum("jiv,ivd->jid", future.float(), options) / 32
        start = torch.where(stages[:, 1] == 0)[0]
        payload = stages[:, 4] / self.stages_base[:, 4].max()

        def path_features(indices, reverse):
            time, load = self.path_time, backlog
            if reverse:
                time, load = time.T, load.T
            shape = (32, len(indices), 32)
            return torch.stack((time[:, None, :] * stages[indices, 4, None],
                                load[:, None, :].expand(shape), payload[indices, None].expand(shape)), -1)

        ap = hist[:, self.service[start]].transpose(0, 1).expand(32, -1, -1, -1)
        demand = self.first(torch.cat((ap, path_features(start, True)), -1)).mean(2)
        demand = g.new_zeros(32, 22, 16).index_copy(1, start, demand)
        need = stages[:, 6:] / self.node_scale()[1:]
        fixed = torch.cat((z.expand(32, -1, -1), h[:, None].expand(-1, 22, -1),
                           g.transpose(0, 1), demand, later, future.float().mean(2, keepdim=True),
                           need.expand(32, -1, -1)), 2)

        def messages(head, source, dest, paths):
            other = g[source].expand(32, -1, -1, -1)
            msg = head(torch.cat((other, paths), -1))
            msg = torch.cat((msg, torch.ones_like(msg[..., :1])), -1)
            return msg.new_zeros(32, 22, 32, 17).index_copy(1, dest, msg)

        ids = torch.arange(22)
        locations = torch.stack((self.path_time, backlog, nodes[:, 0].expand(32, -1)), -1)
        paths = path_features(self.succ, False)
        msg = torch.stack((
            messages(self.location, ids, ids, locations[:, None].expand(-1, 22, -1, -1)),
            messages(self.incoming, self.pred, self.succ, paths.transpose(0, 2)),
            messages(self.outgoing, self.succ, self.pred, paths)), 1)
        # Missing predecessor/successor rows have exactly zero messages and counts.
        sources = torch.stack((ids, (ids-1).clamp_min(0), (ids+1).clamp_max(21)))
        return Context(fixed, h, g.transpose(0, 1), nodes[:, 1:], msg, sources,
                       rank.float()[:, None] / 32, global_h)

    def prefix_features(self, ctx, j, selected, mask):
        """Online uses one prefix. Replay batches the exact same prefix function."""
        rows = torch.arange(len(j))
        col = selected.transpose(1, 2)[rows, j]
        used = col @ self.stages_base[:, 6:]
        room = ctx.room[j] - used / self.node_scale()[1:]
        covered = selected.any(2).float()
        legal = mask[:, :END].float()
        weights = selected[:, ctx.sources]
        pooled = torch.einsum("lbiv,lbivd->libd", weights, ctx.messages[j]).flatten(2) / 32
        u = self.match(torch.cat((ctx.fixed[j], pooled, room[:, None].expand(-1, 22, -1),
                                  torch.stack((covered, col, legal), -1)), -1))
        chosen = (ctx.joint[j] * col[..., None]).sum(1) / 22
        c = torch.cat((ctx.hosts[j], room, ctx.progress[j], chosen, u.mean(1),
                       legal.mean(1, keepdim=True), covered.mean(1, keepdim=True),
                       mask[:, END:].float()), 1)
        return u, c

    def readout(self, ctx, j, selected, mask):
        u, c = self.prefix_features(ctx, j, selected, mask)
        add = self.continue_head(c).squeeze(-1)
        scores = self.stage_head(torch.cat((u, c[:, None].expand(-1, 22, -1)), 2)).squeeze(-1)
        return log_distribution(add, scores, mask)

    @staticmethod
    def replay_inputs(path):
        actions = torch.as_tensor(path["actions"]).long()
        mask = torch.from_numpy(path["mask"])
        rows = torch.arange(len(actions))
        ends = (actions == END).long()
        j = torch.as_tensor(path["order"]).long()[ends.cumsum(0) - ends]
        changes = torch.zeros(len(j), 23, 32)
        changes[rows, actions, j] = 1
        prefix = (changes.cumsum(0) - changes)[:, :END]
        return j, prefix, mask, rows, actions

    def replay(self, ctx, path):
        j, prefix, mask, rows, actions = self.replay_inputs(path)
        distribution = self.readout(ctx, j, prefix, mask)
        return distribution[rows, actions]


@torch.no_grad()
def draw(model, ctx, order, check, rng):
    layout = np.zeros((22, 32), dtype=np.uint8)
    covered = np.zeros(22, dtype=bool)
    missing = list(check.total)
    actions, masks, probabilities = [], [], []
    for rank, j in enumerate(order):
        room = check.capacities[j]
        future = tuple(sorted(check.capacities[v] for v in order[rank+1:]))
        host = torch.tensor([int(j)])
        while True:
            mask = branches(check, room, future, missing, covered, layout[:, j])
            lp = model.readout(ctx, host, torch.from_numpy(layout[None]).float(),
                               torch.from_numpy(mask[None]))[0].numpy()
            p = np.exp(lp)
            if not np.isfinite(lp[mask]).all() or (p[mask] <= 0).any():
                raise FloatingPointError("invalid legal probabilities")
            i = int(rng.choice(23, p=p))
            masks.append(mask)
            actions.append(i)
            probabilities.append(lp)
            if i == END:
                break
            layout[i, j] = 1
            if not covered[i]:
                missing[check.kind[i]] -= 1
                covered[i] = True
            room = tuple(x-y for x, y in zip(room, check.needs[i]))
    check.validate(layout)
    path = dict(layout=layout, order=order, actions=np.array(actions, dtype=np.uint8),
                mask=np.stack(masks), log_probs=np.stack(probabilities))
    chosen = path["log_probs"][np.arange(len(actions)), actions]
    replay = model.replay(ctx, path).numpy()
    np.testing.assert_allclose(replay, chosen, atol=2e-6, rtol=0)
    error = abs(float(replay.sum()-chosen.sum()))
    if error > 2e-5:
        raise RuntimeError("path replay mismatch")
    return path, float(chosen.sum()), error
