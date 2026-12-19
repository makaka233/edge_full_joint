"""Global host-stage actions and independent pre-action cost models."""
from time import perf_counter
from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .global_mask import END, HOSTS, ROWS, GlobalMask
from .joint import GraphEncoder
from .model import layer
from .observation import encode, resources


class Context(NamedTuple):
    pair: torch.Tensor
    global_h: torch.Tensor
    room: torch.Tensor
    access: torch.Tensor
    payload: torch.Tensor
    backlog: torch.Tensor


class ActionGraph(GraphEncoder):
    """Encode the external graph once. Rebuild dynamic messages in prefix batches."""

    def __init__(self, catalog, routes):
        super().__init__(catalog, routes)
        self.register_buffer("capacity", torch.tensor([40., 640.]))
        self.register_buffer("first", (self.stages_base[:, 1] == 0).float())
        self.register_buffer("last", (self.stages_base[:, 1] + 1 == self.stages_base[:, 2]).float())
        self.register_buffer("route_flat", self.routes.flatten(0, 1))
        self.local = layer(32 + 64 + 32 + 16 + 1, 16)
        self.rival = layer(32, 16)
        self.link = layer(4, 4)
        self.summary = layer(128 + 16*4 + 4*2 + 3, 64)

    def node_scale(self):
        return torch.cat((self.nodes_base[:, 0].amax().view(1), self.capacity))

    def prepare(self, observation, frame):
        obs, live = encode(*observation), resources(frame)
        h, z, joint, _, global_h, hist, _, stages = self.graph_features(obs, live)
        # Keep the history validity channels, including the all-empty first period.
        valid = obs.history[:, :, -24:]
        rates = (obs.history[:, :, :24].expm1() * valid).sum(-1) / valid.sum(-1).clamp_min(1)
        access = rates.T[self.service] * self.first[:, None]
        access = access / access.sum(1, keepdim=True).clamp_min(1e-8)
        radio = hist[:, self.service].transpose(0, 1)
        distance = access @ self.path_time * stages[:, 4:5]
        pair = self.local(torch.cat((joint, h.expand(ROWS, -1, -1),
                                     z[:, None].expand(-1, HOSTS, -1), radio,
                                     distance[..., None]), -1))
        return Context(pair, global_h, live.nodes[:, 1:].float(), access,
                       stages[:, 4:5], obs.link.flatten())

    def dynamic(self, ctx, x, mask):
        # x: [prefix, stage, host]. Pool over sets, never over the drawing order.
        counts = x.sum(2, keepdim=True)
        mean = x / counts.clamp_min(1.)
        copies = (mean[..., None] * ctx.pair).sum(2)
        other = copies[:, :, None, :].expand(-1, -1, HOSTS, -1)
        fixed = ctx.pair.expand(len(x), -1, -1, -1)
        cpu = (x[..., None] * self.rival(torch.cat((fixed, other), -1))).sum(1)
        room = (ctx.room - x.transpose(1, 2) @ self.stages_base[:, 6:]) / self.capacity

        # Potential first-hop and inter-stage pairs. Means describe placement
        # geometry, not a dispatch rule. Keep multiplicities as another feature.
        first, last = self.first[:, None], self.last[:, None]
        src = ctx.access + mean.roll(1, 1) * (1-first)
        dst = mean.roll(-1, 1) * (1-last)
        multiplicity = (x.roll(1, 1) * (1-first) + (ctx.access > 0).float()).transpose(1, 2) @ x
        volume = (src * ctx.payload).transpose(1, 2) @ mean
        pairs = multiplicity.flatten(1) @ self.route_flat
        potential = volume.flatten(1) @ self.route_flat / self.mbps
        links = self.link(torch.stack((pairs.log1p(), potential.log1p(),
                                       ctx.backlog.expand_as(pairs),
                                       (self.mbps / self.mbps.max()).expand_as(pairs)), -1))
        free = mask.sum(2).float()
        global_h = self.summary(torch.cat((
            ctx.global_h.expand(len(x), -1), copies.mean(1), copies.amax(1),
            cpu.mean(1), cpu.amax(1), links.mean(1), links.amax(1),
            (counts > 0).float().mean(1), counts.mean(1)/HOSTS,
            free.mean(1, keepdim=True)/HOSTS), -1))
        return global_h, copies, cpu, room, links, src, dst, counts, free


def with_stop(add, stop_logit, mask, can_stop):
    """Combine log P(edge | continue) with forced or free termination."""
    valid = mask.flatten(1)
    more = valid.any(1)
    free = more & can_stop
    stop = stop_logit.double() - np.log(ROWS)
    add = add + (F.logsigmoid(-stop)*free)[:, None]
    end = F.logsigmoid(stop)*free
    return torch.cat((add.masked_fill(~valid, -torch.inf),
                      end.masked_fill(~can_stop, -torch.inf)[:, None]), 1)


def distribution(scores, stop_logit, mask, can_stop):
    """REBUILD58/62 joint score with a stage-balanced base measure."""
    valid = mask.flatten(1)
    n = mask.sum(2, keepdim=True).clamp_min(1)
    logits = (scores.double() - n.double().log()).flatten(1)
    add = logits.masked_fill(~valid & valid.any(1, keepdim=True), -torch.inf).log_softmax(1)
    return with_stop(add, stop_logit, mask, can_stop)


def masked_log_probs(scores, valid):
    # A fully masked row is discarded after normalization. Avoid NaNs in backward.
    empty = ~valid.any(-1, keepdim=True)
    logits = scores.double().masked_fill(~valid, -torch.inf).masked_fill(empty, 0.)
    return logits.log_softmax(-1).masked_fill(~valid, -torch.inf)


def conditional_distribution(stage_logits, host_logits, stop_logit, mask, can_stop):
    """REBUILD68. One categorical draw, no additional host-count correction."""
    stage = masked_log_probs(stage_logits, mask.any(2))
    host = masked_log_probs(host_logits, mask)
    return with_stop((stage.unsqueeze(2) + host).flatten(1), stop_logit, mask, can_stop)


class EdgeFeatures(ActionGraph):
    def __init__(self, catalog, routes):
        super().__init__(catalog, routes)
        self.stop = nn.Linear(64, 1)
        self.context = nn.Linear(64, 16)
        self.host = nn.Linear(18, 16)
        self.replica = nn.Linear(18, 16)
        self.path = nn.Linear(14, 16)

    def edge_features(self, ctx, x, mask):
        glob, copies, cpu, room, links, src, dst, counts, free = self.dynamic(ctx, x, mask)
        # Paths are directed. Missing neighbors are distinct from co-location.
        path = (self.route_flat @ links).view(len(x), HOSTS, HOSTS, 4)
        time = self.path_time.expand(len(x), -1, -1)
        inbound = src @ path.flatten(2)
        outbound = dst @ path.transpose(1, 2).flatten(2)
        def expand(a):
            return a.expand(-1, -1, HOSTS)
        paths = torch.cat((inbound.view(len(x), ROWS, HOSTS, 4),
                           outbound.view(len(x), ROWS, HOSTS, 4),
                           torch.stack(((src @ time) * ctx.payload,
                                        (dst @ time.transpose(1, 2))*ctx.payload.roll(-1, 0),
                                        src, dst, expand(src.sum(2, keepdim=True)),
                                        expand(dst.sum(2, keepdim=True))), -1)), -1)
        stage = self.replica(torch.cat((copies, counts/HOSTS, free[..., None]/HOSTS), -1))
        host = self.host(torch.cat((cpu, room), -1))
        features = (ctx.pair + self.path(paths) + stage[:, :, None] +
                    host[:, None] + self.context(glob)[:, None, None])
        return torch.tanh(features), glob


class GlobalActor(EdgeFeatures):
    def __init__(self, catalog, routes):
        super().__init__(catalog, routes)
        self.score = nn.Linear(16, 1)
        for head in (self.score, self.stop):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, ctx, x, mask, can_stop):
        features, glob = self.edge_features(ctx, x, mask)
        scores = self.score(features).squeeze(-1)
        return distribution(scores, self.stop(glob).flatten(), mask, can_stop)


class ConditionalActor(EdgeFeatures):
    """Shared stage and host readouts, with one joint masked distribution."""

    def __init__(self, catalog, routes):
        super().__init__(catalog, routes)
        self.stage_pool = nn.Linear(64 + 2*16 + 2, 16)
        self.stage_score = nn.Linear(16, 1, bias=False)
        self.host_score = nn.Linear(16, 1, bias=False)
        for head in (self.stage_score, self.host_score, self.stop):
            nn.init.zeros_(head.weight)
        nn.init.zeros_(self.stop.bias)

    def forward(self, ctx, x, mask, can_stop):
        features, glob = self.edge_features(ctx, x, mask)
        valid = mask.unsqueeze(-1)
        n = mask.sum(2, keepdim=True)
        mean = (features * valid).sum(2) / n.clamp_min(1)
        peak = features.masked_fill(~valid, -torch.inf).amax(2).masked_fill(n == 0, 0.)
        stage = torch.cat((glob[:, None].expand(-1, ROWS, -1), mean, peak,
                           x.sum(2, keepdim=True)/HOSTS, n.float()/HOSTS), -1)
        stage_logits = self.stage_score(torch.tanh(self.stage_pool(stage))).squeeze(-1)
        host_logits = self.host_score(features).squeeze(-1)
        return conditional_distribution(stage_logits, host_logits, self.stop(glob).flatten(),
                                        mask, can_stop)


class PeriodCost(ActionGraph):
    """One pre-action reference per prefix, for the current period only."""

    def __init__(self, catalog, routes):
        super().__init__(catalog, routes)
        self.value = nn.Sequential(layer(65, 32), nn.Linear(32, 1))
        nn.init.zeros_(self.value[-1].weight)
        nn.init.zeros_(self.value[-1].bias)

    def forward(self, ctx, x, mask, remaining):
        glob = self.dynamic(ctx, x, mask)[0]
        return F.softplus(self.value(torch.cat((glob, glob.new_full((len(x), 1), remaining)), 1)))


class PrefixCost(ActionGraph):
    """One nonnegative cost readout conditioned on a one- or two-period horizon."""
    def __init__(self, catalog, routes):
        super().__init__(catalog, routes)
        self.value = nn.Sequential(layer(66, 32), nn.Linear(32, 1))
        nn.init.zeros_(self.value[-1].weight)
        nn.init.zeros_(self.value[-1].bias)

    def forward(self, ctx, x, mask, remaining):
        glob = self.dynamic(ctx, x, mask)[0]
        h = glob.new_tensor([[.5, remaining], [1., remaining]]).expand(len(x), -1, -1)
        inputs = torch.cat((glob[:, None].expand(-1, 2, -1), h), -1)
        return F.softplus(self.value(inputs).squeeze(-1))


def preference_summary(edge_probs):
    """Describe free choices at visited prefixes, including a voluntary END."""
    q = edge_probs.reshape(-1, ROWS, HOSTS)
    q = q[q.sum((1, 2)) > 0]  # no factor decision at forced END
    mass = q.sum(2)
    stage = mass / mass.sum(1, keepdims=True)
    host = np.divide(q, mass[..., None], out=np.zeros_like(q), where=mass[..., None] > 0)

    def metrics(p):
        valid = p > 0
        size = valid.sum(-1)
        tv = .5 * np.abs(p-valid/size.clip(min=1)[..., None]).sum(-1)
        logp = np.log(p, out=np.zeros_like(p), where=valid)
        gap = logp.max(-1, where=valid, initial=-np.inf) - logp.min(-1, where=valid, initial=0.)
        return size > 1, tv, np.where(size > 1, gap, 0.)

    def summarize(free, tv, gap):
        return dict(choices=int(free.sum()), tv=float(tv[free].mean()) if free.any() else None,
                    gap=float(gap[free].mean()) if free.any() else None)

    free, tv, gap = metrics(host)
    # A forced node contributes zero to the expectation over stages.
    return dict(stage=summarize(*metrics(stage)),
                host=summarize(free.any(1), (stage*tv).sum(1), (stage*gap).sum(1)))


@torch.no_grad()
def draw(actor, catalog, observation, frame, rng):
    start = perf_counter()
    ctx = actor.prepare(observation, frame)
    encoded = perf_counter()
    check = GlobalMask(catalog, frame)
    x = np.zeros((ROWS, HOSTS), np.uint8)
    actions, masks, logs, probs = [], [], [], []
    edges = [] if isinstance(actor, ConditionalActor) else None
    coverage = None
    mask_s = 0.
    while True:
        clock = perf_counter()
        mask, stop = check(x)
        mask_s += perf_counter() - clock
        if stop and coverage is None:
            coverage = len(actions)
        lp = actor(ctx, torch.from_numpy(x[None]).float(), torch.from_numpy(mask[None]),
                   torch.tensor([stop]))[0].numpy()
        valid = np.append(mask.ravel(), stop)
        if not np.array_equal(np.isfinite(lp), valid):
            raise FloatingPointError("invalid global policy")
        p = np.exp(lp)
        if (p[valid] <= 0).any():
            raise FloatingPointError("legal probability underflow")
        a = int(rng.choice(END+1, p=p))
        actions.append(a)
        masks.append(np.packbits(valid))
        logs.append(lp[a])
        probs.append(p[-1])
        if edges is not None:
            edges.append(p[:-1])
        if a == END:
            break
        x.flat[a] = 1
    check.check.validate(x)
    extra = {}
    if edges is not None:
        q = np.stack(edges)
        first = np.bincount(actions[:coverage], minlength=END).reshape(ROWS, HOSTS)

        def free_gib(layout):
            # The exact mask stores capacities and placement costs in half GiB.
            return ((check.capacity - layout.T @ check.needs).sum(0) / 2.).tolist()

        extra["policy"] = dict(before=preference_summary(q[:coverage]),
                               covered=preference_summary(q[coverage:]),
                               coverage_counts=first.sum(1).tolist(),
                               coverage_free_gib=free_gib(first),
                               stage_counts=x.sum(1).tolist(),
                               free_gib=free_gib(x))
    return dict(actions=actions, masks=np.stack(masks), logs=np.asarray(logs), layout=x,
                stats=dict(coverage=coverage, replicas=len(actions)-1,
                           forced=not mask.any(), stop_probs=probs,
                           encode_s=encoded-start, mask_s=mask_s,
                           construct_s=perf_counter()-encoded-mask_s, **extra))


def replay(actor, catalog, observation, frame, path):
    states, masks, stops = GlobalMask(catalog, frame).unpack(path["actions"])
    packed = np.packbits(np.column_stack((masks.reshape(len(stops), -1), stops)), axis=1)
    if not np.array_equal(path["masks"], packed) or not np.array_equal(states[-1], path["layout"]):
        raise RuntimeError("mask or terminal graph mismatch")
    x = torch.from_numpy(states).float()
    mask = torch.from_numpy(masks)
    lp = actor(actor.prepare(observation, frame), x, mask, torch.from_numpy(stops))
    logp = lp[torch.arange(len(x)), path["actions"]]
    error = logp.detach().numpy() - path["logs"]
    if not np.isfinite(error).all() or abs(error.sum()) > 2e-5 or abs(error).max() > 2e-6:
        raise RuntimeError(f"path replay error {abs(error).max()}, {error.sum()}")
    return x, mask, logp, abs(error).max()
