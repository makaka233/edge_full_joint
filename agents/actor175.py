"""REBUILD175. Exact feasible-set sampling and conditional resource values.

The physical head emits the sufficient coefficients of the set function
    v(H,a) = b + a U + s * (tanh(d + a V) - tanh(d))
in physical units (millions of request seconds). For scoring all sets, the
resource sum can be evaluated with a single nonlinear set expansion. The
resource vector itself is supervised on the action drawn. No full physical
rollout is performed inside the policy.
"""
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from agents.legal174 import Legal


S, N, E, R, W = 22, 32, 104, 136, 64
AREA = 1_000_000.


def _layers(d, width=W):
    return nn.Sequential(nn.Linear(d, width), nn.SiLU(), nn.Linear(width, W), nn.LayerNorm(W))


@dataclass
class Values:
    features: torch.Tensor
    b: torch.Tensor
    u: torch.Tensor
    s: torch.Tensor
    d: torch.Tensor
    v: torch.Tensor

    def realized(self, action):
        a = action.unsqueeze(1)
        return (self.b + (a @ self.u).squeeze(1) +
                self.s * (torch.tanh(self.d + (a @ self.v).squeeze(1)) - self.d.tanh()))

    def costs(self, k, rows):
        # Omit the constant b-s*tanh(d), which cancels in both centerings.
        z = torch.addmm(self.d[k], rows, self.v[k])
        return rows @ self.u[k].sum(1) + z.tanh_() @ self.s[k]


class Prefix(nn.Module):
    """Encode the real boundary once. Decode any batch of causal prefixes."""
    def __init__(self, low):
        super().__init__()
        self.low = low
        self.register_buffer("identity", torch.eye(S), persistent=False)
        if low:
            self.site = _layers(S + 2)
            dynamic = 2
        else:
            self.history = _layers(24 * N + 24, 128)
            self.phase = _layers(S + 8 + 8 + 2)
            self.path = nn.Linear(N * N, 32, bias=False)
            # Per resource: carry, historical assignments, utilization and
            # pending work, current work, capacity, endpoint IDs and routes.
            self.resource = _layers(S * 5 + 5 + 3 + N * 2 + 32, 96)
            self.site = _layers(W * 5 + 24 + 1 + N * 2 + 4, 128)
            dynamic = 2 + N * 2 + W * 2
            self.events = nn.Sequential(nn.Linear(W * 2 + 1, W), nn.SiLU(), nn.Linear(W, R))
            self.pending = nn.Linear(W, 136 + 168)
        self.update = _layers(W + dynamic, 96)
        self.mix = nn.Linear(W, 3 * W)
        self.context = _layers(W * 2)
        self.main = nn.Linear(W, (R + 1) * 3)
        self.set_field = nn.Linear(W, (R + 1) * 2)
        # Both signs are possible for control-variate-corrected supervision.
        self.register_buffer("units", torch.tensor([10.] * R + [1000.]), persistent=False)

    def encode(self, o):
        h, nodes = o["h"], o["nodes"]
        if self.low:
            return self.site(torch.cat((
                self.identity.expand(N, S, S), h.mean().expand(N, S, 1),
                nodes[:, :1].log1p()[:, None].expand(-1, S, -1)), -1))

        stage, link, route = o["stages"], o["links"], o["routes"].float()
        srv = stage[:, 0].long()
        lags = h.log1p().transpose(0, 1)
        history = self.history(torch.cat((lags.flatten(1), o["valid"].expand(8, -1)), -1))
        phase = self.phase(torch.cat((self.identity, F.one_hot(srv, 8).float(),
                                      stage.log1p(), o["alpha"][srv, None],
                                      o["beta"][srv, None]), -1))
        upstream = phase.roll(1, 0) * (stage[:, 1:2] > 0)
        downstream = phase.roll(-1, 0) * (stage[:, 1:2] + 1 < stage[:, 2:3])
        old = o["feedback"]
        assigned = torch.cat((old[:704].view(S, N), old[704:2992].view(S, E)), 1)
        def pending(v):
            return torch.cat((v[:64].reshape(2, N).T, F.pad(v[64:, None], (0, 1))), 0)
        ends = torch.cat((torch.arange(N)[:, None].expand(-1, 2), link[:, :2].long()))
        # Identities and resources are kept separate. No assumed neighborhood
        # or path selection is used to exclude another resource's state.
        resource = self.resource(torch.cat((
            o["carry"].transpose(0, 1).flatten(1).log1p(), (assigned.T / 1.e4).log1p(),
            (old[2992:3128, None] / 7200).log1p(), pending(old[3128:]).log1p(),
            pending(o["residual"]).log1p(),
            torch.cat((nodes, F.pad(link[:, 2:3], (0, 2)))).log1p(),
            F.one_hot(ends, N).flatten(1).float(), F.pad(self.path(route), (0, 0, N, 0))), 1))
        paths = route.view(E, N, N)
        to_site = paths.mean(1).T
        from_site = paths.mean(2).T
        wire = resource[N:]
        incoming = to_site @ wire / (1. + to_site.sum(1, keepdim=True))
        outgoing = from_site @ wire / (1. + from_site.sum(1, keepdim=True))
        grid = resource[:N] + incoming + outgoing + wire.mean(0)
        inverse = (route.T @ link[:, 2].reciprocal()).reshape(N, N)
        # Offered work is a feature, never a capacity mask or a placement rule.
        rates = h[:, srv, :8].sum(-1) / o["valid"][:8].sum().clamp_min(1)
        load = rates.sum(0) * stage[:, 3] / nodes[:, 0:1].clamp_min(1.e-6)
        extra = torch.stack((rates.log1p(), load.log1p(),
                             nodes[:, :1].log1p().expand(-1,S),
                             (o["t"]/168).expand(N,S)), -1)
        return self.site(torch.cat((
            extra, grid[:, None].expand(-1, S, -1), history[srv].expand(N, -1, -1),
            phase.expand(N, -1, -1), upstream.expand(N, -1, -1),
            downstream.expand(N, -1, -1), lags[srv].transpose(0, 1),
            o["previous"].T.unsqueeze(2),
            torch.cat((inverse, inverse.T), 1)[:, None].expand(-1, S, -1)), -1))

    def decode(self, static, x, known, node):
        placed = x * known[:, None]
        parts = [static[node], placed.sum(2, keepdim=True).log1p(),
                 known.mean(1)[:, None, None].expand(-1, S, -1)]
        if not self.low:
            previous = torch.einsum("ksn,nsw->ksw", placed, static)
            future = (1 - known).clone()
            future.scatter_(1, torch.as_tensor(node)[:, None], 0.)
            unseen = torch.einsum("kn,nsw->ksw", future, static)
            parts += [unseen / (1 + future.sum(1)[:, None, None]), placed, known[:, None].expand(-1, S, -1),
                      previous / (1 + placed.sum(2, keepdim=True))]
        local = self.update(torch.cat(parts, -1))
        q, k, v = self.mix(local).chunk(3, -1)
        mixture = (q @ k.transpose(1, 2) / W**.5).softmax(2) @ v
        h = self.context(torch.cat((local, mixture), -1))
        b, scale, bias = self.main(h.mean(1)).chunk(3, -1)
        u, v = self.set_field(h).chunk(2, -1)
        return Values(h, b * self.units, u * (.1 * self.units),
                      scale * (.1 * self.units), bias, v)

    def supervise(self, values, actions, physical, future):
        """Signed physical seconds, conditionally corrected by the trainer."""
        y = torch.as_tensor(physical, dtype=torch.float32).detach().reshape(N, 6320)
        def grid(start):
            return torch.cat((y[:, start:start + 704].reshape(N, S, N),
                              y[:, start + 704:start + 2992].reshape(N, S, E)), 2)
        costs = grid(3296).sum(1) / AREA
        pred = values.realized(actions)
        projected = ((pred[:, -1] - future) / self.units[-1]).square().mean()
        if self.low:
            return projected + ((pred[:, :-1].sum(1) - costs.sum(1)) / 500.).square().mean()
        by_resource = ((pred[:, :-1] - costs) / self.units[:-1]).square().mean()
        # Simultaneous post-choice event targets retain stage identity. These
        # heads use the exact features that drive the conditional cost fields.
        chosen = (actions[:, None] @ values.features) / (1 + actions.sum(1)[:, None, None])
        visits = self.events(torch.cat((values.features, chosen.expand(-1, S, -1),
                                        actions[:, :, None]), 2))
        pending = self.pending((values.features.mean(1, keepdim=True) + chosen).squeeze(1))
        units = y.new_tensor([1.e5] * N + [5.e6] * E)
        load = y[:, 2992:3296] / 7200.
        aux = F.smooth_l1_loss(visits, grid(0) / units) + F.smooth_l1_loss(pending, load)
        return projected + by_resource + aux


class Actor(nn.Module):
    """Independent policy parameters, including a learned conditional-cost gain."""
    def __init__(self):
        super().__init__()
        self.field = nn.Sequential(nn.Linear(W, W), nn.SiLU(), nn.Linear(W, 25))
        self.gain = nn.Linear(W, 1)
        nn.init.constant_(self.gain.bias, -3.)

    def forward(self, h, rows, valid, signal):
        z = rows @ self.field(h)
        gain = F.softplus(self.gain(h.mean(0)))
        score = z[:, 0] + (z[:, 1:13].tanh() * z[:, 13:]).mean(1) - gain * signal
        return torch.log_softmax(score.double().masked_fill(~valid, -torch.inf), 0)


class Policy(nn.Module):
    def __init__(self, variant="F"):
        super().__init__()
        if variant not in ("F", "L"):
            raise ValueError(variant)
        self.variant = variant
        self.prefix = Prefix(variant == "L")
        self.actor = Actor()

    def distribution(self, values, k, rows, valid):
        q = values.costs(k, rows)
        var, avg = torch.var_mean(q[valid], correction=0)
        signal = 3. * ((q - avg) / (3. * torch.sqrt(var + 16.))).tanh()
        lp = self.actor(values.features[k], rows, valid, signal)
        return lp, signal, q


@dataclass
class Choice:
    rows: torch.Tensor
    valid: torch.Tensor
    index: int
    feat: torch.Tensor
    lp: torch.Tensor
    signal: torch.Tensor
    centered: torch.Tensor


@dataclass
class Path:
    state: dict
    x: np.ndarray
    order: np.ndarray
    ids: np.ndarray
    steps: list
    controls: dict

    @property
    def logp(self):
        return sum(float(c.lp[c.index]) for c in self.steps)


def _prefixes(path):
    order = torch.from_numpy(path.order)
    known = (order.argsort()[None] < torch.arange(N)[:, None]).float()
    x = torch.from_numpy(path.x).float().expand(N, S, N)
    return x, known, order


@torch.no_grad()
def sample(policy, state, obs, rng, forced=None, split=0, controls=True):
    if not 0 <= split <= N or (split and forced is None):
        raise ValueError("forced path required for a nonempty shared prefix")
    order = rng.permutation(N) if forced is None else forced.order.copy()
    order = np.asarray(order, dtype=np.int64)
    legal = Legal(obs["nodes"], obs["stages"], order)
    static = policy.prefix.encode(state)
    nodes = torch.from_numpy(order)
    known = (nodes.argsort()[None] < torch.arange(N)[:, None]).float()
    # Sibling and continuation RNGs never consume one another's random draws.
    main, pick, *suffix = (np.random.default_rng(s) for s in rng.integers(2**62, size=6))
    cuts = {8*i + int(pick.integers(1, 9)): suffix[i] for i in range(4)} if controls else {}
    steps, checkpoints = [], {}
    def complete(x, offset, covered, stream, trace=False):
        for k in range(offset, N):
            masks, rows, valid = legal.candidates(k, covered)
            a, ok = torch.from_numpy(rows), torch.from_numpy(valid)
            values = policy.prefix.decode(static, x[None], known[k:k+1], nodes[k:k+1])
            lp, signal, q = policy.distribution(values, 0, a, ok)
            if trace and k < split:
                i = int(forced.ids[k])
            else:
                cdf = np.cumsum(lp.exp().numpy())
                i = int(np.searchsorted(cdf, stream.random() * cdf[-1], side="right"))
            if i >= len(valid) or not valid[i] or not torch.isfinite(lp[i]):
                raise ArithmeticError("invalid conditional action")
            covered |= int(masks[i])
            x[:, order[k]] = a[i]
            if trace:
                # A bounded state-action control variate. Its exact expectation
                # is restored in the actor gradient for each discrete choice.
                control = 100. * ((q.double() - q.double().dot(lp.exp())) / 100.).tanh()
                centered = control - control.dot(lp.exp())
                steps.append(Choice(a, ok, i, values.features[0], lp, signal, centered))
                if k + 1 in cuts:
                    checkpoints[k + 1] = x.clone(), covered
        if covered != (1 << S) - 1:
            raise ArithmeticError("incomplete stage coverage")
        return x.numpy().astype(np.uint8)

    result = complete(torch.zeros(S, N), 0, 0, main, True)
    siblings = {c: complete(x, c, covered, cuts[c])
                for c, (x, covered) in checkpoints.items()}
    return Path(state, result, order, np.array([c.index for c in steps]), steps, siblings)


@torch.no_grad()
def replay(policy, path, obs):
    legal = Legal(obs["nodes"], obs["stages"], path.order)
    static = policy.prefix.encode(path.state)
    x, known, nodes = _prefixes(path)
    covered, err = 0, 0.
    for k, c in enumerate(path.steps):
        masks, rows, valid = legal.candidates(k, covered)
        i = int(path.ids[k])
        if (i != c.index or not valid[i] or not np.array_equal(valid, c.valid.numpy())
                or not np.array_equal(rows[i], path.x[:, path.order[k]])):
            raise AssertionError("mask, stage set or deployment changed")
        pred = policy.prefix.decode(static, x[k:k+1], known[k:k+1], nodes[k:k+1])
        lp, _, _ = policy.distribution(pred, 0, torch.from_numpy(rows), torch.from_numpy(valid))
        err = max(err, float((lp[c.valid] - c.lp[c.valid]).abs().max()))
        covered |= int(masks[i])
    if err > 1.e-6 or covered != (1 << S) - 1:
        raise AssertionError(("conditional probability replay", err))
    return err


def _score_loss(policy, values, path, target, baseline, difference, split):
    """The derivative is taken exactly at the frozen behavior parameters."""
    terms = []
    for k, c in enumerate(path.steps):
        lp, _, _ = policy.distribution(values, k, c.rows, c.valid)
        # Use recorded probabilities in the score identity while differentiating
        # through the entire shared encoder, cost fields and actor.
        lp = lp[c.valid]
        old = c.lp[c.valid]
        chosen = c.valid[:c.index].sum()
        if float((lp.detach() - old).abs().max()) > 2.e-5:
            raise AssertionError("stale policy or inconsistent conditional replay")
        adv = difference if difference is not None and k >= split else target - baseline
        # E[(G-b-c(A)) d log p(A)] + d sum_a p(a)c(a) = E[G d log p(A)].
        terms.append(lp[chosen] * (adv - c.centered[c.index]) + lp.dot(old.exp()*c.centered[c.valid]))
    return torch.stack(terms).sum()


def loss(policy, path, target, baseline, phys_y, difference=None, split=32, raw_cost=None):
    x, known, nodes = _prefixes(path)
    values = policy.prefix.decode(policy.prefix.encode(path.state), x, known, nodes)
    actor_loss = _score_loss(policy, values, path, target, baseline, difference, split)
    actions = torch.from_numpy(path.x).float()[:, nodes].T
    raw = float(phys_y[-1, 3296:6320].sum()) / AREA if raw_cost is None else raw_cost
    # Subtract the frozen state-only prediction from the future term.
    # This leaves every within-prefix action contrast unchanged.
    prefix_loss = policy.prefix.supervise(values, actions, phys_y, float(target - raw - baseline))
    return actor_loss, prefix_loss


@torch.no_grad()
def divergence(policy, paths):
    """Conditional KL over the exact support at every stored behavior prefix."""
    kls, changes = [], []
    for path in paths:
        values = policy.prefix.decode(policy.prefix.encode(path.state), *_prefixes(path))
        kl, delta = 0., 0.
        for k, c in enumerate(path.steps):
            lp, _, _ = policy.distribution(values, k, c.rows, c.valid)
            gap = c.lp[c.valid] - lp[c.valid]
            kl += float(c.lp[c.valid].exp().dot(gap))
            delta += float(lp[c.index] - c.lp[c.index])
        kls.append(max(0., kl))
        changes.append(delta)
    return float(np.mean(kls)), float(np.max(kls)), float(np.std(changes))
