"""REBUILD174. Conditional set policy. The only selected action is a feasible stage set."""
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from agents.legal174 import Legal
from agents.physics174 import WIDTH

AREA = 1_000_000.0  # fixed request seconds, never a random completed count


def batch(items):
    return {key: torch.stack([d[key] for d in items]) for key in items[0]}


def repeat_encoding(enc, count):
    return {k: v.expand(count, *v.shape[1:]) for k, v in enc.items()}


class Readout(nn.Module):
    """A stage field and a nonlinear set potential at the current physical prefix."""
    def __init__(self, variant="F"):
        super().__init__()
        self.variant = variant
        self.net = nn.Sequential(nn.Linear(WIDTH, 96), nn.SiLU(), nn.Linear(96, 18))

    def forward(self, feat, rows):
        field = self.net(feat)
        if self.variant == "J":
            return rows @ field[:, 0]
        # The pooled potential is nonlinear in the selected subset, including its size.
        z = rows @ field
        return z[:, 0] + (z[:, 1:9].tanh() * z[:, 9:17]).sum(1) / 8 + z[:, 17].tanh()


@dataclass
class Choice:
    rows: torch.Tensor
    valid: torch.Tensor
    index: int
    feat: torch.Tensor
    lp: torch.Tensor
    phys: float

    def dist(self, actor, feat=None):
        logits = actor(self.feat if feat is None else feat, self.rows).double()
        return torch.log_softmax(logits.masked_fill(~self.valid, -torch.inf), dim=0)


@dataclass
class Path:
    state: dict
    x: np.ndarray
    order: np.ndarray
    ids: list
    steps: list
    controls: dict

    @property
    def logp(self):
        return sum(float(c.lp[c.index]) for c in self.steps)


def policy_features(variant, state, x, known, node, raw):
    if variant != "L":
        return raw
    # The low-information comparator cannot see the predicted resource grid.
    feat = torch.zeros_like(raw)
    feat[:, :, :22] = torch.eye(22)
    feat[:, :, 22] = state["h"].mean()
    feat[:, :, 23] = state["nodes"][node, 0:1] / 20
    feat[:, :, 24] = (x * known[:, None]).sum(2) / 32
    feat[:, :, 25] = known.mean(1, keepdim=True)
    return feat


def prefixes(path, cuts):
    k = torch.as_tensor(cuts, dtype=torch.long)
    order = torch.from_numpy(path.order)
    known = (order.argsort()[None] < k[:, None]).float()
    x = torch.from_numpy(path.x).float()[None] * known[:, None]
    return x, known, order[k.clamp_max(31)]


@torch.no_grad()
def sample(phys, actor, state, obs, rng, forced=None, split=0, controls=True):
    """Force exactly the common prefix. No rejection, postprocessing or resampling."""
    order = rng.permutation(32).astype(np.int64) if forced is None else forced.order.copy()
    legal = Legal(obs["nodes"], obs["stages"], order)
    enc = phys.encode(batch([state]))
    nodes = torch.from_numpy(order)
    start = torch.zeros(1, 22, 32)
    blank = torch.zeros(1, 32)
    paths = []
    seeds = rng.integers(0, 2**62, 5)
    # No completion used in a baseline may depend on the next sampled action.
    cuts = {int(np.random.default_rng(seeds[i+1]).integers(i*8, i*8+8)): i for i in range(4)}
    saved = {}
    def walk(offset, x, known, covered, draws, real):
        indices = []
        for k in range(offset, 32):
            if real and controls and k in cuts:
                saved[k] = (x.clone(), known.clone(), covered)
            pred, feat = phys.decode(enc, x, known, nodes[k:k+1])
            feat = policy_features(actor.variant, state, x, known, nodes[k:k+1], feat)
            masks, mat, valid = legal.candidates(k, covered)
            rows = torch.from_numpy(mat)
            c = Choice(rows, torch.from_numpy(valid), -1, feat[0], None,
                       float(pred[0, 3296:].sum()) / AREA if real else 0.)
            lp = c.dist(actor)
            if real and k < split:
                j = forced.ids[k]
            else:
                probs = lp.exp().numpy()
                u = draws.random()
                cum = np.cumsum(probs)
                j = int(np.searchsorted(cum, u * cum[-1], side="right"))
            if j >= len(valid) or not valid[j] or not torch.isfinite(lp[j]):
                raise ArithmeticError("invalid set draw")
            c.index, c.lp = j, lp
            if real:
                paths.append(c)
                indices.append(j)
            covered |= int(masks[j])
            x[0, :, order[k]] = rows[j]
            known[0, order[k]] = 1.
        if covered != (1 << 22)-1:
            raise ArithmeticError("incomplete deployment")
        return indices

    ids = walk(0, start, blank, 0, np.random.default_rng(seeds[0]), True)
    estimates = {}
    for k, (xx, kk, covered) in saved.items():
        walk(k, xx, kk, covered, np.random.default_rng(seeds[1+cuts[k]] ^ 0x5759), False)
        pred, _ = phys.decode(enc, xx, kk, nodes[-1:])
        estimates[k] = float(pred[0, 3296:].sum()) / AREA
    return Path(state, start[0].numpy().astype(np.uint8), order, ids, paths, estimates)


@torch.no_grad()
def recover_features(phys, path, variant="F", chunk=8):
    enc = phys.encode(batch([path.state]))
    parts = []
    for j in range(0, 32, chunk):
        x, known, node = prefixes(path, range(j, min(j+chunk, 32)))
        _, feat = phys.decode(repeat_encoding(enc, len(x)), x, known, node)
        parts.append(policy_features(variant, path.state, x, known, node, feat))
    return torch.cat(parts)


@torch.no_grad()
def replay(phys, actor, path, obs):
    """Replay from observations, not stored probabilities. Reconstruct the exact mask."""
    legal = Legal(obs["nodes"], obs["stages"], path.order)
    enc = phys.encode(batch([path.state]))
    covered = 0
    err = 0.
    total = 0.
    for k, c in enumerate(path.steps):
        masks, rows, valid = legal.candidates(k, covered)
        j = path.ids[k]
        if not valid[j] or not np.array_equal(valid, c.valid.numpy()):
            raise AssertionError("mask replay")
        if not np.array_equal(path.x[:, path.order[k]], rows[j]):
            raise AssertionError("executed action differs")
        covered |= int(masks[j])
        args = prefixes(path, [k])
        _, feat = phys.decode(enc, *args)
        feat = policy_features(actor.variant, path.state, *args, feat)
        lp = c.dist(actor, feat[0])
        err = max(err, float((lp[c.valid]-c.lp[c.valid]).abs().max()))
        total += float(lp[j])
    if err > 1e-6 or abs(total - path.logp) > 1e-5:
        raise AssertionError(("log probability replay", err, total, path.logp))
    return err


def set_loss(actor, model, path, target, value, difference=None, split=32):
    """All model and behavior terms are constants for the actor's derivative.

    For a paired suffix, difference = G_self - G_sibling. The caller weights
    the two trajectories by 1/2. The common prefix uses the two ordinary
    returns. The model correction has zero expectation separately on each arm.
    """
    terms, regress = [], []
    for k, c in enumerate(path.steps):
        lp = c.dist(actor)
        conditional = model(c.feat, c.rows)
        q = conditional.detach().double()
        base = value
        # Independent conditional completions replace the predicted immediate
        # component in the baseline. For paired suffixes the sibling is the baseline.
        if k in path.controls:
            base += path.controls[k] - c.phys
        centered = q - c.lp.exp().dot(q)
        advantage = target-base
        if difference is not None and k >= split:
            advantage = difference
        terms.append(lp.exp().dot(centered) +
                     lp[c.index] * (advantage-centered[c.index]))
        # Only observed actions supervise the conditional cost model.
        regress.append(torch.nn.functional.smooth_l1_loss(
            conditional[c.index], conditional.new_tensor(target-value)))
    return torch.stack(terms).sum(), torch.stack(regress).mean()


@torch.no_grad()
def divergence(actor, paths, features):
    """Monte Carlo over prefixes, exact sum over each feasible set distribution."""
    kls, change = [], []
    for path, feat in zip(paths, features):
        kl = 0.
        logdiff = 0.
        for c, f in zip(path.steps, feat):
            new = c.dist(actor, f)
            delta = c.lp[c.valid] - new[c.valid]
            kl += float(c.lp[c.valid].exp().dot(delta))
            logdiff -= float(c.lp[c.index] - new[c.index])
        kls.append(kl)
        change.append(logdiff)
    return float(np.mean(kls)), float(np.max(kls)), float(np.std(change))
