"""Grouped deployment policy. All randomness belongs to the recorded path.

A parameter-independent permutation chooses anchors. Association draws are
ordered and without replacement. Each group ends in one categorical draw over
feasible bit patterns, not four independent draws. logp is conditional on
the permutation and Gaussian field, not the marginal law of the final matrix.
"""
from __future__ import annotations

from operator import index

import numpy as np
import torch
from torch import nn

from training.cover204 import Cover


_BITS = ((np.arange(16)[:, None] >> np.arange(4)) & 1).astype(np.float64)


def _relations(obs, stages, nodes):
    """Small row/column tables, independent of the number of decoder groups."""
    offsets = np.asarray(obs.get("offset", np.arange(stages + 1)))
    business = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
    same = business[:, None] == business
    step = np.arange(stages)[None, :] - np.arange(stages)[:, None]
    rows = np.stack((step == 0, same, same & (step == 1), same & (step == -1)), axis=2)
    prop = np.asarray(obs.get("prop", np.zeros((nodes, nodes))))
    hops = np.zeros_like(prop)
    if "routes" in obs:
        hops = np.count_nonzero(obs["routes"], axis=2)
    cols = np.stack((np.eye(nodes), np.log1p(hops), np.log1p(1000 * prop),
                     np.log1p(1000 * prop.T)), axis=2)
    return torch.from_numpy(rows.astype(np.float64)), torch.from_numpy(cols)


def _draw(logits, choices, forced, rng, distributions):
    """Sorted choices keep KL aligned. Gumbel-max samples from the recorded law."""
    logprobs = logits.log_softmax(0)
    if not np.isfinite(logprobs.detach().numpy()).all():
        raise FloatingPointError("non-finite categorical log probability")
    distributions.append(logprobs)
    if forced is None:
        at = int((logprobs.detach().numpy() + rng.gumbel(size=len(choices))).argmax())
    else:
        at = int(np.searchsorted(choices, forced))
        if at == len(choices) or choices[at] != forced:
            raise ValueError("recorded choice outside current support")
    return int(choices[at]), logprobs[at]


class Actor(nn.Module):
    """CPU float64. The worker sets the process's torch thread count to one."""

    def __init__(self):
        super().__init__()
        # One batched element projection per physical refresh. The key bank is
        # shared by every association score in the interval, including backward.
        self.elements = nn.Linear(64, 32 + 32 + 32 + 16 + 16)
        self.slot = nn.Embedding(3, 32)
        self.relation = nn.Linear(32, 8)
        self.init_hidden = nn.Linear(64 + 16, 128)
        self.context = nn.Linear(128 + 16, 32 + 32)
        self.local = nn.Linear(32 + 16 + 16 + 4, 32)
        self.gru = nn.GRUCell(4 * 32 + 4 + 8, 128)
        # Physical cost contrast reads no policy-dependent hidden state. This
        # keeps the actor score exact even with a detached predicted cost.
        self.value = nn.Sequential(nn.Linear(4 * 64 + 4 + 8 + 8 + 8, 64),
                                   nn.SiLU(), nn.Linear(64, 1))
        self.policy = nn.Sequential(nn.Linear(4 * 32 + 4 + 8 + 32 + 1, 64),
                                    nn.SiLU(), nn.Linear(64, 1, bias=False))
        self.double()

    def roll(self, obs, encode, seed, prefix=None, replay=None):
        """prefix=(trace, k) reproduces groups [0,k), sampling independently after k."""
        if prefix is not None and replay is not None:
            raise ValueError("prefix and replay are mutually exclusive")
        cover = Cover(obs)
        i, n = cover.x.shape
        size = i * n
        count = (size + 3) // 4
        rng = np.random.default_rng(seed)
        if prefix is None and replay is None:
            order = rng.permutation(size).astype(np.int32)
            noise = rng.standard_normal(16)
            fixed, given = 0, ()
        else:
            source, fixed = (replay, count) if replay is not None else prefix
            fixed = index(fixed)
            given = source["groups"]
            order = np.asarray(source["order"], dtype=np.int32).copy()
            noise = np.asarray(source["noise"], dtype=np.float64).copy()
            if (not 0 <= fixed <= count or len(given) < fixed or
                    (replay is not None and len(given) != count) or
                    not np.array_equal(np.sort(order), np.arange(size)) or
                    noise.shape != (16,) or not np.isfinite(noise).all()):
                raise ValueError("invalid auxiliary trace")
        groups, logp, dist, q, snapshots, qinput = [], [], [], [], [], []
        available = np.ones(size, dtype=bool)
        cursor = 0
        z = torch.from_numpy(noise)
        row_rel, col_rel = _relations(obs, i, n)
        stage_mem = z.new_zeros((i, 16))
        node_mem = z.new_zeros((n, 16))
        cap = np.maximum(np.column_stack((obs["ram"], obs["ssd"])), 1.e-12)
        need = np.column_stack((obs["r"], obs["s"]))
        pinned = np.asarray(obs.get("pinned", np.zeros_like(cover.x)), dtype=bool)
        refresh = [j * count // 8 for j in range(8)]
        for t in range(count):
            if t in refresh:
                snapshot = cover.x.copy()
                snapshots.append(snapshot)
                with torch.no_grad():
                    raw = encode(snapshot).detach().to(z).reshape(size, 64)
                    if raw.is_inference():
                        raw = raw.clone()
                query, key, feature, write0, write1 = self.elements(raw).tanh().split(
                    (32, 32, 32, 16, 16), dim=1)
                key = key.contiguous()
                if t == 0:
                    hidden = self.init_hidden(torch.cat((raw.mean(0), z))).tanh()
            ctx, control = self.context(torch.cat((hidden, z))).chunk(2)
            while not available[order[cursor]]:
                cursor += 1
            anchor = int(order[cursor])
            width = min(4, size - 4 * t)
            old, forced = given[t] if t < fixed else (None, None)
            if t < fixed:
                if len(old) != width or old[0] != anchor:
                    raise ValueError("recorded anchor or group size inconsistent")
                forced = index(forced)
            group = [anchor]
            available[anchor] = False
            terms = []
            # Sum context over all elements already drawn into this group.
            # Matrix-vector products never gather or copy an E x 32 key bank.
            accum = ctx
            row_sum = col_sum = 0.
            for slot in range(width - 1):
                pos = group[-1]
                a, b = divmod(pos, n)
                accum = accum + query[pos] + torch.cat((stage_mem[a], node_mem[b]))
                row_sum = row_sum + row_rel[a]
                col_sum = col_sum + col_rel[b]
                vector = (accum / (slot + 1) + self.slot.weight[slot]).tanh()
                rw, cw = self.relation(vector).chunk(2)
                row_score = (row_sum @ rw) / (slot + 1) + stage_mem @ vector[:16] / 4
                col_score = (col_sum @ cw) / (slot + 1) + node_mem @ vector[16:] / 4
                score = ((key @ vector).view(i, n) / (32 ** .5)
                         + row_score[:, None] + col_score[None, :])
                choices = np.flatnonzero(available)
                scores = score.flatten().index_select(0, torch.from_numpy(choices))
                target = index(old[slot + 1]) if old is not None else None
                chosen, term = _draw(scores, choices, target, rng, dist)
                group.append(chosen)
                terms.append(term)
                available[chosen] = False

            legal = np.flatnonzero(cover.mask(group))
            if not len(legal):
                raise ValueError("no feasible completion for deployment")
            # Charge a protected copy only once. For slots at the same node,
            # each post-action room includes ALL selected elements at that node.
            stage, node = np.divmod(group, n)
            room = cover.room.T[node] / cap[node]
            debit = need[stage] * (~pinned[stage, node])[:, None] / cap[node]
            together = (node[:, None] == node).astype(np.float64)
            bits = _BITS[:, :width]
            after = room - together @ (bits[:, :, None] * debit)
            # A short final group uses zero-padded slots, including its bits.
            pad = 4 - width
            after4 = np.zeros((16, 4, 2))
            after4[:, :width] = after
            changes = torch.from_numpy(after4.reshape(16, 8))
            bits4 = torch.from_numpy(_BITS * (np.arange(4) < width))
            sign = torch.from_numpy(2 * bits - 1)
            resources = torch.from_numpy(np.column_stack((room, debit)))
            occupied = torch.from_numpy((cover.x[stage] == 1).sum(1) / n)
            unknown = torch.from_numpy((cover.x[stage] == -1).sum(1) / n)
            # Preserve each field's slot positions in the final short group.
            summary = torch.cat((nn.functional.pad(resources[:, :2].flatten(), (0, 2 * pad)),
                                 nn.functional.pad(occupied, (0, pad)),
                                 nn.functional.pad(unknown, (0, pad))))
            physical = sign[:, :, None] * raw[group]
            mode = self.local(torch.cat((feature[group], stage_mem[stage],
                                         node_mem[node], resources), dim=1)).tanh()
            local = sign[:, :, None] * mode
            if pad:
                physical = nn.functional.pad(physical, (0, 0, 0, pad))
                local = nn.functional.pad(local, (0, 0, 0, pad))
            value_input = torch.cat((physical.flatten(1), bits4, changes,
                                     summary.expand(16, -1)), dim=1)
            costs = self.value(value_input)
            action = torch.cat((local.flatten(1), bits4, changes), dim=1)
            scores = self.policy(torch.cat((action, control.expand(16, -1),
                                            costs.detach()), dim=1)).flatten()
            code, term = _draw(scores[legal], legal, forced, rng, dist)
            logp.append(sum(terms, term))
            q.append(costs[code, 0])
            qinput.append(value_input[code].clone())
            groups.append((tuple(group), code))
            cover.commit(group, code)
            if t + 1 < count:
                hidden = self.gru(action[code], hidden)
                take = torch.from_numpy(bits[code].astype(bool))[:, None]
                write = torch.where(take, write1[group], write0[group])
                stage_mem = stage_mem.index_add(0, torch.from_numpy(stage), write / n ** .5)
                node_mem = node_mem.index_add(0, torch.from_numpy(node), write / i ** .5)
        return dict(trace=dict(order=order, noise=noise, groups=groups),
                    logp=torch.stack(logp), x=cover.x.astype(np.int32),
                    dist=dist, q=torch.stack(q), snapshots=snapshots, qinput=torch.stack(qinput))
