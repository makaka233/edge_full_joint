"""Parallel maps from a full Gaussian latent to one feasible placement.

The only ordering operations are tensor ranks and prefix reductions. No cell
depends on a previously committed bit. Storage, not CPU, defines eligibility.
"""
from __future__ import annotations

import torch
from torch import nn

from simulation.reward import RAM_STAGE, SSD_STAGE, RAM_NODE, SSD_NODE


class ParallelPlacement(nn.Module):
    def __init__(self, stage=None, node=None):
        super().__init__()
        if stage is None:
            stage = list(zip(RAM_STAGE, SSD_STAGE))
        if node is None:
            node = list(zip(RAM_NODE, SSD_NODE))
        a, b = (torch.as_tensor(x, dtype=torch.float64).clone() for x in (stage, node))
        if any(t.ndim != 2 or not len(t) or t.shape[1] != 2 or
               not torch.isfinite(t).all() or (t <= 0).any() for t in (a, b)):
            raise ValueError("Expected positive finite RAM and SSD tables")
        self.rows, self.cols = len(a), len(b)
        self.width = 2*self.rows*self.cols + self.rows + self.cols
        fit = (a[:, None, :] <= b).all(-1)
        groups = fit.unique(dim=0)
        groups = groups[groups.sum(1).argsort()]
        if (groups[:-1] & ~groups[1:]).any():
            raise ValueError("Incomparable host sets violate nested coverage")
        member = (fit[:, None, :] == groups).all(-1)
        m = member.sum(0).cumsum(0)
        # At most floor((rows - remaining_singletons)/2) hosts are
        # occupied by shared witnesses, including in the most restricted set.
        if (groups.sum(1) < (self.rows + m)//2).any():
            raise ValueError("Insufficient eligible hosts for parallel coverage proof")
        for name, x in (("stage", a), ("node", b), ("groups", groups), ("member", member.T),
                        ("group_id", member.long().argmax(1))):
            self.register_buffer(name, x, persistent=False)

    def _eligible(self, scores):
        by_host = scores.transpose(-1, -2)
        # [..., host, i, k]. Every stage scoring at least i contributes fully.
        weight = (1 + (by_host.unsqueeze(-2) - by_host.unsqueeze(-1))).clamp_(0, 1)
        load = weight @ self.stage
        return (scores > 0) & (load <= self.node[:, None, :] + 1e-9).all(-1).transpose(-1, -2)

    def _coverage(self, u, alpha, beta):
        acceptable = self._eligible(u)
        preferred = u.masked_fill(~acceptable, -torch.inf).argmax(-1)
        host = torch.arange(self.cols, device=u.device)
        votes = (preferred[..., None] == host) & acceptable.any(-1, keepdim=True)
        shared = votes.sum(-2) >= 2
        together = votes & shared.unsqueeze(-2)
        return self._match(together, alpha, beta)

    def _match(self, together, alpha, beta):
        shared = together.any(-2)
        single = ~together.any(-1)

        # Within-group singleton rank. Rank ties break by original index.
        order = alpha.argsort(descending=True, stable=True)
        rank = order.argsort()
        before = rank.unsqueeze(-2) <= rank.unsqueeze(-1)
        peers = self.group_id[:, None] == self.group_id
        r = (before & peers & single.unsqueeze(-2)).sum(-1)

        # Prefix matching in decreasing beta order. For each prefix of
        # hosts, F_g = Q_g + min(0, min_{l<=g}(C_l-Q_l)), Q_g=sum_{k<=g} q_k.
        q = (single.unsqueeze(-2) & self.member).sum(-1)
        total = q.cumsum(-1).unsqueeze(-1)
        pos = beta.argsort(descending=True, stable=True)
        free = self.groups & ~shared.unsqueeze(-2)
        c = free.gather(-1, pos.unsqueeze(-2).expand_as(free)).cumsum(-1)
        f = total + (c-total).cummin(-2).values.clamp_max(0)
        d = f.diff(dim=-2, prepend=torch.zeros_like(f[..., :1, :]))
        prefixes = d.index_select(-2, self.group_id)
        hit = (prefixes == r[..., None]) & (r[..., None] > 0)
        hit &= prefixes.diff(dim=-1, prepend=torch.zeros_like(prefixes[..., :1])) > 0
        placed = hit.gather(-1, pos.argsort().unsqueeze(-2).expand_as(hit))
        witness = together | (single[..., None] & placed)
        if not (witness.sum(-1) == 1).all():
            raise RuntimeError("Coverage invariant failed")
        return witness

    def _scores(self, latent):
        if (latent.ndim < 1 or latent.shape[-1] != self.width or
                not torch.isfinite(latent).all()):
            raise ValueError("Invalid placement latent")
        n = self.rows*self.cols
        u, a, b, v = latent.double().split([n, self.rows, self.cols, n], dim=-1)
        shape = (*latent.shape[:-1], self.rows, self.cols)
        witness = self._coverage(u.reshape(shape), a, b)
        z = torch.where(witness, 4., 2*v.reshape(shape).tanh())
        return witness, z

    @torch.no_grad()
    def forward(self, latent):
        witness, z = self._scores(latent)
        output = self._eligible(z)
        if (witness & ~output).any():
            raise RuntimeError("Storage invariant failed")
        return output


class ResidualPlacement(ParallelPlacement):
    """D02: retain D01 coverage, compete only for actual residual storage.

    For each host the positive, individually feasible extras form one ordered
    list. Take its feasible prefix with a parallel scan in both resources.
    A rejected element of that list cannot be skipped to backfill capacity.
    """

    @torch.no_grad()
    def forward(self, latent):
        witness, scores = self._scores(latent)
        base = witness.transpose(-1, -2)
        residual = self.node - base.double() @ self.stage
        if (residual < -1e-9).any():
            raise RuntimeError("Infeasible coverage")
        available = residual.unsqueeze(-2) + 1e-9
        fits = (self.stage <= available).all(-1)
        priority = scores.transpose(-1, -2)
        active = ~base & fits & (priority > 0)
        # Equal priorities use the stage index. Excluded entries contribute
        # zero even if their priority would otherwise block an entire host.
        order = priority.argsort(dim=-1, descending=True, stable=True)
        compete = active.gather(-1, order)
        prefix = (self.stage[order] * compete.unsqueeze(-1)).cumsum(-2)
        accepted = compete & (prefix <= available).all(-1)
        extras = torch.zeros_like(active).scatter_(-1, order, accepted)
        return (base | extras).transpose(-1, -2).contiguous()


class VotePlacement(ResidualPlacement):
    """D05. Prefer one feasible host per stage. Charge only actual votes.

    Hosts with multiple accepted voters are reserved first. For distinct
    singleton hosts each lock can only consume slack in a nested fit group.
    Check ALL lock prefixes in parallel, then match the remaining stages.
    """

    def _locks(self, u):
        fit = self.groups[self.group_id]
        best, host = u.masked_fill(~fit, -torch.inf).max(-1)
        votes = host[..., None] == torch.arange(self.cols, device=u.device)
        priority = u.transpose(-1, -2)
        voters = votes.transpose(-1, -2)
        order = priority.masked_fill(~voters, -torch.inf).argsort(descending=True, stable=True)
        actual = voters.gather(-1, order)
        load = (self.stage[order] * actual[..., None]).cumsum(-2)
        accept = actual & (load <= self.node[:, None, :] + 1e-9).all(-1)
        reserved = torch.zeros_like(actual).scatter_(-1, order, accept).transpose(-1, -2)
        shared = reserved.sum(-2) >= 2
        together = reserved & shared.unsqueeze(-2)
        solo = reserved.any(-1) & ~together.any(-1)
        # For each set E_g, slack = available hosts minus remaining stages
        # whose allowed set is contained in E_g. A lock on host j consumes
        # 1[j in E_g] - 1[group(i) <= g]. It is always zero or one.
        need = (~together.any(-1).unsqueeze(-2) & self.member).sum(-1).cumsum(-1)
        slack = (self.groups & ~shared.unsqueeze(-2)).sum(-1) - need
        g = torch.arange(len(self.groups), device=u.device)
        uses = self.groups.T[host] & (self.group_id[:, None] > g)
        indices = best.masked_fill(~solo, -torch.inf).argsort(descending=True, stable=True)
        debit = (uses & solo[..., None]).gather(-2, indices[..., None].expand_as(uses))
        safe = (debit.cumsum(-2) <= slack.unsqueeze(-2)).all(-1)
        lock = safe.gather(-1, indices.argsort()) & solo
        return together | (votes & lock[..., None])

    def _coverage(self, u, alpha, beta):
        return self._match(self._locks(u), alpha, beta)
