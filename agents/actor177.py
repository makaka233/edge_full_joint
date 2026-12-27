"""REBUILD177. A single autoregressive policy on feasible node subsets.

The real path is row zero. Four independent model paths each fork at an
action-independent random node index. Branches share only the earlier prefix.
"""
import numpy as np
import torch
from torch import nn
from agents.legal177 import Legal


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.SiLU(), nn.Linear(h, o))


def tensor(v):
    return torch.as_tensor(np.asarray(v), dtype=torch.float32)


def state_batch(states):
    return {k: tensor(np.stack([s[k] for s in states])) for k in states[0]}


def anatomy(s):
    st, nd, link = map(tensor, (s['stages'], s['nodes'], s['links']))
    rte = tensor(s['routes'])
    hist, carry = tensor(s['history']), tensor(s['carry'])
    valid = tensor(s['valid'])
    types = st[:, 0].long()
    origin = hist.permute(2, 1, 0)[types]
    freq = origin.sum((1, 2))/valid.sum().clamp_min(1)
    cpu = nd[:, 0]
    bw = link[:, 2]
    trans = (rte / bw).sum(-1)
    obligations = carry[..., 1] + carry[..., 3]
    queue = obligations.sum(0)
    # Directed path pressure remains source/destination specific.
    through = rte @ torch.log1p(queue[32:])
    in_rate = origin.sum(-1)/valid.sum().clamp_min(1)
    path = in_rate @ trans
    cnt = in_rate @ through
    prev = tensor(s['previous'])
    def stage(a):
        return a[:, None].expand(-1, 32)
    def node(a):
        return a[None].expand(22, -1)
    attrs = [
        stage(st[:, 1]/2), stage(st[:, 2]/3), stage(st[:, 3]),
        stage(st[:, 4]/100), stage(st[:, 5]/100),
        stage(st[:, 6]/32), stage(st[:, 7]/512),
        node(cpu/32), node(nd[:, 1]/32), node(nd[:, 2]/512),
        stage(torch.log1p(freq)), stage(tensor(s['alpha'])[types]),
        stage(tensor(s['beta'])[types]), prev,
        torch.log1p(obligations[:, :32]), node(torch.log1p(queue[:32])),
        torch.log1p(cnt), path*st[:, 4:5], torch.log1p(in_rate),
        stage(freq*st[:, 3])/cpu, stage(st[:, 6])/nd[:, 1],
        stage(st[:, 7])/nd[:, 2], node(trans.mean(0)*100),
        node(trans.mean(1)*100), node(torch.asinh(tensor(s['residual'])[:32])),
    ]
    raw = torch.cat([torch.log1p(origin), valid.expand_as(origin),
                     torch.stack(attrs, -1)], -1)
    return raw, trans, through, freq


class Actor177(nn.Module):
    def __init__(self):
        super().__init__()
        self.identity = nn.Parameter(torch.randn(22, 12)*.12)
        self.place = nn.Parameter(torch.randn(32, 8)*.12)
        self.encode = mlp(73+20, 64, 32)
        # Pair-specific readouts preserve independent tendencies at all 704 sites.
        self.offset = nn.Parameter(torch.zeros(22, 32))
        self.ctx = mlp(32*5+16, 48, 24)
        self.linear = nn.Linear(24, 1)
        self.cross = nn.Linear(24, 16)
        self.subset = mlp(22, 32, 16)
        self.resource = mlp(4+22, 32, 16)
        self.read = nn.Linear(16, 1)
        for m in (self.linear, self.cross, self.read):
            nn.init.normal_(m.weight, std=.025)
            nn.init.zeros_(m.bias)

    def prepare(self, s, order):
        raw, path, busy, freq = anatomy(s)
        identity = self.identity[:, None].expand(-1, 32, -1)
        place = self.place[None].expand(22, -1, -1)
        enc = self.encode(torch.cat([raw, identity, place], -1))
        st, nd = tensor(s['stages']), tensor(s['nodes'])
        feasible = (st[:, None, 6:] <= nd[None, :, 1:]).all(-1).float()
        # Remaining opportunities distinguish unset entries from actual zeros.
        remain = feasible[:, order].flip(1).cumsum(1).flip(1)-feasible[:, order]
        adj = (st[1:, 0] == st[:-1, 0]).float()
        pre, post = torch.cat([torch.zeros(1), adj]), torch.cat([adj, torch.zeros(1)])
        carry = tensor(s['carry'])
        # Keep the 22 contributions to each resource before any pooling.
        per = (carry[:, :, 1]+carry[:, :, 3]).T
        res = torch.cat([per.sum(1, keepdim=True)/7200, torch.log1p(per.sum(1, keepdim=True)),
                         torch.cat([nd[:, 0]/32, tensor(s['links'])[:, 2]/4000])[:, None],
                         (torch.arange(136)<32).float()[:, None], torch.log1p(per)], 1)
        traffic = self.resource(res)
        # For each stage and destination, expose pressure on every possible inbound route.
        edge = tensor(s['routes']) @ traffic[32:]
        link_info = torch.einsum('ios,ojd->ijd', raw[:, :, :24], edge) / 240
        base = self.read(traffic[:32][None]+link_info).squeeze(-1)
        return enc, path, busy, freq, st, nd, remain, pre, post, base

    def scores(self, data, k, j, picked, options):
        enc, path, busy, freq, st, nd, remain, pre, post, base = data
        num = picked.sum(-1)
        count = num.clamp_min(1)
        chosen = (picked.transpose(0, 1) @ enc).transpose(0, 1)/count[..., None]
        upstream = chosen.roll(1, 1)*pre[None, :, None]
        downstream = chosen.roll(-1, 1)*post[None, :, None]
        here = enc[:, j].expand_as(chosen)
        # All selected locations enter the joint context, including other services.
        joint = chosen.mean(1, keepdim=True).expand_as(here)
        left = remain[:, k].expand_as(num)
        incoming = picked.roll(1, 1)*pre[None, :, None]
        outgoing = picked.roll(-1, 1)*post[None, :, None]
        src, dst = incoming.sum(2).clamp_min(1), outgoing.sum(2).clamp_min(1)
        pressure = (freq*st[:, 3]/nd[j, 0]).expand_as(num)
        extra = torch.stack([
            torch.log1p(num), (num==0).float(), torch.log1p(left), (left==0).float(),
            pressure/(1+num), pressure, (picked @ nd[:, 0])/100,
            (incoming @ path[:, j])*st[:, 4]/src, (outgoing @ path[j])*st[:, 5]/dst,
            (incoming @ busy[:, j])/src, (outgoing @ busy[j])/dst,
            (picked @ path[j])*100/count,
            (incoming @ nd[:, 0])/100, (outgoing @ nd[:, 0])/100,
            torch.log1p(incoming.sum(-1)), torch.log1p(outgoing.sum(-1))
        ], -1)
        ctx = self.ctx(torch.cat([here, chosen, upstream, downstream, joint, extra], -1))
        linear = self.linear(ctx).squeeze(-1)+self.offset[:, j]+base[:, j]
        # Non-additive score on the whole 22-bit subset with per-prefix coefficients.
        cross = self.cross(ctx).mean(1)
        features = self.subset(options)
        logits = linear @ options.T + cross @ features.T
        return 24*torch.tanh(logits/24)

    def path(self, s, seed, pairs=4, record=None, old=None):
        """Sample or teacher-force paths. Replay indices, order, fork times and masks."""
        rng = np.random.default_rng(int(seed))
        order = rng.permutation(32) if record is None else record['order']
        forks = rng.integers(0, 32, pairs) if record is None else record['forks']
        b = 1 + 2*len(forks)
        data = self.prepare(s, order)
        space = Legal(s['stages'], s['nodes'])
        layout = np.zeros((b, 22, 32), dtype=np.uint8)
        ids, scores, infos, free, kls = [], [], [], [], []
        ref = old.prepare(s, order) if old is not None else None
        for k, j in enumerate(order):
            opts = space.options(int(j))
            possible = space.mask(order, k, layout.any(-1))
            if not possible.any(1).all():
                raise ArithmeticError('no legal continuation')
            before, options = tensor(layout), tensor(opts.astype(np.float32))
            mask = torch.as_tensor(possible)
            def dist(net, context):
                logits = net.scores(context, k, int(j), before, options)
                return logits.masked_fill(~mask, -torch.inf).log_softmax(1)
            lp = dist(self, data)
            if ref is not None:
                with torch.no_grad():
                    orig = dist(old, ref)
                    kls.append((orig.exp()*(orig-lp).masked_fill(~mask, 0)).sum(1))
            if record is None:
                # Independent Gumbels, including independent suffix draws after a fork.
                idx = (lp.detach().numpy()+rng.gumbel(size=lp.shape)).argmax(1)
                linked = np.flatnonzero(k < forks)
                idx[1+len(forks)+linked] = idx[1+linked]
            else:
                idx = record['ids'][:, k]
            if not possible[np.arange(b), idx].all():
                raise ArithmeticError('illegal recorded choice')
            layout[:, :, j] = opts[idx]
            ids.append(idx)
            scores.append(lp[torch.arange(b), idx])
            infos.append(-(lp.detach().exp()*lp.detach().masked_fill(~mask, 0)).sum(1))
            free.append(possible.sum(1))
        if record is not None and not np.array_equal(layout, record['x']):
            raise ValueError('replay layout mismatch')
        return dict(x=layout, order=order, forks=forks, ids=np.stack(ids,1),
                    lp=torch.stack(scores, 1), entropy=torch.stack(infos,1),
                    legal_count=np.stack(free,1),
                    kl=torch.stack(kls, 1) if kls else None)
