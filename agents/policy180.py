"""REBUILD180. Joint stochastic placement with resource and route attention."""
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from agents.policy178 import make_inputs, logsoftmax, ROUTE_FIELDS
from agents.reach178 import Reach

S, N = 22, 32
FIELDS = (*ROUTE_FIELDS, 'uniform_cpu_delta', 'next_execution', 'execution_gain')
D = len(FIELDS)
SIGMA = .45


def tensor(a):
    return torch.as_tensor(a, dtype=torch.float32)


def block(a, b, c):
    return nn.Sequential(nn.Linear(a, b), nn.SiLU(), nn.Linear(b, c))


def features(s, prev):
    f = make_inputs(s, prev)
    # Physical route o->j. Preserve edge IDs until the shared event encoder.
    f['edge_time'] = f['r'] / s['links'][:, 2]
    f['residual_wire'] = np.log1p(f['r'] @ s['residual'][64:])
    return f


class Attention(nn.Module):
    """Two heads on dense directed graphs, with learned edge-conditioned weights."""

    def __init__(self, width, edge):
        super().__init__()
        self.qkv = nn.Linear(width, 48, bias=False)
        self.bias = block(edge, 12, 2)

    def forward(self, x, edge):
        batch, n, _ = x.shape
        q, k, v = self.qkv(x).reshape(batch, n, 3, 2, 8).permute(2, 0, 3, 1, 4)
        score = (q @ k.transpose(-2, -1)) / math.sqrt(8)
        score = score + self.bias(edge).permute(0, 3, 1, 2)
        return (score.softmax(-1) @ v).transpose(1, 2).reshape(batch, n, 16)


class Actor(nn.Module):
    def __init__(self, variant='gat'):
        super().__init__()
        if variant not in ('gat', 'plain'):
            raise ValueError(variant)
        self.variant = variant
        self.register_buffer('temperature', torch.tensor(1., dtype=torch.float64))
        self.stage = nn.Parameter(torch.randn(S, 8) * .06)
        self.host = nn.Parameter(torch.randn(N, 8) * .06)
        self.individual = nn.Parameter(torch.randn(S, N) * .006)
        self.base = nn.Parameter(torch.randn(D) * .015)
        self.events = block(10, 24, 8)
        self.cells = block(74+16+16, 64, 32)
        self.route = Attention(32, 8+4)
        self.compete = Attention(32, 4)
        self.mix = block(64, 48, 32)
        self.state = block(32, 32, D)
        self.site = block(32, 24, 4)
        self.job = block(32, 24, 1)
        for head in [self.site, self.job, self.state]:
            nn.init.normal_(head[-1].weight, std=.015)
            nn.init.zeros_(head[-1].bias)

    def set_temperature(self, t):
        if not math.isfinite(t) or t <= 0:
            raise ValueError('temperature')
        self.temperature.fill_(t)

    def forward(self, f):
        # Shared encoders operate independently on all 2992 stage/resource
        # coordinates. Access times remain in the objective and demand history.
        u = self.events(tensor(f['resource']))
        r = tensor(f['r'])
        od = tensor(f['od'])
        freq = tensor(f['weights'])
        src = od.sum(2)
        src = src / src.sum(1, keepdim=True).clamp_min(1)
        incoming = ((src+freq) @ r.reshape(N, -1)).reshape(S, N, 104)
        hist = tensor(f['raw'])
        x = torch.cat([hist, self.stage[:, None].expand(S, N, 8),
                       self.host[None].expand(S, N, 8), u[:, :N],
                       torch.bmm(incoming, u[:, N:])], -1)
        c = self.cells(x)
        if self.variant == 'gat':
            # Destination queries all origins including itself, per stage.
            wire = torch.einsum('ije,sea->sjia', r, u[:, N:])
            time = tensor(f['travel'].T*1000).expand(S, N, N)
            residual = tensor(f['residual_wire'].T).expand(S, N, N)
            edge = torch.cat([wire, torch.stack([time, residual, torch.log1p(od.transpose(1, 2)),
                              freq[:, None, :].expand(S, N, N)], -1)], -1)
            neigh = self.route(c, edge)
            # All stages on a host compete. Directed adjacency is a feature,
            # not a mask on cross-service dependence.
            st = f['st']
            same = st[:, None, 0] == st[None, :, 0]
            offset = st[:, None, 1] - st[None, :, 1]
            local = tensor(np.stack([same, same & (offset == 1), same & (offset == -1),
                                     np.eye(S)], -1)).expand(N, S, S, 4)
            rivals = self.compete(c.transpose(0, 1), local).transpose(0, 1)
        else:
            # Paired ablation: same initialization, non-attentive pooling.
            neigh = c[:, :, :16].mean(1, keepdim=True).expand(S, N, 16)
            rivals = c[:, :, 16:].mean(0, keepdim=True).expand(S, N, 16)
        h = c + self.mix(torch.cat([c, neigh, rivals], -1))
        coeff = self.site(h)
        return (self.base + self.state(h.mean((0, 1))),
                coeff[..., 0] + self.individual, self.job(h.mean(1)).squeeze(-1),
                coeff[..., 1:])

    @torch.no_grad()
    def draw(self, s, seed, prev=None, sign=1, record=None, *, categorical_seed=None, cache_physical=False):
        f = features(s, prev)
        mu, sites, jobs, interact = [v.double().numpy() for v in self(f)]
        t = float(self.temperature)
        sigma = SIGMA*t
        rng = np.random.default_rng(int(seed))
        z = (mu + sign*sigma*rng.standard_normal(D) if record is None
             else np.asarray(record['z']))
        if categorical_seed is not None:
            rng = np.random.default_rng(int(categorical_seed))
        logz = float(-.5*np.square((z-mu)/sigma).sum()-D*math.log(sigma*math.sqrt(2*math.pi)))
        st, nd, travel = f['st'], f['nd'], f['travel']
        cpu = nd[:, 0]
        freq = f['volume']
        demand = freq*st[:, 3]
        inp, out = st[:, 4:5], st[:, 5:6]
        exec_time = travel[None]*inp[:, :, None] + st[:, 3:4, None]/cpu
        origin = np.where((freq > 0)[:, None], f['weights'], 1./N)
        space = Reach(st, nd)
        x = np.zeros((S, N), np.uint8)
        size = np.zeros(S)
        capacity = np.zeros(S)
        required = np.zeros((S, N, 104), bool)
        overlap = np.zeros((S, N, N))
        gain = np.zeros_like(overlap)
        gain_exec = np.zeros_like(overlap)
        best_in = np.zeros((S, N))
        best_out = np.zeros_like(best_in)
        best_exec = np.zeros_like(best_in)
        basic = (jobs + z[5]*demand/24 + z[6]*freq*st[:, 4]/2000 +
                 z[7]*st[:, 6]/24 + z[8]*st[:, 7]/384)
        static = sites + z[9]*cpu/24 + z[11]*travel.mean(0)*2000 + z[20]*f['old']
        actions, logp, entropy, choices = [], [], [], []
        ds, dj, di = np.zeros_like(sites), np.zeros_like(jobs), np.zeros_like(interact)
        for k in range(S*N+1):
            mask = space.allowed(x)
            valid = mask.sum(1)
            stop = bool(np.all(size > 0))
            choices.append(int(valid.sum()) + int(stop))
            stage = (basic + z[0]*size + z[1]*np.log1p(size) + z[2]*capacity/24 +
                     z[3]*demand/(24+capacity) + z[4]*(size == 0) + z[21]*np.log1p(valid))
            sl = np.full(S+1, -np.inf)
            count = np.count_nonzero(valid)
            if count:
                cond = logsoftmax(np.where(valid, stage/t, -np.inf))
                sl[:S] = cond + math.log(count)
            if stop:
                sl[S] = z[22]/t
            if not count and not stop:
                raise RuntimeError('infeasible input')
            ls = logsoftmax(sl)
            i = (int((ls+rng.gumbel(size=S+1)).argmax()) if record is None
                 else int(record['actions'][k])//N)
            finite = np.isfinite(ls)
            ent = -np.dot(np.exp(ls[finite]), ls[finite])
            if i == S:
                if not stop:
                    raise ValueError('illegal stop')
                actions.append(S*N)
                logp.append(ls[S])
                entropy.append(ent)
                break
            if not 0 <= i < S or not valid[i]:
                raise ValueError('illegal stage')
            dj -= np.exp(cond)
            dj[i] += 1
            # Only the sampled stage needs a conditional location distribution.
            pos = x / np.maximum(1., size[:, None])
            src = pos[i-1] if f['pre'][i] else np.zeros(N)
            dst = pos[i+1] if f['post'][i] else np.zeros(N)
            source = src if src.any() else origin[i]
            near_in = best_out[i-1] if f['pre'][i] else np.zeros(N)
            near_out = best_in[i+1] if f['post'][i] else np.zeros(N)
            successor = best_exec[i+1] if f['post'][i] else np.zeros(N)
            load = (demand @ pos) / cpu
            # Uniform dispatch is a feature only. The actual scheduler is unchanged.
            add = demand[i]/((size[i]+1)*cpu)
            incremental = 2*load*add + add*add
            cross = source @ overlap[i]
            improve = source @ gain[i]
            dyn = np.stack((load, near_in*inp[i]*20, near_out*out[i]*20), -1)
            loc = (static[i] + z[10]*load + z[12]*x.sum(0)/3 +
                   (z[13]*improve + z[14]*(src@travel) + z[16]*cross + z[18]*near_in)*inp[i]*20 +
                   (z[15]*(dst@travel.T) + z[19]*near_out)*out[i]*20 +
                   z[17]*(pos[i]@travel)*1000 + z[23]*incremental +
                   z[24]*successor*20 + z[25]*(source@gain_exec[i])*20 +
                   (dyn*interact[i]).sum(1))
            ll = logsoftmax(np.where(mask[i], loc/t, -np.inf))
            j = (int((ll+rng.gumbel(size=N)).argmax()) if record is None
                 else int(record['actions'][k])%N)
            if not mask[i, j]:
                raise ValueError('illegal host')
            diff = -np.exp(ll)
            diff[j] += 1
            ds[i] += diff
            di[i] += diff[:, None]*dyn
            actions.append(i*N+j)
            logp.append(ls[i]+ll[j])
            entropy.append(ent-np.dot(np.exp(ll[mask[i]]), ll[mask[i]]))
            x[i, j] = 1
            if not size[i]:
                required[i] = f['r'][:, j].astype(bool)
                best_in[i], best_out[i] = travel[:, j], travel[j]
                best_exec[i] = exec_time[i, :, j]
            else:
                required[i] &= f['r'][:, j].astype(bool)
                best_in[i] = np.minimum(best_in[i], travel[:, j])
                best_out[i] = np.minimum(best_out[i], travel[j])
                best_exec[i] = np.minimum(best_exec[i], exec_time[i, :, j])
            overlap[i] = np.einsum('oe,oje->oj', required[i], f['edge_time'])
            gain[i] = np.maximum(0., best_in[i, :, None]-travel)
            gain_exec[i] = np.maximum(0., best_exec[i, :, None]-exec_time[i])
            size[i] += 1
            capacity[i] += cpu[j]
        if not actions or actions[-1] != S*N or not np.isfinite(logp).all() or not math.isfinite(logz):
            raise RuntimeError('invalid probability')
        if record is not None and (not np.array_equal(record['x'], x) or
                                   not np.array_equal(record['actions'], actions)):
            raise RuntimeError('replay differs')
        return dict(x=x, z=z, logz=logz, logp=np.asarray(logp), actions=np.asarray(actions),
                    choices=np.asarray(choices), forced=(choices[-1] == 1),
                    entropy=np.asarray(entropy), dz=(z-mu)/sigma**2, ds=ds/t, dj=dj/t, di=di/t)

    def score(self, s, prev, a):
        outs = self(features(s, prev))
        return sum((v*tensor(a[key])).sum() for v, key in zip(outs, ('dz', 'ds', 'dj', 'di')))


def load_actor(checkpoint):
    state = torch.load(Path(checkpoint), map_location='cpu', weights_only=True)
    net = Actor(state['variant'])
    net.load_state_dict(state['net'])
    return net.eval().requires_grad_(False)
