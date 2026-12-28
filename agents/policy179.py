"""REBUILD179 joint deployment policy. Physical legality is independent of logits.

The online pass updates one column of the interaction matrix on each addition.
A differentiable pass reconstructs all prefixes by exclusive cumulative sums.
Only observations and the parameter-free physical trace may be cached across
trial policies. Replay always holds the realized latent and path fixed.
"""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from agents.reach178 import Reach

S, N, E, D = 22, 32, 104, 23
STOP = S * N
SIGMA = .45
FIELDS = (
    "multiplicity", "multiplicity_log", "capacity_sum", "demand_per_host",
    "coverage_gap", "compute_intensity", "input_intensity", "memory", "storage",
    "capacity", "placed_work", "accessibility", "occupation", "coverage_delta",
    "previous_distance", "following_distance", "mandatory_wire", "separation",
    "nearest_previous", "nearest_following", "previous_location", "availability", "stop",
)


def _block(a, b, c):
    return nn.Sequential(nn.Linear(a, b), nn.SiLU(), nn.Linear(b, c))


def _f32(x):
    return torch.as_tensor(x, dtype=torch.float32)


def _weights(a, fallback):
    total = a.sum(-1, keepdims=True)
    return np.divide(a, total, out=np.broadcast_to(fallback, a.shape).copy(), where=total > 0)


def make_inputs(s, prev=None, simple=False):
    """Keep both raw temporal channels and actual previous dispatch by origin."""
    st = np.asarray(s['stages'], np.float64)
    nd = np.asarray(s['nodes'], np.float64)
    types = st[:, 0].astype(int)
    hist = s['history'].transpose(2, 1, 0)
    valid = s['valid']
    rates = hist.sum(-1) / max(1, int(valid.sum()))
    volume = rates.sum(1)[types]
    cpu = nd[:, 0]

    def col(a):
        return np.broadcast_to(a[:, None], (S, N))

    def row(a):
        return np.broadcast_to(a[None], (S, N))

    # The simple control reads aggregate demand and physical sizes only.
    local = [col(st[:, 1]), col(st[:, 2]), col(st[:, 3]), col(st[:, 4]/100),
             col(st[:, 5]/100), col(st[:, 6]/24), col(st[:, 7]/384),
             row(cpu/24), row(nd[:, 1]/24), row(nd[:, 2]/384), col(np.log1p(volume))]
    active = np.ones(D, dtype=bool)
    if not volume.any():
        active[[3, 5, 6, 10]] = False
    f = dict(st=st, nd=nd, types=types, volume=volume, active=active, simple=simple)
    if simple:
        active[[11, 13, 14, 15, 16, 17, 18, 19, 20]] = False
        f['raw'] = _f32(np.stack(local, axis=-1))
        return f

    route = np.asarray(s['routes'], np.float64)
    bandwidth = s['links'][:, 2]
    edge_time = route / bandwidth
    travel = edge_time.sum(-1)
    pre = np.r_[False, types[1:] == types[:-1]]
    post = np.r_[types[:-1] == types[1:], False]
    rate = rates[types]
    weights = rate / np.maximum(volume[:, None], 1.e-8)
    origin = np.where((volume > 0)[:, None], weights, 1./N)
    old = s['previous']
    if not old.any():
        active[20] = False
    carry = s['carry']
    remaining = s['residual']
    time = carry[:, :, 1] + carry[:, :, 3]
    shared = time.sum(0) / 7200.
    if prev is None:
        od = np.zeros((S, N, N))
        dwell = served = np.zeros((S, N+E))
        bins = np.zeros((8, N+E))
        busy = np.zeros(N+E)
        comp = np.zeros((S, N+E, 2))
        columns = np.zeros((N+E, 2), np.int64)
    else:
        od = prev['od']
        v = prev['boundary_dwell']
        dwell = np.c_[v[:STOP].reshape(S, N), v[STOP:2992].reshape(S, E)]
        served = prev['served'] / 7200.
        bins = prev['bins']
        busy = prev['feedback'][2992:3128] / 7200.
        # The two observed competitors vary by resource and time. Sort their
        # labelled measurements together. A measured zero is not a missing value.
        order = np.argsort(prev['columns'], axis=1)
        columns = np.take_along_axis(prev['columns'], order, axis=1).astype(np.int64)
        comp = np.take_along_axis(prev['interference'], order[:, None, :], 2).transpose(1, 0, 2)
    flags = np.full(N+E, int(prev is not None))
    res = np.stack([np.log1p(np.r_[remaining[:N], remaining[2*N:]]),
                    np.log1p(np.r_[remaining[N:2*N], np.zeros(E)]),
                    np.log1p(np.r_[cpu, bandwidth]), np.r_[np.zeros(N), np.ones(E)], flags], -1)
    base = np.concatenate([np.log1p(carry), np.log1p(dwell[:, :, None]), served[:, :, None],
                           np.broadcast_to(busy[None, :, None], (S, N+E, 1)),
                           np.broadcast_to(np.log1p(bins.T), (S, N+E, 8)),
                           np.broadcast_to(res, (S, N+E, 5))], -1)
    sources = _weights(od.sum(2), np.zeros(1))
    source = _weights(weights + sources, np.array([1./N]))
    reaches = (source @ route.reshape(N, -1)).reshape(S, N, E)
    # Expected downstream route incidence using the successor's actual
    # conditional dispatch. Missing origins fall back to its aggregate mix.
    dest = _weights(od[1:].sum(1), np.array([1./N]))
    out = np.zeros_like(reaches)
    out[:-1] = np.einsum('sij,ije->sie', _weights(od[1:], dest[:, None, :]), route)
    out *= post[:, None, None]
    local += [old, col(s['alpha'][types]), col(s['beta'][types]), np.log1p(rate), weights,
              weights @ travel * st[:, 4:5]*10, np.log1p(od.sum(1)), np.log1p(od.sum(2)),
              np.log1p(time[:, :N]), col(st[:, 3]*volume)/cpu, row(np.log1p(shared[:N])),
              np.log1p(dwell[:, :N]), np.log1p(weights @ (route @ shared[N:])),
              row(np.log1p(remaining[:N])), row(np.log1p(remaining[N:2*N]))]
    temporal = np.concatenate([np.log1p(hist), np.broadcast_to(valid, hist.shape)], axis=-1)
    f.update(raw=_f32(np.stack(local, axis=-1)), history=_f32(temporal), old=old,
             links=_f32(reaches), out=_f32(out), source=_f32(source), route=route,
             edge_time=edge_time, travel=travel, pre=pre, post=post, origin=origin,
             event=_f32(base), comp=_f32(np.log1p(comp)), seen=float(prev is not None),
             columns=torch.as_tensor(columns), od=_f32(np.log1p(od.transpose(0, 2, 1))))
    return f


class _Prefix:
    """Exact physical coefficients, with no trainable parameters.

    Every prefix state can be reconstructed from s and the actions so far.
    z is fixed at the recorded draw, including for differentiation and KL.
    """
    def __init__(self, f, z):
        self.f, self.z = f, z
        self.x = np.zeros((S, N), np.uint8)
        st, nd = f['st'], f['nd']
        self.reach = Reach(st, nd)
        self.left = nd[:, 1:].copy()
        self.cpu = nd[:, 0]
        self.amount = np.zeros(S)
        self.power = np.zeros(S)
        self.demand = f['volume'] * st[:, 3]
        self.basic = (z[5]*self.demand/24 + z[6]*f['volume']*st[:, 4]/2000 +
                      z[7]*st[:, 6]/24 + z[8]*st[:, 7]/384)
        self.static = z[9]*self.cpu/24
        if not f['simple']:
            self.static = self.static + z[11]*f['travel'].mean(0)*2000 + z[20]*f['old']
            self.required = np.zeros((S, N, E), bool)
            self.best_in = np.zeros((S, N))
            self.best_out = np.zeros((S, N))
            self.overlap = np.zeros((S, N, N))
            self.gain = np.zeros((S, N, N))

    def info(self):
        mask = self.reach.allowed(self.x)
        valid = mask.sum(1)
        m = int(np.count_nonzero(valid))
        covered = bool(self.amount.min() > 0)
        if not (covered or m):
            raise ValueError('initial resources cannot cover every stage')
        marginal = (self.basic + self.z[0]*self.amount + self.z[1]*np.log1p(self.amount)
                    + self.z[2]*self.power/24 + self.z[3]*self.demand/(24+self.power)
                    + self.z[4]*(self.amount == 0) + self.z[21]*np.log1p(valid))
        return mask, valid, m, covered, marginal

    def location(self, i):
        z, f = self.z, self.f
        mat = self.x / np.maximum(1., self.amount[:, None])
        work = (self.demand @ mat)/self.cpu
        value = z[10]*work + z[12]*self.x.sum(0)/3
        if f['simple']:
            return value + self.static
        st, tr = f['st'], f['travel']
        src = mat[i-1] if f['pre'][i] else np.zeros(N)
        dst = mat[i+1] if f['post'][i] else np.zeros(N)
        source = src if src.sum() else f['origin'][i]
        near_in = self.best_out[i-1] if f['pre'][i] else 0.
        near_out = self.best_in[i+1] if f['post'][i] else 0.
        return (value + self.static[i] + z[17]*(mat[i] @ tr)*1000 +
                (z[13]*(source @ self.gain[i]) + z[14]*(src @ tr) +
                 z[16]*(source @ self.overlap[i]) + z[18]*near_in)*st[i, 4]*20 +
                (z[15]*(dst @ tr.T) + z[19]*near_out)*st[i, 5]*20)

    def add(self, i, j):
        f = self.f
        self.x[i, j] = 1
        self.left[j] -= f['st'][i, 6:8]
        if not f['simple']:
            tr = f['travel']
            if self.amount[i] == 0:
                self.required[i] = f['route'][:, j]
                self.best_in[i] = tr[:, j]
                self.best_out[i] = tr[j]
            else:
                self.required[i] &= f['route'][:, j].astype(bool)
                self.best_in[i] = np.minimum(self.best_in[i], tr[:, j])
                self.best_out[i] = np.minimum(self.best_out[i], tr[j])
            self.overlap[i] = np.einsum('oe,oje->oj', self.required[i], f['edge_time'])
            self.gain[i] = np.maximum(0., self.best_in[i, :, None] - tr)
        self.amount[i] += 1.
        self.power[i] += self.cpu[j]

def _logprob(x):
    maximum = x.max()
    return (x - maximum) - math.log(np.exp(x - maximum).sum())


def _entropy(lp):
    finite = lp[np.isfinite(lp)]
    return -float(np.exp(finite) @ finite)



def _cache(f, order, z, masks, covered, physical, loc, ratios, amounts):
    return dict(f=f, actions=torch.from_numpy(order.copy()), z=torch.from_numpy(z.copy()),
                mask=torch.from_numpy(np.asarray(masks)), covered=torch.from_numpy(np.asarray(covered)),
                physical=torch.from_numpy(np.asarray(physical)), loc=torch.from_numpy(np.asarray(loc)),
                ratios=torch.from_numpy(np.asarray(ratios)), amounts=torch.from_numpy(np.asarray(amounts)))


def _checked(action, cache):
    order = cache['actions'].numpy()
    if (not np.array_equal(order, action['actions']) or
            not np.array_equal(cache['z'].numpy(), action['z']) or
            not np.array_equal(np.bincount(order[:-1], minlength=STOP).reshape(S, N), action['x'])):
        raise ValueError('stale physical path')
    return cache


class Policy(nn.Module):
    """Set policy. Temperature is a checkpointed scalar, never learned by backprop."""
    def __init__(self, simple=False):
        super().__init__()
        self.simple = bool(simple)
        self.interactions = not self.simple
        self.register_buffer('temp', torch.ones((), dtype=torch.float64))
        self.stage_id = nn.Parameter(torch.randn(S, 8)*.06)
        self.res_id = nn.Parameter(torch.randn(N+E, 8)*.06)
        self.base = nn.Parameter(torch.randn(D)*.015)
        self.individual = nn.Parameter(torch.randn(S, N)*.006)
        if not simple:
            self.time = nn.Linear(48, 16)
            self.resource = _block(48, 32, 16)
            self.axis = nn.Linear(192, 48)
            self.norm = nn.LayerNorm(48)
            self.qkw = nn.Linear(48, 34)
        self.cells = _block(27 if simple else 186, 64, 48)
        self.state = _block(48, 32, 23)
        self.site = nn.Linear(48, 1)
        self.job = nn.Linear(48, 1)
        self.dynamic = _block(250, 32, 23).double()
        for head in [self.state[-1], self.site, self.job, self.dynamic[-1]]:
            nn.init.normal_(head.weight, std=.015)
            nn.init.zeros_(head.bias)
        if not simple:
            nn.init.normal_(self.qkw.weight[32:], std=.015)
            nn.init.zeros_(self.qkw.bias)

    @property
    def sigma(self):
        return SIGMA * self.temp

    def forward(self, f):
        a = self.stage_id[:, None].expand(S, N, 8)
        b = self.res_id[None, :N].expand(S, N, 8)
        if self.simple:
            r = a.new_zeros((S, N+E, 16))
            h = self.cells(torch.cat((f['raw'], a, b), -1))
            key = None
        else:
            identity = self.stage_id[f['columns'], :4] * f['seen']
            comp = f['comp'].unsqueeze(-1)
            labelled = torch.cat((comp, identity[None].expand(S, -1, -1, -1),
                                  torch.full_like(comp, f['seen'])), -1).flatten(2)
            event = torch.cat((f['event'], labelled,
                               self.stage_id[:, None].expand(S, N+E, 8),
                               self.res_id[None].expand(S, N+E, 8)), -1)
            r = self.resource(event)
            hist = f['history']
            temporal = torch.cat((hist, F.silu(self.time(hist))), -1)[f['types']]
            incoming = torch.bmm(f['links'], r[:, N:])
            outgoing = torch.bmm(f['out'], r[:, N:])
            x = torch.cat((temporal, f['raw'], a, b, r[:, :N], incoming, outgoing, f['od']), -1)
            c = self.cells(x)
            rows = c.mean(1, keepdim=True)
            pre = rows.roll(1, 0) * _f32(f['pre'])[:, None, None]
            post = rows.roll(-1, 0) * _f32(f['post'])[:, None, None]
            axial = torch.cat((c, pre.expand_as(c), post.expand_as(c),
                               c.mean(0, keepdim=True).expand_as(c)), -1)
            h = self.norm(c + self.axis(axial))
            key = self.qkw(h).flatten(0, 1).double() if self.interactions else None
        return dict(h=h, r=r, key=key, mu=(self.base + self.state(h.mean((0, 1)))).double(),
                    sites=(self.individual + self.site(h).squeeze(-1)).double(),
                    jobs=self.job(h.mean(1)).squeeze(-1).double())

    @torch.no_grad()
    def draw(self, s, seed, prev=None, sign=1, categorical_seed=None, *,
             intervention=None, cache_physical=False):
        """Sample once, or force a prefix and/or use a diagnostic choice hook.

        intervention is for frozen physics probes only. Its optional keys
        are z, actions (flat prefix), and hook(kind, k, stage_or_None, logp,
        sampled) -> None or replacement. A stop value of 1 ends deployment.
        """
        f = make_inputs(s, prev, self.simple)
        enc = self(f)
        mu, h, sites, jobs = (enc[u].double().numpy() for u in ('mu', 'h', 'sites', 'jobs'))
        temp, sigma = float(self.temp), float(self.sigma)
        if not temp > 0 or sign not in (-1, 1):
            raise ValueError('invalid temperature or noise sign')
        rng = np.random.default_rng(int(seed))
        z = mu + sign*sigma*rng.standard_normal(D)
        if categorical_seed is not None:
            rng = np.random.default_rng(int(categorical_seed))
        options = {} if intervention is None else intervention
        if 'z' in options:
            z = np.asarray(options['z'], dtype=np.float64).copy()
        prefix = options.get('actions', ())
        hook = options.get('hook')
        if z.shape != (D,) or not np.isfinite(z).all():
            raise ValueError('invalid latent')
        logz = float(-.5*np.square((z-mu)/sigma).sum() - D*math.log(sigma*math.sqrt(2*math.pi)))
        p = _Prefix(f, z)
        if cache_physical:
            masks, covers, marginals, locations, ratios, amounts = [], [], [], [], [], []
        actions, logs, choices, entropies = [], [], [], []
        hmean = h.mean((0, 1))
        hsum = np.zeros(48)
        rho = np.zeros((S, N))
        if enc['key'] is not None:
            coef = enc['key'].numpy()
            query = coef[:, :16].reshape(STOP, 2, 8)
            key = coef[:, 16:32].reshape(STOP, 2, 8)
            gain = coef[:, 32:]
            accum = np.zeros((STOP, 2))
        u, v = self.dynamic[0], self.dynamic[-1]
        w1, b1, w2, b2 = (y.numpy() for y in (u.weight, u.bias, v.weight, v.bias))

        def choose(kind, lp, forced_value=None, stage=None):
            candidate = int((lp + rng.gumbel(size=len(lp))).argmax())
            if forced_value is not None:
                candidate = int(forced_value)
            if hook is not None:
                override = hook(kind, k, stage, lp.copy(), candidate)
                if override is not None:
                    candidate = int(override)
            if candidate < 0 or candidate >= len(lp) or not np.isfinite(lp[candidate]):
                raise ValueError('illegal '+kind+' choice')
            return candidate

        for k in range(STOP+1):
            mask, valid, m, cover, marginal = p.info()
            scale = math.sqrt(k+1)
            if enc['key'] is not None:
                rho = (gain * np.tanh(accum/scale)).sum(1).reshape(S, N)
            means = (rho * mask).sum(1) / np.maximum(1, valid)
            peaks = np.where(valid, np.where(mask, rho, -np.inf).max(1), 0.)
            ratio = p.left / np.where(f['nd'][:, 1:] > 0, f['nd'][:, 1:], 1.)
            if cache_physical:
                masks.append(mask)
                covers.append(cover)
                marginals.append(marginal)
                ratios.append(ratio)
                amounts.append(p.amount.copy())
            xi = np.concatenate((hmean, hsum/scale, p.amount/N, ratio.ravel(),
                                 valid/N, means, peaks, (k/STOP, m/S)))
            hidden = w1 @ xi + b1
            hidden = hidden * np.exp(-np.logaddexp(0., -hidden))
            delta = w2 @ hidden + b2
            if m == 0:
                stop = np.array([-np.inf, 0.])
            elif not cover:
                stop = np.array([0., -np.inf])
            else:
                stop = _logprob(np.array([0., (z[-1]+delta[-1])/temp - math.log(m)]))
            target = None if k >= len(prefix) else int(prefix[k])
            done = choose('stop', stop, None if target is None else target == STOP)
            choices.append(int(valid.sum()) + int(cover))
            if done:
                actions.append(STOP)
                logs.append(float(stop[1]))
                entropies.append(_entropy(stop))
                break
            ls = _logprob(np.where(valid, (jobs+marginal+delta[:S])/temp, -np.inf))
            i = choose('stage', ls, None if target is None else target // N)
            loc = p.location(i)
            if cache_physical:
                locations.append(loc)
            lj = _logprob(np.where(mask[i], (sites[i]+loc+rho[i])/temp, -np.inf))
            j = choose('site', lj, None if target is None else target % N, i)
            a = i*N+j
            actions.append(a)
            logs.append(float(stop[0]+ls[i]+lj[j]))
            entropies.append(_entropy(stop) + _entropy(ls) + _entropy(lj))
            p.add(i, j)
            if not self.simple:
                hsum += h[i, j]
            if enc['key'] is not None:
                accum += np.tanh(np.einsum('ahd,hd->ah', query, key[a])/math.sqrt(8))
        if actions[-1] != STOP or not np.isfinite(logs+[logz]).all() or len(prefix)>len(actions):
            raise RuntimeError('invalid action path')
        result = dict(x=p.x, actions=np.asarray(actions, np.int64), logp=np.asarray(logs),
                      z=z, logz=logz, forced=(m == 0), choices=np.asarray(choices),
                      entropy=np.asarray(entropies), intervened=(intervention is not None))
        if cache_physical:
            result['_cache'] = _cache(f, result['actions'], z, masks, covers, marginals,
                                      locations, ratios, amounts)
        return result

    def prepare(self, s, prev, action):
        """Materialize only policy-independent features for the recorded trajectory."""
        if '_cache' in action:
            return _checked(action, action['_cache'])
        f = make_inputs(s, prev, self.simple)
        order = np.array(action['actions'], dtype=np.int64, copy=True)
        z = np.array(action['z'], dtype=np.float64, copy=True)
        if (order.ndim != 1 or not 1 <= len(order) <= STOP+1 or
                order[-1] != STOP or ((order[:-1] < 0) | (order[:-1] >= STOP)).any()):
            raise ValueError('invalid order or stop')
        if z.shape != (D,) or not np.isfinite(z).all():
            raise ValueError('invalid latent')
        p = _Prefix(f, z)
        masks = np.empty((len(order), S, N), bool)
        covered = np.empty(len(order), bool)
        physical = np.empty((len(order), S))
        loc = np.empty((len(order)-1, N))
        ratios = np.empty((len(order), N, 2))
        amounts = np.empty((len(order), S))
        denom = np.where(f['nd'][:, 1:] > 0, f['nd'][:, 1:], 1.)
        for k, a in enumerate(order):
            masks[k], _, _, covered[k], physical[k] = p.info()
            amounts[k] = p.amount
            ratios[k] = p.left / denom
            if a == STOP:
                if not covered[k]:
                    raise ValueError('stop before coverage')
                break
            i, j = divmod(int(a), N)
            if not masks[k, i, j]:
                raise ValueError('infeasible recorded choice')
            loc[k] = p.location(i)
            p.add(i, j)
        if not np.array_equal(p.x, action['x']):
            raise ValueError('trajectory does not generate recorded matrix')
        return _cache(f, order, z, masks, covered, physical, loc, ratios, amounts)

    def replay(self, s, prev, action, cache=None):
        """Return conditional log distributions, realized scores and credit features."""
        c = _checked(action, cache) if cache is not None else self.prepare(s, prev, action)
        f, order, z = c['f'], c['actions'], c['z']
        enc = self(f)
        h, r, mu = enc['h'], enc['r'], enc['mu']
        active = torch.from_numpy(f['active'])
        # Integrate out zero-effect Gaussian coordinates in the score only.
        # The complete log density and KL are still defined on all 23 draws.
        scored_mu = torch.where(active, mu, mu.detach())
        logz = -.5*((z-scored_mu)/self.sigma).square().sum() - D*torch.log(self.sigma*math.sqrt(2*math.pi))
        chosen = order[:-1]
        i, j = chosen // N, chosen % N
        rows = torch.arange(len(chosen))
        scale = torch.arange(1, len(order)+1, dtype=torch.float64).sqrt()
        flat = h.flatten(0, 1).double()
        hmean = flat.mean(0).expand(len(order), -1)
        hsum = (F.pad(flat[chosen].cumsum(0), (0, 0, 1, 0))/scale[:, None]
                if not self.simple else torch.zeros_like(hmean))
        coef = enc['key']
        if coef is not None:
            q = coef[:, :16].view(STOP, 2, 8).permute(1, 0, 2)
            keys = coef[chosen, 16:32].view(-1, 2, 8).permute(1, 2, 0)
            relations = torch.tanh(torch.bmm(q, keys)/math.sqrt(8))
            # Prefix k excludes the sampled addition at k.
            accum = F.pad(relations.cumsum(2), (1, 0))
            rho = (coef[:, 32:].T[:, :, None] * torch.tanh(accum/scale)).sum(0).T
            rho = rho.reshape(-1, S, N)
        else:
            rho = flat.new_zeros((len(order), S, N))
        mask = c['mask']
        valid = mask.sum(2)
        m = (valid > 0).sum(1)
        mean = (rho * mask).sum(2)/valid.clamp_min(1)
        peak = torch.where(valid > 0, rho.masked_fill(~mask, -torch.inf).amax(2), 0.)
        xi = torch.cat((hmean, hsum, c['amounts']/N, c['ratios'].flatten(1), valid.double()/N,
                        mean, peak, torch.arange(len(order), dtype=torch.float64)[:, None]/STOP,
                        m.double()[:, None]/S), 1)
        delta = self.dynamic(xi)
        stop_logits = torch.stack((torch.zeros_like(scale), (z[-1]+delta[:, -1])/self.temp -
                                   torch.log(m.double().clamp_min(1))), 1)
        stop_allowed = torch.stack((m > 0, c['covered']), 1)
        stop = F.log_softmax(stop_logits.masked_fill(~stop_allowed, -torch.inf), 1)
        sl = (enc['jobs'] + c['physical'][:-1] + delta[:-1, :S])/self.temp
        stage = F.log_softmax(sl.masked_fill(valid[:-1] == 0, -torch.inf), 1)
        ll = (enc['sites'][i] + c['loc'] + rho[rows, i])/self.temp
        site = F.log_softmax(ll.masked_fill(~mask[rows, i], -torch.inf), 1)
        lp = torch.cat((stop[:-1, 0] + stage[rows, i] + site[rows, j], stop[-1:, 1]))

        # Match dwell order: 704 stage-CPU, 2288 stage-wire, 32 access.
        rs = torch.cat((r, h.mean(1, keepdim=True).expand(-1, N+E, -1)), -1)
        access = torch.cat((self.res_id[:N], h.new_zeros((N, 8)), h.mean(0)), -1)
        resource = torch.cat((rs[:, :N].flatten(0, 1), rs[:, N:].flatten(0, 1), access))
        links = f['links'] if not self.simple else h.new_zeros((S, N, E))
        source = f['source'] if not self.simple else h.new_zeros((S, N))
        return dict(mu=mu, z=z, logz=logz, logp=lp, stop=stop, stage=stage, site=site,
                    xi=xi, resource=resource, stage_id=self.stage_id, res_id=self.res_id,
                    actions=order, links=links, source=source, h=h, r=r, active=active,
                    rho=rho)
