"""REBUILD175 whole-placement model. Both corrections refine ONE physical period.

The model consumes only boundary observations and a finished legal layout.
Everything recorded inside the actual period is reserved for supervision.
All arrays keep stage IDs in the order of simulation/native/scenario.hpp.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

S, N, E, R = 22, 32, 104, 136
T = 7200.
START = (0, 2, 5, 8, 11, 14, 17, 20)
DEPTH = (START, tuple(i + 1 for i in START), (4, 7, 10, 13, 16, 19))


def _net(inp, hidden, out):
    return nn.Sequential(nn.Linear(inp, hidden), nn.SiLU(), nn.Linear(hidden, out))


def _tensor(v):
    return torch.as_tensor(np.asarray(v), dtype=torch.float32)


def label(info):
    """Fixed-size targets. Per-event P3 queue statistics are arrival-weighted."""
    ans = {k: _tensor(info[k]) for k in (
        'od', 'completed_stage', 'served', 'interference', 'bins', 'boundary_dwell')}
    ans['columns'] = torch.as_tensor(info['columns'], dtype=torch.long)
    ans['y'] = torch.cat((_tensor(info['feedback']).flatten(), _tensor(info['dwell']).flatten()))
    # Group by stage and origin. All candidate queue terms came from the same
    # dispatch instant. Compression preserves the first moment of log1p.
    ev = np.asarray(info['p3']).reshape(-1, 69)
    ix = (ev[:, 0] * N + ev[:, 1]).astype(np.int64)
    k = np.bincount(ix, minlength=S*N)
    feat = np.zeros((S*N, 2*N), dtype=np.float32)
    if len(ix):
        vals = ev[:, 5:].copy()
        vals[:, :N] *= 50.  # Queue seconds in units of 20 ms.
        np.add.at(feat, ix, np.log1p(np.maximum(vals, 0)))
        feat /= np.maximum(k, 1)[:, None]
    ans['seen'] = torch.from_numpy(feat.reshape(S, N, 2, N).transpose(0, 1, 3, 2))
    ans['seen_n'] = _tensor(k.reshape(S, N))
    return ans


def _log(v):
    return torch.log1p(v.clamp_min(0.))


def _grid(x):
    # Native feedback uses a complete CPU block followed by a complete link
    # block. Only served, carry and our internal tensors interleave resources.
    return torch.cat((x[:, :S*N].reshape(len(x), S, N),
                      x[:, S*N:S*R].reshape(len(x), S, E)), -1)


def _blocks(grid):
    return torch.cat((grid[..., :N].flatten(1), grid[..., N:].flatten(1)), 1)


def _route(f, routes):
    # [batch, stage, source, destination] -> per directed hop
    return torch.bmm(f.flatten(2), routes.transpose(1, 2))


def _nominal(st, cap, routes, bw, x):
    """Idle part of P3, including the cheapest deployed following stage.

    Historical requests keep their actual frame in the simulator. Nominal
    scores use the current catalog as a common reference for *all* events.
    """
    path = torch.bmm(bw.reciprocal()[:, None], routes).view(-1, N, N)
    tx = st[:, :, 4, None, None] * path[:, None]
    job = st[:, :, 3, None] / cap[:, None]
    cost = (tx + job[:, :, None]).masked_fill(~x[:, :, None], torch.inf)
    next_cost = cost.amin(-1).roll(-1, 1)
    has_next = (st[:, :, 1] + 1 < st[:, :, 2]).unsqueeze(-1)
    g = cost + .45 * (next_cost * has_next)[:, :, None]
    v, m = g.min(-1, keepdim=True)
    ref = torch.zeros_like(g).scatter_(-1, m, 1.)
    gap = (g - v).masked_fill(~x[:, :, None], 0.)
    return tx, job, ref, gap


def _chain(ready, prob, carried, completion):
    """Propagate releases by chain depth, never by simulated time windows."""
    b = prob.shape[0]
    sources = ready.new_zeros((b, S, N))
    for level, ids in enumerate(DEPTH):
        if level == 0:
            incoming = ready
        else:
            prev = [i-1 for i in ids]
            # Only services 1..6 have a third stage.
            active = dest if level == 1 else dest[:, 1:7]
            incoming = (carried[:, prev] + active) * completion[:, prev]
        sources[:, ids] = incoming
        if level < 2:
            dest = (incoming[..., None] * prob[:, ids]).sum(-2)
    od = prob * sources[..., None]
    assigned = od.sum(-2)
    return od, assigned, (assigned + carried) * completion


class Physical(nn.Module):
    """Joint full-action teacher with tied resource and dispatch refinements."""

    def __init__(self, rounds=2):
        super().__init__()
        self.rounds = rounds
        self.register_buffer('stage_id', torch.eye(S))
        self.register_buffer('service_id', torch.eye(8))
        self.register_buffer('resource_id', torch.eye(R))
        self.stage = _net(S + 8 + 7 + 2, 64, 32)
        self.resource = _net(R + 5, 64, 32)
        self.time = _net(48 + 8, 48, 17)
        self.local = nn.Linear(16 + 4 + 3, 32)
        self.base_norm = nn.LayerNorm(32)
        self.resource_update = nn.Sequential(nn.Linear(32 + 16, 32), nn.SiLU(),
                                             nn.Linear(32, 32), nn.LayerNorm(32))
        self.qkv = nn.Linear(32, 16 * 3)
        self.response = _net(32 + 16, 32, 12)
        self.edge = nn.Linear(32, 8)
        self.site = nn.Linear(32, 8)
        self.site_mix = _net(32, 32, 16)
        self.seen = nn.Linear(16, 2)
        self.arrival = nn.Linear(4, 16)
        self.choice = nn.Linear(16, 1)
        self.switch = _net(32, 16, 1)

    def _boundary(self, o, x, st):
        b = len(x)
        # Every AP-service pair gets the 24 measured lags and validity mask.
        h = o['h']
        valid = o['valid']
        time = self.time(torch.cat((
            _log(h), valid[:, None, None].expand_as(h),
            self.service_id[None, None].expand(b, N, -1, -1)), -1))
        recent = h[..., :8].sum(-1) / valid[:, :8].sum(-1).clamp_min(1)[:, None, None]
        gain = time[..., 16]
        # A learned absolute rate for the empty-history reset. At other
        # boundaries the learned log correction is relative to the latest rate.
        rate = torch.where(valid[:, 0, None, None] > 0,
                           (recent + 1./T) * torch.exp(2. * torch.tanh(gain)),
                           F.softplus(gain))
        ready = rate.transpose(1, 2) * T
        sid = st[..., 0].long()
        stage = self.stage(torch.cat((
            self.stage_id[None].expand(b, -1, -1), self.service_id[sid],
            _log(st[..., 1:]), o['alpha'].gather(1, sid)[..., None],
            o['beta'].gather(1, sid)[..., None]), -1))
        attr = torch.cat((o['nodes'], o['links']), 1)
        prev = o['feedback']
        carry = o['carry']
        resource = self.resource(torch.cat((
            self.resource_id[None].expand(b, -1, -1), _log(attr),
            prev[:, 2992:3128, None] / T, _log(carry[..., 1].sum(1))[..., None]), -1))
        hist = time[..., :16].transpose(1, 2).gather(
            1, sid[:, :, None, None].expand(-1, -1, N, 16))
        history = F.pad(hist, (0, 0, 0, E))
        position = torch.stack((F.pad(x.float(), (0, E)), F.pad(o['previous'], (0, E)),
                                _log(_grid(prev[:, :2992]))), -1)
        local = self.local(torch.cat((history, _log(carry), position), -1))
        base = self.base_norm(local + stage[:, :, None] + resource[:, None])
        # Access service consumes input/300 seconds. Queue overlap is small
        # and exogenous in this open-loop source, hence common to siblings.
        radio = (ready * st[:, START, 4, None] / 300.).sum(1)
        return ready, base, radio

    def _resources(self, base, carry, counts, first, strength, prior):
        """One resource response. Pending and ready work stay distinct."""
        # Only flights may still be missing at the end. A same-host dispatch
        # goes straight to CPU. The service masses are in exclusive seconds.
        start_n, start_w, route_n, route_w = carry.unbind(-1)
        planned = counts * strength
        direct = first * strength
        flight = route_w + (counts - first).clamp_min(0) * strength
        flight_n = route_n + (counts - first).clamp_min(0)
        have = start_w + direct + flight
        available_n = start_n + counts + route_n
        def broad(q):
            return q.expand_as(have)
        total = have.sum(1, keepdim=True)
        excess = (total - T).clamp_min(0)
        dynamic = torch.stack([
            _log(have), _log(planned), _log(counts), _log(available_n),
            _log(flight), _log(prior), _log(start_w), _log(start_n),
            broad(_log(total)), broad(_log(excess)), broad(_log(start_w.sum(1, True))),
            broad(_log(available_n.sum(1, True))), broad(_log(flight.sum(1, True))),
            have / total.clamp_min(1.e-4), _log(strength * 100), _log(direct)], -1)
        z = base + self.resource_update(torch.cat((base, dynamic), -1))
        q, k, v = self.qkv(z.transpose(1, 2)).chunk(3, -1)
        affinity = (q @ k.transpose(-1, -2)) * .25
        # Only jobs that could occupy this resource can provide a service share.
        # This includes all inherited jobs, even at currently absent sites.
        active = have.transpose(1, 2)[:, :, None] > 0
        affinity = affinity.masked_fill(~active, -1.e4)
        alpha = F.softmax(affinity, -1)
        msg = (alpha @ v).transpose(1, 2)
        raw = self.response(torch.cat((z, msg), -1))
        # Prior = upstream excess work, in periods per routed job. A positive
        # learned correction also allows waiting under transient contention.
        # Tiny baseline left fractions scale as time per visit / period.
        odds_late = prior * torch.exp(2. * torch.tanh(raw[..., 0]))
        admission = 1. / (1. + odds_late + torch.exp(raw[..., 0].clamp(-16, 16)) / T)
        enter = direct + flight * admission
        mass = start_w + enter
        entering_n = counts + route_n - flight_n * (1. - admission)
        new_n = start_n + entering_n.clamp_min(0)
        # Parameterization bounds both per-stage service and total busy time.
        served = mass / (1. + (strength / T) * torch.exp(raw[..., 1].clamp(-16, 16)))
        denom = (served.sum(1, True) / T).clamp_min(1.)
        served = served / denom
        busy = served.sum(1)
        leftover = (mass - served).clamp_min(0.)
        # Learn completion fractions relative to the served fraction. The count
        # of fully served jobs need not equal the fraction of work consumed.
        ratio = (served / mass.clamp_min(1.e-8)).clamp(0, 1)
        odds = torch.exp(3. * torch.tanh(raw[..., 2]))
        finished = ratio / (ratio + (1. - ratio)*odds)
        finish_fraction = (finished * new_n / available_n.clamp_min(1.e-6)).clamp(0, 1)
        # Scale the overlap by predicted concurrent population. Keep absolute
        # scale in request-seconds, even at a heavily backlogged boundary.
        pressure = ((mass.sum(1, True) / T)
                    + .5 * (start_n + new_n * (1. - finished)).sum(1, True))
        overlap = served * pressure * torch.exp(3. * torch.tanh(raw[..., 3]))
        dwell = served + overlap
        bins = (dwell.unsqueeze(-1) * raw[..., 4:].softmax(-1)).sum(1).transpose(1, 2)
        return dict(z=z, msg=msg, completion=finish_fraction[:, :, :N], alpha=alpha,
                    service=served, overlap=overlap, dwell=dwell, busy=busy, bins=bins,
                    pending=leftover.sum(1), wire_seconds=enter[:, :, N:],
                    travel=(flight * (1. - admission))[:, :, :N].sum(1))

    def _choices(self, routes, state, x, ref, gap, tx, job, index):
        ib, i, j = index
        z, msg = state['z'], state['msg']
        b = len(z)
        # Eight route channels preserve the stage and ordered OD coordinates.
        # The aggregated candidate grid below is gathered only on deployed sites.
        latent = z + F.pad(msg, (0,16))
        edge = self.edge(latent[:, :, N:])
        route_h = torch.bmm(edge.transpose(-1, -2).reshape(b, S*8, E), routes)
        route_h = route_h.view(b, S, 8, N, N).permute(0,1,3,4,2)
        all_site = self.site(latent[:, :, :N])
        best = ref.argmax(-1)
        bsite = all_site.gather(2, best[...,None].expand(-1,-1,-1,8))
        win_path = route_h.gather(3, best[...,None,None].expand(-1,-1,-1,1,8)).squeeze(3)
        active_path = route_h[ib,i,:,j]
        bpath = win_path[ib,i]
        delta = gap[ib,i,:,j]
        actual = state['dwell'] / T
        path_n = torch.bmm(actual[:, :, N:].sum(1, True), routes).reshape(b,N,N)
        n = path_n[ib,:,j]
        nm = path_n.gather(-1, best.transpose(1,2)).transpose(1,2)[ib,i]
        h = torch.stack((
            _log(delta * 50), _log(tx[ib,i,:,j]*50), ref[ib,i,:,j],
            _log(n), _log(nm), _log(job[ib,i,j,None]*50).expand_as(n),
            _log(actual[ib,i,j,None]).expand_as(n),
            _log(state['pending'][ib,j,None]).expand_as(n)), -1)
        features = torch.cat((all_site[ib,i,j,None].expand(-1,N,-1), bsite[ib,i],
                              active_path-bpath, h), -1)
        mixed = self.site_mix(features)
        # Sampled P3 observations train candidate-specific queue and hop
        # features. Feed these directly into both switch and alternative scores.
        ids = ib*S + i
        def pool(v):
            return v.new_zeros((b*S,N,v.shape[-1])).index_add_(0, ids, v).view(b,S,N,-1)
        queue = .5 * actual.sum(1)[ib,j,None] * job[ib,i,j,None] * 50.
        prior = torch.stack((_log(queue).expand_as(n), _log(n)), -1)
        seen = F.softplus(self.seen(mixed) + prior - 1.)
        # P3 uses queued seconds + .06 * transit seconds * active route count.
        # Exponentiating expected log1p gives a proxy. The switch probability
        # remains learned from actual choices, including queue fluctuations.
        queue, path = seen.clamp_max(18.).expm1().unbind(-1)
        penalty = _log(queue + .06 * tx[ib,i,:,j] * 50. * path)
        win = pool((penalty * ref[ib,i,:,j])[..., None])[ib,i,:,0]
        mixed = mixed + self.arrival(torch.cat((seen,penalty[...,None],
                                                (penalty-win)[...,None]),-1))
        pooled = pool(mixed) / x.sum(-1,keepdim=True)[...,None]
        primary = pool(mixed * ref[ib,i,:,j,None])
        switch_logit = self.switch(torch.cat((primary, pooled), -1)).squeeze(-1)
        score = self.choice(mixed)
        alt = x[:, :, None, :] & (ref < .5)
        logit = ref.new_zeros(ref.shape)
        logit[ib,i,:,j] = score[...,0] - _log(delta*50)
        alt_scores = F.log_softmax(logit.masked_fill(~alt, -1.e4), -1)
        has_alt = alt.any(-1)
        rho = switch_logit.sigmoid() * has_alt
        probs = ref * (1-rho[...,None]) + alt_scores.exp() * rho[...,None]
        return dict(probs=probs, switch_logit=switch_logit, multi=has_alt, alt_scores=alt_scores,
                    seen=seen, eligible=index)

    def forward(self, o, x):
        b = len(x)
        x = x.bool()
        st = o['stages']
        cap = o['nodes'][...,0].clamp_min(1.e-6)
        bw = o['links'][...,2].clamp_min(1.e-6)
        routes = o['routes'].float()
        src = o['links'][...,0].long()
        # A delivery to the source CPU or the first hop enters immediately.
        is_first = src[:, :, None] == torch.arange(N, device=x.device)
        paths = routes.reshape(b, E, N, N)
        first_hops = (paths * is_first[...,None]).flatten(2)
        carry = o['carry'].float()
        ready, base, radio = self._boundary(o, x, st)
        tx, job, ref, gap = _nominal(st, cap, routes, bw, x)
        strength = torch.cat((job, st[:,:,4,None]/bw[:,None,:]), -1).clamp_min(1.e-9)
        # Quantity available to finish includes both in-flight and resident jobs.
        carried = carry[:,:,:N,0] + carry[:,:,:N,2]
        completion = torch.ones_like(carried)
        prob = ref
        index = x.nonzero(as_tuple=True)
        choice = {}
        iterates = []
        for it in range(self.rounds + 1):
            od, assigned, completed = _chain(ready, prob, carried, completion)
            hops = _route(od,routes)
            count = torch.cat((assigned, hops), -1)
            first = torch.cat((od.diagonal(dim1=2,dim2=3), _route(od,first_hops)), -1)
            # Shared-link overload on routes to the destination CPU, and to
            # each hop's origin. This static feature gives the network a
            # scale for admission delays. The route to an intermediate node
            # is a proxy when there are multiple equal-length paths.
            planned = count * strength + carry[...,1] + carry[...,3]
            excess = (planned[:,:,N:].sum(1, True) / T - 1.).relu()
            delay = (excess @ routes).view(b,N,N)
            upstream = delay.transpose(1,2).gather(1,src[...,None].expand(-1,-1,N))
            lag_cpu = (od * delay[:,None]).sum(-2)
            lag_wire = _route(od, (paths * upstream[...,None]).flatten(2))
            lag = torch.cat((lag_cpu,lag_wire),-1)
            prior = lag / (count - first + carry[...,2]).clamp_min(1.e-5)
            state = self._resources(base, carry, count, first, strength, prior)
            if it == self.rounds:
                break
            iterates.append(assigned.detach())
            choice = self._choices(routes, state, x, ref, gap, tx, job, index)
            prob = choice['probs']
            completion = state['completion']
        mbit = state['wire_seconds'] * bw[:,None]
        pending = state['pending']
        y = torch.cat((assigned.flatten(1), mbit.flatten(1), state['busy'],
                       pending[:,:N], state['travel'], pending[:,N:],
                       _blocks(state['dwell']), radio), 1)
        return dict(y=y, od=od, completed_stage=completed, ref=ref, iters=iterates, mbit=mbit,
                    **state, **choice)

def _relative(pred, actual, scale):
    return F.smooth_l1_loss(_log(pred/scale), _log(actual/scale))


def _signed_error(delta, divisor):
    # Quadratic near a good fit. A growing queue must not cause a single
    # catastrophic sibling to set the entire gradient scale of a replay batch.
    return F.smooth_l1_loss(delta / divisor, torch.zeros_like(delta))


def physical_loss(out, targets, pairs=()):
    """Learner-facing loss, computed only on true period data and sibling pairs."""
    pred = out['y']
    actual = targets['y']
    od = targets['od']
    counts = od.sum(-1)
    n = counts.sum().clamp_min(1.)
    ref = out['ref']
    cost = _grid(targets['boundary_dwell'][:,:S*R])
    served = targets['served']
    over = (cost - served).clamp_min(0)
    p = out['dwell']
    terms = {}
    if 'switch_logit' in out:
        # For all-singleton rows the masked softmax has no alternatives.
        multi = out['multi']
        switched = od * (1-ref)
        change = switched.sum(-1)
        l = out['switch_logit']
        terms['switch'] = ((counts * F.softplus(l) - change * l)*multi).sum()/n
        terms['dest'] = -(switched * out['alt_scores']).sum()/n
        ib, i, j = out['eligible']
        seen = targets['seen'][ib, i, :, j]
        seen_n = targets['seen_n'][ib, i]
        terms['seen'] = (F.smooth_l1_loss(out['seen'], seen, reduction='none').mean(-1)
                         * seen_n).sum()/seen_n.sum().clamp_min(1.)
    terms['ready'] = _relative(out['od'].sum(-1), counts, 32.)
    terms['dispatch'] = _relative(pred[:,:704], actual[:,:704], 100.)
    terms['release'] = _relative(out['completed_stage'], targets['completed_stage'], 100.)
    terms['wire'] = _relative(pred[:,704:2992], actual[:,704:2992], 500.)
    terms['busy'] = _signed_error(pred[:,2992:3128] - actual[:,2992:3128], T)
    terms['left'] = _relative(pred[:,3128:3296], actual[:,3128:3296], 1.)
    terms['service'] = _relative(out['service'], served, 1.)
    terms['overlap'] = _relative(out['overlap'], over, 1.)
    terms['bins'] = _relative(out['bins'], targets['bins'], 100.)
    # Unbiased estimate over two uniform competitor columns. Train proportions
    # conditioned on nonzero overlap separately from the row-total regression.
    picks = targets['columns'][:,:,None,:].expand(-1,-1,S,-1)
    est = out['alpha'].gather(-1, picks)
    denom = over.transpose(1,2).unsqueeze(-1)
    mask = denom > 1.e-4
    truth = targets['interference']/denom.clamp_min(1.e-4)
    terms['compete'] = (S/2) * ((est-truth).square()*mask).sum()/mask.sum().clamp_min(1.)
    # Raw-unit objectives retain the ordering of improvements in true request
    # seconds. Fixed scales keep catastrophic samples from changing the units.
    res = p.sum(1) - cost.sum(1)
    terms['cost'] = _signed_error(res, 1.e8)
    terms['total'] = _signed_error(res.sum(-1), 1.e9)
    pair = pred.new_zeros(())
    if len(pairs):
        a,b = torch.as_tensor(pairs, device=pred.device, dtype=torch.long).T
        def err(t):
            return t[a] - t[b]
        pair = (_signed_error(err(res), 3.e7)
                + _signed_error(err(res).sum(-1), 3.e8)
                + _signed_error(err(p-cost), 1.e7)
                + _signed_error(err(pred[:,:704]-actual[:,:704]), 2.e4)
                + _signed_error(err(pred[:,704:2992]-actual[:,704:2992]), 1.e6))
    terms['pair'] = pair
    loss = sum(terms.values())
    return loss, {k: v.detach() for k,v in terms.items()}
