"""Shared physical response of a complete placement over one scored period.

OD is indexed by stage, source and host. Resource tables keep their stage
axis, then CPU 0..31 and directed edges 0..103. All work is in seconds of
exclusive use. Dwell is in request-seconds. No sampler or placement prior.
"""
import torch
from torch import nn
import torch.nn.functional as F


T = 7200.


def mlp(inputs, hidden, outputs):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.SiLU(),
                         nn.Linear(hidden, hidden), nn.SiLU(),
                         nn.Linear(hidden, outputs))


def resource_table(v):
    """Unpack native stage-major CPU, then stage-major wire coordinates."""
    return torch.cat((v[:, :704].reshape(-1, 22, 32),
                      v[:, 704:2992].reshape(-1, 22, 104)), 2)


def work(od, seconds, incidence):
    """All committed visits, including hops which have not started yet."""
    visits = torch.cat((od.sum(2), od.flatten(2).bmm(incidence)), 2)
    return visits, visits * seconds


def gap_and_static(s, x, incidence):
    """P3 cost excluding live queues. 'gap' compares to the best OTHER host."""
    stage = s['stages']
    transmit = incidence.bmm(s['links'][:, :, 2:3].reciprocal()).reshape(-1, 32, 32)
    no_load = (transmit[:, None] * stage[:, :, 4, None, None] +
               stage[:, :, 3, None, None] / s['nodes'][:, None, None, :, 0])
    deployed = x[:, :, None, :].bool()
    idle = no_load.masked_fill(~deployed, torch.inf)
    next_min = idle.amin(-1).roll(-1, 1)
    future = (stage[:, :, 1] + 1 < stage[:, :, 2])[:, :, None]
    downstream = next_min * future
    cost = no_load + .45 * downstream[:, :, None, :]
    best, second = cost.masked_fill(~deployed, torch.inf).topk(
        2, largest=False).values.unbind(-1)
    other = torch.where(cost == best[..., None], second[..., None], best[..., None])
    gap = torch.where(deployed & torch.isfinite(other), cost - other, 0.)
    return gap, cost, downstream


class Physical177(nn.Module):
    """Predict actual events, competition and pre-settlement dwell.

    The only fixed stage relationships below are the execution chain
    obtained from the current physical catalog (22 stages, 8 services).
    The processing parameters are shared over identities, locations, routes
    and the two passes. Stage and host identity are available as residuals.
    """

    def __init__(self):
        super().__init__()
        self.forecast = mlp(48 + 8 + 4 + 3, 48, 2)
        self.stage_id = nn.Parameter(torch.randn(22, 6) * .04)
        self.host_id = nn.Parameter(torch.randn(32, 4) * .04)
        self.service_id = nn.Parameter(torch.randn(8, 8) * .04)
        self.stage_code = mlp(6 + 8 + 2, 24, 8)
        self.static = mlp(7, 16, 1)
        self.response = mlp(11, 24, 3)
        self.dynamic = mlp(9, 16, 1)
        self.pair = mlp(8 + 12, 32, 16)
        self.resource = mlp(16 + 11, 32, 12)
        self.readout = mlp(16 + 12, 32, 13)
        self.radio = mlp(3, 12, 1)

    def _arrivals(self, s):
        # A forecast residual around observed rates. On an empty history the
        # cold rate is learned, with no access to future arrivals.
        hist = s['history'].permute(0, 3, 2, 1)
        mask = s['valid'][:, None, None, :].expand_as(hist)
        h = hist * mask
        n = mask.sum(-1)
        observed = h.sum(-1) / n.clamp_min(1)
        b = h.size(0)
        ids = self.service_id[None, :, None].expand(b, 8, 32, 8)
        hosts = self.host_id[None, None].expand(b, 8, 32, 4)
        meta = torch.stack((s['alpha'], s['beta'],
                            s['t'].reshape(b, 1).expand(b, 8) / 168), -1)
        inp = torch.cat((torch.log1p(h), mask, ids, hosts,
                         meta[:, :, None].expand(b, 8, 32, 3)), -1)
        cold, delta = self.forecast(inp).unbind(-1)
        return torch.where(n > 0, (observed + F.softplus(cold - 6)) *
                           torch.exp(2 * torch.tanh(delta)), F.softplus(cold)) * T

    @staticmethod
    def _chain(stage, arrivals, prob, assigned, finish, passing):
        """A stage generates upstream exits for its immediate successor.

        Existing assignments count once at their destination, independent
        of the new placement. A carry-in never becomes a new assignment
        of the stage already executing.
        """
        service = stage[:, :, 0].long()
        first = (stage[:, :, 1] == 0).unsqueeze(-1)
        initial = arrivals.gather(1, service[..., None].expand(-1, -1, 32))
        source = torch.where(first, initial, 0.)
        # Simultaneous message passing over the catalog's three chain depths.
        for depth in range(3):
            od = source[..., None] * prob
            complete = ((od * passing[:, None]).sum(2) + assigned) * finish[:, None]
            if depth != 2:
                source = torch.where(first, initial, complete.roll(1, 1))
        return od, complete

    @staticmethod
    def _pressure(s, x, offered, mandatory):
        carry = s['carry']
        active = carry[..., 1].sum(1) / T
        inflight = carry[..., 3].sum(1) / T
        load = offered.sum(1) / T + active + inflight
        residual = s['residual']
        before = torch.cat((residual[:, :32] + residual[:, 32:64],
                            residual[:, 64:]), 1) / T
        cpu = s['nodes']
        cap = torch.cat((cpu[:, :, 0], s['links'][:, :, 2]), 1)
        is_cpu = torch.cat((torch.ones_like(cpu[:, :, 0]),
                            torch.zeros_like(s['links'][:, :, 2])), 1)
        occupied = torch.bmm(x.transpose(1, 2), s['stages'][:, :, 6:8])
        fill = F.pad((occupied / cpu[..., 1:3]).mean(2), (0, 104))
        return torch.stack((load, (load - 1).relu(), (1 - load).relu(),
                            mandatory.sum(1) / T, offered.amax(1) / T,
                            active, inflight, before, is_cpu,
                            cap.log1p() * .1, fill), -1)

    def forward(self, s, x):
        stage, cpu = s['stages'], s['nodes']
        b = stage.size(0)
        x = x.to(dtype=stage.dtype)
        routes = s['routes'].reshape(b, 1024, 104)
        carry = s['carry']
        live, left, moving, committed = carry.unbind(-1)
        assigned = (live + moving)[:, :, :32]
        bw = s['links'][:, :, 2]
        seconds = torch.cat((stage[:, :, 3, None] / cpu[:, None, :, 0],
                             stage[:, :, 4, None] / bw[:, None]), 2)
        volume = self._arrivals(s)
        gap, cost, downstream = gap_and_static(s, x, routes)
        margin = torch.asinh(100 * gap)
        k = x.sum(-1, keepdim=True)
        available = x[:, :, None, :].bool()
        local = torch.stack(torch.broadcast_tensors(
            margin, torch.log1p(10 * cost), downstream[:, :, None, :] * 10,
            k[..., None].log(), seconds[:, :, None, :32] * 10,
            s['previous'][:, :, None, :], x[:, :, None, :]), -1)
        # Relative score and the two P3 timing terms remain available at
        # every candidate. No capacity cutoff or external ranking of layouts.
        score = -margin + self.static(local).squeeze(-1)
        p0 = score.masked_fill(~available, -torch.inf).softmax(-1)
        one = torch.ones_like(cpu[..., 0])
        od0, _ = self._chain(stage, volume, p0, assigned, one, one[:, :, None])
        _, w0 = work(od0, seconds, routes)
        # For each source and each edge, test incidence in *every* available
        # route. This is conditional on stage readiness, not an added mask.
        by_source = routes.reshape(b, 32, 32, 104).transpose(1, 2).reshape(b, 32, -1)
        common = (x.bmm(by_source).reshape(b, 22, 32, 104) == k[..., None])
        compulsory = torch.cat((od0.sum(2) * (k == 1),
                                 (common * od0.sum(3, keepdim=True)).sum(2)), 2) * seconds
        base = self._pressure(s, x, w0, compulsory)
        # Load feedback into the choice set. Project link competition along
        # actual routes; each resource has seen all stages visiting it.
        congestion, adjustment, residual = self.response(base).unbind(-1)
        rho = base[..., 0]
        pressure = torch.log1p(rho) * F.softplus(congestion)
        path_cost = routes.bmm(pressure[:, 32:, None]).reshape(b, 32, 32)
        path_load = routes.bmm(rho[:, 32:, None]).reshape(b, 32, 32)
        combined = pressure[:, None, None, :32] + path_cost[:, None]
        best = combined.masked_fill(~available, torch.inf).amin(-1, keepdim=True)
        corrections = torch.stack(torch.broadcast_tensors(
            margin, cost * 10, combined, combined - best,
            path_load[:, None], rho[:, None, None, :32],
            base[:, None, None, :32, 1], seconds[:, :, None, :32] * 10,
            k[..., None].log()), -1)
        logits = score - combined + self.dynamic(corrections).squeeze(-1)
        p = logits.masked_fill(~available, -torch.inf).softmax(-1)
        # Capacity-equivalent completion estimate, corrected by learned
        # contention. This is a forecast, not a scheduler or a hard constraint.
        delay = (rho.clamp_min(1).log() * torch.exp(torch.tanh(adjustment)) +
                 rho * F.softplus(residual - 7))
        through = (-routes.bmm(delay[:, 32:, None]).reshape(b, 32, 32)).exp()
        od, completed = self._chain(stage, volume, p, assigned,
                                    (-delay[:, :32]).exp(), through)
        visits, w = work(od, seconds, routes)
        context = self._pressure(s, x, w, compulsory)
        svc = stage[:, :, 0].long()
        stage_features = self.stage_code(torch.cat((
            self.stage_id[None].expand(b, -1, -1), stage.log1p(),
            s['alpha'].gather(1, svc)[..., None],
            s['beta'].gather(1, svc)[..., None]), -1))
        features = torch.stack((w/T, w0/T, compulsory/T, left/T, committed/T,
                                live.log1p(), moving.log1p(), visits.log1p(),
                                (seconds*10).log1p(), F.pad(x, (0, 104)),
                                F.pad(s['previous'], (0, 104)), (w-w0)/T), -1)
        pairs = self.pair(torch.cat((features, stage_features[:, :, None].expand(
            -1, -1, 136, -1)), -1))
        demand = (w + left + committed) / T
        agg = (pairs * demand[..., None]).sum(1)
        resource = self.resource(torch.cat((agg, context), -1))
        readout = self.readout(torch.cat((pairs, resource[:, None].expand(
            -1, 22, -1, -1)), -1))
        enter, active, wait, drain, share = readout[..., :5].unbind(-1)
        # Wire targets are *entries*, not all future commitments. Carry
        # already active on a link did not enter that hop this period.
        entered = ((w + committed) * torch.sigmoid(enter + 5))[:, :, 32:]
        available_work = torch.cat((w[:, :, :32] + committed[:, :, :32], entered), 2) + left
        eligible = available_work * torch.sigmoid(active + 4)
        allocated = eligible * torch.exp(torch.tanh(share))
        utilization = eligible.sum(1, keepdim=True).clamp_max(T)
        served = torch.minimum(available_work, utilization * allocated /
                               allocated.sum(1, keepdim=True).clamp_min(1.e-7))
        # Work-conserving service + queue residence. A fluid ramp for
        # excess work and inherited backlog gives time units to both terms.
        load = available_work.sum(1, keepdim=True) / T
        excess = (1 - load.clamp_min(1).reciprocal())
        normal = served * load / ((1-load).square() + 1.e-4).sqrt()
        ramp = (visits + moving) * T * excess / 2
        inherited = live * left.sum(1, keepdim=True).clamp_max(T) / 2
        waiting = (normal + ramp) * torch.exp(4 * torch.tanh(wait)) + (
            inherited * torch.exp(2 * torch.tanh(drain)))
        waiting = torch.minimum(waiting, ((visits+moving+live)*T - served).relu())
        dwell = served + waiting
        radio_work = (volume * stage[:, stage[0, :, 1] == 0, 4, None]).sum(1) / 300
        radio_in = torch.stack((radio_work/T, volume.sum(1).log1p(),
                                cpu[..., 0].log1p()), -1)
        radio = radio_work * (1 + F.softplus(self.radio(radio_in).squeeze(-1)-3))
        packed = torch.cat((dwell[:, :, :32].flatten(1), dwell[:, :, 32:].flatten(1),
                            radio), -1)
        remaining = (available_work-served).sum(1)
        return dict(cost=packed.sum(1), dwell=packed, od=od, completed=completed,
                    visits=visits, work=w, served=served, waiting=waiting,
                    p=p, p0=p0, rate=volume/T, bw=bw, entered=entered,
                    interaction=readout[..., 5:], remaining=remaining)

    @staticmethod
    def competition(out, columns):
        """Allocate each row's waiting to competing stages, then sample the
        exact columns recorded by the simulator. All 22 causes stay eligible.
        """
        key, query = out['interaction'].transpose(1, 2).chunk(2, -1)
        pair = (query @ key.transpose(-1, -2)) / 2
        log_share = out['served'].transpose(1, 2).clamp_min(1.e-12).log()
        fraction = (pair + log_share.unsqueeze(-2)).softmax(-1)
        subset = columns.long()[:, :, None, :].expand(-1, -1, 22, -1)
        return fraction.gather(-1, subset) * out['waiting'].transpose(1, 2)[..., None]

    def loss(self, out, y):
        """One target per physical event family, averaged per real layout.

        Cost coordinates use actual boundary dwell, never tail settlement.
        Empty rows do not swamp sparse stage supervision. Categorical terms
        use observed counts; no independence assumption on event samples.
        """
        def error(pred, truth, scale=1.):
            diff = (torch.log1p(pred/scale) - torch.log1p(truth/scale)).abs()
            active = ((pred.detach() + truth) > 0).to(diff.dtype)
            axes = tuple(range(1, diff.ndim))
            return (diff.sum(axes) / active.sum(axes).clamp_min(1)).mean()

        od = y['od']
        def ce(p):
            return (-(od * p.clamp_min(1.e-20).log()).sum((1, 2, 3)) /
                    od.sum((1, 2, 3)).clamp_min(1)).mean()
        truth = y['boundary_dwell']
        # Weight cost errors at both coordinate and resource levels.
        d = resource_table(out['dwell'])
        target = resource_table(truth)
        sample = self.competition(out, y['columns'])
        f = y['feedback']
        measured = resource_table(f)
        remaining = torch.cat((f[:, 3128:3160] + f[:, 3160:3192],
                               f[:, 3192:3296]), 1)
        # The observation's remaining CPU work includes still-in-flight
        # destinations. Dispatches, future active hops and busy seconds
        # have distinct measurements.
        return dict(
            dispatch=ce(out['p']) + .25*ce(out['p0']),
            volume=error(out['od'].sum(3), od.sum(3), 100),
            hosts=error(out['od'].sum(2), measured[:, :, :32], 100),
            hops=error(out['entered'], measured[:, :, 32:]/out['bw'][:, None], 10),
            completed=error(out['completed'], y['completed_stage'], 100),
            service=error(out['served'], y['served'], 10),
            competition=error(sample, y['interference'], 10),
            busy=error(out['served'].sum(1), f[:, 2992:3128], 100),
            remaining=error(out['remaining'], remaining, 10),
            dwell=error(out['dwell'], truth, 10),
            resource=error(d.sum(1), target.sum(1), 100),
            total=error(out['cost'][:, None], truth.sum(1, keepdim=True), 10_000))
