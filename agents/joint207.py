"""Independent trainable D, T and S policies for the event simulator.

D returns the log probability of its *sampling trace* conditional on two
independent uniform permutations. This includes unsuccessful draws before
an extendible choice. Marginalizing these auxiliary actions is unnecessary
for a score-function gradient of the executed matrix's expected return.
"""
import numpy as np
import torch
from torch import nn


_TOL = 1e-9  # Same absolute GiB tolerance as the engine's union check.


def _coverable(need, room):
    """Boolean feasibility only. All rows here lack a pinned replica.

    Once extra replicas are dropped, each remaining stage needs one host.
    Rows with a pin can always reuse it at zero incremental cost. Equal
    residual hosts are interchangeable only in this existential test.
    """
    if not len(need):
        return True
    if (need.sum(0) > np.maximum(room + _TOL, 0.).sum(0)).any():
        return False
    fit = ((need[:, None, 0] <= room[:, 0] + _TOL) &
           (need[:, None, 1] <= room[:, 1] + _TOL))
    i = fit.sum(1).argmin()
    if not fit[i].any():
        return False
    rest = np.delete(need, i, axis=0)
    checked = set()
    for j in np.flatnonzero(fit[i]):
        key = tuple(room[j])
        if key in checked:
            continue
        checked.add(key)
        trial = room.copy()
        trial[j] -= need[i]
        if _coverable(rest, trial):
            return True
    return False


def _observation(o):
    """Stage by node features plus predecessor/successor connectivity."""
    biz, off = o["biz"], o["offset"]
    work, pin = o["work"], o["pinned"]
    prev = o["prev"] if o["prev"] is not None else np.zeros_like(pin)
    rate, forecast = o["rates"].T[biz], o["forecast"].T[biz]
    weight = forecast / forecast.sum(1, keepdims=True).clip(1e-12)
    position = np.arange(len(biz)) - off[biz]
    before = np.where(position == 0, o["inputs"][biz], np.roll(o["data"], 1))
    routes, bw = o["routes"], o["bw"]
    # Physical route incidence captures exposure to a common busy link.
    delay = (routes / bw).max(2)
    path_debt = routes @ (np.maximum(o["traffic"], 0.) / bw)
    same_region = o["region"][:, None] == o["region"]
    fields = [
        o["ram"], o["ssd"], o["cpu"], np.maximum(o["backlog"], 0.) * 1000,
        o["open"], o["r"][:, None], o["s"][:, None],
        work * 1000, work / o["cpu"] * 1000, position[:, None],
        (off[biz + 1] - off[biz])[:, None], before[:, None], o["data"][:, None],
        prev, pin, rate, o["sizes"].T[biz], forecast, rate.sum(1, keepdims=True),
        forecast.sum(1, keepdims=True), forecast @ same_region,
        weight @ delay * 1000, weight @ o["prop"] * 1000,
        weight @ path_debt * 1000, weight @ routes.sum(2),
        weight @ (routes / o["nominal_bw"]).max(2) * 1000,
    ]
    fields = np.stack(np.broadcast_arrays(*fields), axis=-1)
    if not np.isfinite(fields).all() or (fields < 0).any():
        raise ValueError("invalid physical observation")
    return np.log1p(fields), position != 0


class _State(nn.Module):
    """Share weights across arbitrary node counts and service chains."""
    def __init__(self, width):
        super().__init__()
        self.local = nn.Sequential(nn.Linear(26, width), nn.SiLU())
        self.context = nn.Sequential(nn.Linear(5 * width, width), nn.SiLU())

    def forward(self, o):
        features, continuation = _observation(o)
        x = self.local(self.local[0].weight.new_tensor(features))
        adjacent = x.new_tensor(continuation)[:, None, None]
        pred = x.roll(1, 0) * adjacent
        succ = (x * adjacent).roll(-1, 0)
        return self.context(torch.cat([x, pred, succ,
                                       x.mean(0, keepdim=True).expand_as(x),
                                       x.mean(1, keepdim=True).expand_as(x)], -1))


class _Deployment(nn.Module):
    def __init__(self):
        super().__init__()
        self.state = _State(32)
        self.head = nn.Sequential(nn.Linear(32 + 5, 32), nn.SiLU(), nn.Linear(32, 2))

    def forward(self, o):
        pin = np.asarray(o["pinned"], bool)
        need = np.column_stack([o["r"], o["s"]]).astype(float)
        cap = np.column_stack([o["ram"], o["ssd"]]).astype(float)
        room = cap - pin.T @ need
        unpinned = ~pin.any(1)
        if (room < -_TOL).any() or not _coverable(need[unpinned], room):
            raise ValueError("no complete deployment respecting live references")
        state = self.state(o)
        x = np.zeros_like(pin)
        trace = []

        def scores(i, head):
            # Recompute the available resources and live same-chain choices.
            prev = x[i - 1] if i and o["biz"][i - 1] == o["biz"][i] else np.zeros(len(room))
            nxt = x[i + 1] if i + 1 < len(x) and o["biz"][i + 1] == o["biz"][i] else np.zeros(len(room))
            extra = np.column_stack([room / cap, prev, nxt, x.sum(0) / len(x)])
            z = self.head(torch.cat([state[i], state.new_tensor(extra)], dim=1))[:, head]
            # Keep every supported branch representable in floating point.
            return 12. * torch.tanh(z.double() / 12.)

        order = torch.randperm(len(x)).numpy()
        for step, i in enumerate(order):
            free = pin[i] | (room + _TOL >= need[i]).all(1)
            rest = order[step + 1:]
            remaining = need[rest[unpinned[rest]]]
            logits = scores(i, 0)
            while True:
                valid = torch.tensor(free, device=logits.device)
                lp = logits.masked_fill(~valid, -torch.inf).log_softmax(0)
                j = torch.multinomial(lp.detach().exp(), 1).item()
                trace.append(lp[j])
                trial = room.copy()
                if not pin[i, j]:
                    trial[j] -= need[i]
                if _coverable(remaining, trial):
                    x[i, j] = True
                    room = trial
                    break
                # This prefix has no legal continuation. Charge its draw
                # to the policy and sample again without replacement.
                free[j] = False

        # For a fixed stage the capacities of different hosts are disjoint.
        # Hence these binary decisions can all be sampled in one vector.
        for i in torch.randperm(len(x)).numpy():
            free = ~x[i] & (pin[i] | (room + _TOL >= need[i]).all(1))
            if not free.any():
                continue
            logits = scores(i, 1)[torch.tensor(free, device=state.device)]
            sample = torch.bernoulli(logits.detach().sigmoid())
            trace.append(-nn.functional.binary_cross_entropy_with_logits(
                logits, sample, reduction="sum"))
            x[i, free] = sample.cpu().numpy().astype(bool)
            room[x[i] & free & ~pin[i]] -= need[i]
        return x, torch.stack(trace).sum()


class _Trigger(nn.Module):
    def __init__(self):
        super().__init__()
        self.state = _State(32)
        self.head = nn.Sequential(nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, o):
        state = self.state(o)
        pooled = torch.cat([state.mean((0, 1)), state.amax((0, 1))])
        z = self.head(pooled).squeeze()
        logit = 12. * torch.tanh(z.double() / 12.)
        sample = torch.bernoulli(logit.detach().sigmoid())
        return bool(sample.item()), -nn.functional.binary_cross_entropy_with_logits(logit, sample)


class _Dispatch(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("scale", torch.tensor([1000.] * 6 + [1.] * 4))
        self.score = nn.Sequential(nn.Linear(10, 32), nn.SiLU(), nn.Linear(32, 1, bias=False))

    def forward(self, features):
        # Time fields are seconds. Transform in milliseconds before scoring.
        z = self.score(torch.log1p(features * self.scale)).squeeze(-1)
        return 12. * torch.tanh(z / 12.)


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.d = _Deployment()
        self.t = _Trigger()
        self.s = _Dispatch()

    def deploy(self, o):
        return self.d(o)

    def trigger(self, o):
        return self.t(o)

    def dispatch_logits(self, features):
        """Raw per-node scores for single or batched replay. Mask padding externally."""
        return self.s(torch.as_tensor(features, device=self.s.scale.device, dtype=self.s.scale.dtype))

    def dispatch(self, stage, nodes, features):
        """Select among all copies by current physical features, independent of row IDs."""
        if len(nodes) == 0 or features.shape != (len(nodes), 10):
            raise ValueError("expected ten features per legal node")
        lp = self.dispatch_logits(features).double().log_softmax(0)
        index = torch.multinomial(lp.detach().exp(), 1).item()
        return int(nodes[index]), lp[index]
