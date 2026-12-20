"""REBUILD113. Exact conditional probability audit, no env or optimizer."""
from fractions import Fraction
from hashlib import sha256
from itertools import product
from math import comb, prod
from pathlib import Path
import json
import os
import runpy
import shutil
import subprocess
import sys
from threading import Timer
from time import perf_counter

import numpy as np
import torch
from torch import nn

from training.environment import CURRENT_ENGINE, load_library, read_catalog, read_routes

QUOTAS = runpy.run_path("tests/verify_rebuild111.py")["QUOTAS"]
SLOTS = [0, 1, 20, 21]  # S1 index, S1 verify, S8 index, S8 verify
NODES = np.array([list(range(j, j+4)) for j in (24, 28, 28, 24)])
OUT = np.array(list(product(range(4), repeat=4)))
HALVES = np.array(list(product(range(2), repeat=4)))
DIGEST = "3b6c3633dd11c191914e28bfaea718643b6d1845c8042b4791f82059b57e072d"


def subsets(d, r, s, start=0):
    yield ()
    for j in range(start, len(d)):
        x, y = d[j]
        if x <= r and y <= s:
            for tail in subsets(d, r-x, s-y, j+1):
                yield (j,)+tail


def neutral(need):
    """First 16 columns have no outstanding-coverage restrictions."""
    d = list(map(tuple, need.tolist()))
    counts = {cap: list(subsets(d, *cap)) for cap in QUOTAS}
    columns = sum(len(counts[c])*n for c, n in QUOTAS.items())
    result = {}
    for t in sorted(set(d)):
        k = d.index(t)
        lack = [Fraction(sum(k not in sub for sub in counts[c]), len(counts[c]))
                for c, n in QUOTAS.items() for _ in range(n)]
        poly = [Fraction(1)]+[Fraction(0)]*16
        for q in lack:
            for i in range(16, 0, -1):
                poly[i] += q*poly[i-1]
        result[str(t)] = [float(poly[-1]/comb(32, 16)), float(prod(sorted(lack)[:16])),
                          float(prod(sorted(lack)[-16:]))]
    assert columns == 80242
    return dict(columns=columns, missing=result, dense_per_component=30*16128*(7+16+16+9))


def example(cat, routes):
    need = cat.stages[:, 6:].astype(int)
    caps = np.array([c for c, n in QUOTAS.items() for _ in range(n)])
    fixed = np.zeros((22, 32), dtype=int)
    free = sorted(set(range(32)) - {26, 29, 31, 30, 25, 27, 0, 1, 2, 3, 4, 6})
    for k in sorted(set(range(22))-set(SLOTS), key=lambda i: -need[i, 1]):
        v = next(j for j in free if (need[k] <= caps[j]).all())
        fixed[k, v] = 1
        free.remove(v)
    assert not fixed[:, 24:].any()
    # Fill a synthetic previous layout without using any of the four outcomes.
    old = fixed.copy()
    for i, k in enumerate(SLOTS):
        old[k, [0, 1, 2, 3][i]] = 1
    assert (old.T @ need <= caps).all()
    common = np.zeros((4, 4, 4, 4))
    for a in OUT:
        x = fixed.copy()
        x[SLOTS, NODES[np.arange(4), a]] = 1
        assert (x.sum(1) == 1).all() and (x.T @ need <= caps).all()
        u, i, v, j = NODES[np.arange(4), a]
        common[tuple(a)] = routes[u, i] @ routes[v, j]
    assert np.isin(common, [0, 1]).all()
    grid = common.sum((0, 2)).reshape(2, 2, 2, 2).sum((1, 3))
    assert grid.tolist() == [[4, 1], [1, 4]]
    exact = common[2, :, 2, :]
    assert exact[1::2, 1::2].tolist() == [[1, 0], [0, 1]]
    assert exact[::2, 1::2].tolist() == [[0, 1], [0, 0]]
    return caps, fixed, old, common, dict(group_sums=grid.tolist(), fixed_indices=exact.tolist())


def features(cat, routes, caps, fixed, old):
    # Synthetic recent history. Eight windows of missing data, no realized
    # destination or outcome is used in any input.
    t, a, s = np.indices((24, 32, 8))
    rate = (1+(a+3*s+2*t) % 11)/10
    hist = np.stack([rate, rate*(1+(3*a+s+t) % 5)/5], -1)
    hist[16:] = np.nan
    mask = np.isfinite(hist[..., 0])
    hist = np.nan_to_num(hist)
    assert (mask.sum(0) == 16).all()
    frame = np.r_[cat.nodes[:, 0], caps.T.ravel(), np.ones(16), cat.stages[:, 3],
                  cat.stages[:, 4], cat.stages[:, 3].min()]
    assert frame.shape == (157,)
    # access x service x time x (arrival, occupancy, valid)
    history = np.concatenate([hist, mask[..., None]], -1).transpose(1, 2, 0, 3).reshape(32, 8, 72)
    service = cat.stages[:, 0].astype(int)
    static = cat.stages[:, [1, 2, 3, 4, 6, 7]]/[2, 3, 1, 100, 24, 384]
    static = np.broadcast_to(static[:, None], (22, 32, 6))
    node = np.column_stack([frame[:32]/30, caps/[40, 640], (np.arange(32) % 5)/100])
    node = np.broadcast_to(node[None], (22, 32, 4))
    pending = np.zeros_like(old)
    pending[np.array(SLOTS)[:, None], NODES] = 1
    local = np.concatenate([history[:, service].transpose(1, 0, 2), static, node,
                            np.stack([old, fixed, pending], -1)], axis=-1)
    ids, ns = np.repeat(SLOTS, 4), NODES.ravel()
    path = routes[ns[:, None], ns[None, :]]
    seconds = path @ (1000/cat.links[:, 2])
    remainder = path @ ((np.arange(104) % 7)/100)
    paired = (ids[:, None]+1 == ids[None, :]) & (service[ids, None] == service[ids][None, :])
    edges = np.stack([ns[:, None] == ns[None, :], paired, paired.T, seconds, remainder], -1)
    return local, edges


class Probe(nn.Module):
    """Shared site and pair maps. No parameter is fitted to the examples."""
    def __init__(self, local, edges, common):
        super().__init__()
        self.site = nn.Sequential(nn.Linear(local.shape[-1]+1, 16), nn.Tanh())
        self.readout = nn.Linear(32, 2)
        self.pair = nn.Sequential(nn.Linear(37, 16), nn.Tanh(), nn.Linear(16, 1))
        self.mix = nn.Linear(16, 2)
        self.overlap = nn.Parameter(torch.randn(())/4)
        self.register_buffer("local", torch.tensor(local))
        self.register_buffer("edges", torch.tensor(edges))
        self.register_buffer("common", torch.tensor(common))
        self.register_buffer("slots", torch.tensor(SLOTS))
        self.register_buffer("nodes", torch.tensor(NODES))
        self.register_buffer("out", torch.tensor(OUT))
        self.register_buffer("bits", torch.tensor(HALVES))
        self.register_buffer("options", torch.arange(4))
        self.register_buffer("pairs", torch.tensor(list(product(range(2), repeat=2))))

    def forward(self, residual, mode, with_paths=True):
        # 704 site tokens; only the 16 variable sites require pair scores here.
        x = self.site(torch.cat([self.local, residual[None, :, None].expand(22, -1, 1)], -1))
        global_x = x.mean((0, 1))
        v = x[self.slots[:, None], self.nodes].reshape(16, 16)
        u = self.readout(torch.cat([v, global_x.expand(16, -1)], -1)).T.reshape(2, 4, 4)
        pair = self.pair(torch.cat([v[:, None].expand(-1, 16, -1),
                                    v[None].expand(16, -1, -1), self.edges], -1))
        pair = pair.view(4, 4, 4, 4)
        alpha = self.mix(global_x).softmax(0)

        def score(q):
            # q is a uniform reference over endpoints still available for
            # each row in that prefix. Never a simulator dispatch probability.
            b = q.size(0)
            delta = torch.einsum("kitj,btj->bki", pair, q) - torch.einsum("kikj,bkj->bki", pair, q)
            if with_paths:
                # Average over the still possible upstream index sites, then
                # supply each V with a message from the other V's possibilities.
                overlap = torch.einsum("aicj,ba,bc->bij", self.common, q[:, 0], q[:, 2])
                left = torch.einsum("bij,bj->bi", overlap, q[:, 3])
                right = torch.einsum("bij,bi->bj", overlap, q[:, 1])
                zeros = q.new_zeros((b, 4))
                delta = delta + self.overlap*torch.stack([zeros, left, zeros, right], 1)
            return u[None] + delta[:, None]

        if mode == "column":
            return self.columns(score)
        return self.tree(score, alpha, mode == "two")

    def tree(self, score, alpha, mixed):
        # One common component per level. The next level depends on the
        # chosen halves only. Integrate each component out before continuing.
        def mass(s, bits):
            sign = (2*bits-1).to(s.dtype)
            diff = s[..., 1]-s[..., 0]
            if not mixed:
                return torch.sigmoid(diff[:, :1]*sign[:, None]).prod(-1).squeeze(-1)
            return torch.sigmoid(diff*sign[:, None]).prod(-1) @ alpha

        s = score(self.local.new_full((1, 4, 4), .25))
        root = mass(s.reshape(1, 2, 4, 2, 2).mean(-1), self.bits)
        q = (self.options//2 == self.bits[..., None]).to(s.dtype)/2
        active = self.bits[..., None]*2+self.options[:2]
        nxt = score(q).gather(-1, active[:, None].expand(-1, 2, -1, -1))
        idx = (self.out//2) @ self.out.new_tensor([8, 4, 2, 1])
        p = root[idx]*mass(nxt[idx], self.out % 2)
        return p, root

    def columns(self, score):
        # Visit nodes 24..31. At each one the only eligible rows are a pair.
        # Already assigned rows must skip, last chance forces uncovered rows.
        p = self.local.new_ones(len(self.out))
        dest = self.nodes.gather(1, self.out.T).T
        for n in range(24, 32):
            q = torch.where((dest < n)[..., None], self.nodes == dest[..., None],
                            self.nodes >= n).to(p.dtype)
            q = q/q.sum(-1, keepdim=True)
            rows = [0, 3] if n < 28 else [2, 1]
            logits = score(q)[:, 0, rows, n % 4] @ self.pairs.to(p.dtype).T
            selected = dest[:, rows]
            must = (selected >= n) & (n % 4 == 3)
            ok = ((self.pairs[None] >= must[:, None]) &
                  (self.pairs[None] <= (selected >= n)[:, None])).all(-1)
            prob = logits.masked_fill(~ok, -torch.inf).softmax(-1)
            pick = (selected == n).long() @ self.out.new_tensor([2, 1])
            p = p*prob.gather(1, pick[:, None]).squeeze(1)
            if n == 24:
                first = prob[0]
        return p, first


def verify(p, root, mode):
    assert torch.isfinite(p).all() and (p > 0).all()
    if mode == "column":
        idx = (OUT[:, [0, 3]] == 0).astype(int) @ [2, 1]
    else:
        idx = (OUT//2) @ [8, 4, 2, 1]
    masses = torch.zeros_like(root).scatter_add(0, torch.tensor(idx), p)
    torch.testing.assert_close(masses, root, atol=1e-12, rtol=1e-12)
    assert abs(p.sum().item()-1) < 1e-12
    table = p.view(4, 4, 4, 4).sum((0, 2)).reshape(2, 2, 2, 2).sum((1, 3))
    first = table[:, 0].sum()
    cov = table[0, 0] - table[0].sum()*first
    if mode == "one":
        assert abs(cov.detach().item()) < 1e-12
    return first, cov, table


def main():
    if not __debug__ or sys.argv[1:] != ["rebuild113"]:
        raise ValueError("use python -B -m training.deployment rebuild113")
    timer = Timer(570, lambda: os._exit(124))
    timer.daemon = True
    timer.start()
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    git = shutil.which("git") or r"C:\tool\Git\Git\cmd\git.exe"
    sha = subprocess.check_output([git, "rev-parse", "HEAD"], text=True).strip()
    assert sha256(CURRENT_ENGINE.read_bytes()).hexdigest() == DIGEST
    dll = load_library()
    cat, routes = read_catalog(dll), read_routes(dll)
    caps, fixed, old, common, path_data = example(cat, routes)
    local, edges = features(cat, routes, caps, fixed, old)
    base = neutral(cat.stages[:, 6:8].astype(int))
    counts = {"forward": 0, "backward": 0}
    rows = []

    def forward(res, mode, with_paths=True):
        counts["forward"] += 1
        assert counts["forward"] <= 120
        return net(res, mode, with_paths)

    def derivative(y, xs):
        counts["backward"] += 1
        assert counts["backward"] <= 30
        g = torch.autograd.grad(y, xs, retain_graph=True, allow_unused=True)
        assert all(torch.isfinite(v).all() for v in g if v is not None)
        return g

    for seed in (11301, 11302, 11303):
        torch.manual_seed(seed)
        net = Probe(local, edges, common).eval()
        params = tuple(net.parameters())
        initial = [t.detach().clone() for t in params]
        for mode in ("one", "two", "column"):
            residual = torch.linspace(.01, .32, 32, requires_grad=True)
            p, first = forward(residual, mode)
            x, cov, table = verify(p, first, mode)
            grad = derivative(x, (residual,))[0][29].item()
            gc = derivative(cov, params)
            norm = torch.sqrt(sum((t*t).sum() for t in gc if t is not None)).item()
            if mode == "one":
                assert norm < 1e-12
            with torch.no_grad():
                step = torch.zeros(32)
                step[29] = 1e-4
                plus, minus = [verify(*forward(z, mode), mode)[0].item()
                               for z in (residual+step, residual-step)]
                fd = (plus-minus)/2e-4
                assert abs(grad-fd) < 1e-9
                alt, alt_first = forward(residual, mode, False)
                verify(alt, alt_first, mode)
                timings = []
                for j in range(6):
                    start = perf_counter()
                    again, root = forward(residual, mode)
                    ms = (perf_counter()-start)*1000
                    torch.testing.assert_close(again, p, atol=1e-13, rtol=1e-13)
                    torch.testing.assert_close(root, first, atol=1e-13, rtol=1e-13)
                    if j:
                        timings.append(ms)
                rows.append(dict(seed=seed, mode=mode, table=table.tolist(),
                                 probability_sum=p.sum().item(), min_p=p.min().item(),
                                 remote_grad=grad, fd_error=abs(grad-fd),
                                 covariance=cov.item(), covariance_grad=norm,
                                 without_overlap_tv=(p-alt).abs().sum().item()/2,
                                 without_overlap_first=(first-alt_first).abs().sum().item()/2,
                                 milliseconds=timings))
        assert all(torch.equal(a, b) for a, b in zip(initial, params))
    assert counts == dict(forward=90, backward=18)
    timer.cancel()
    print(json.dumps(dict(source_commit=sha, engine=DIGEST, torch=str(torch.__version__),
                          numpy=np.__version__, num_params=sum(t.numel() for t in params),
                          counts=counts, rows=rows, base=base, paths=path_data),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
