"""Exact marginal checks with the frozen checkpoints; no environment steps."""
from itertools import product
import sys
from pathlib import Path
import subprocess
import shutil

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_rebuild122 import (Actor, read_catalog, load_library, read_routes,
                               DLL, ROOT, state, write, v, base)
import verify_rebuild113 as ex


def marginal(u, mask, i, row, caps):
    """Enumerate all nine splits of the two active stages in this parent."""
    kids = [list(range(i, i+2)), list(range(i+2, i+4))]
    rows = np.flatnonzero(mask[:, i])
    assert len(rows) == 2 and row in rows
    j = int(np.where(rows == row)[0][0])
    w = torch.stack([u[:, rows, :][:, :, k].mean(-1) for k in kids], 2)
    chosen = []
    scores = []
    plan = {(i, 4): (kids, *[v.feasible([tuple(caps[n]) for n in k]) for k in kids])}
    for pair in product((1, 2, 3), repeat=2):
        y = np.array([[a & 1, a >> 1] for a in pair])
        # Independent leaf enumeration, no grouped feasibility assumption.
        x = np.zeros_like(mask)
        for b, nodes in enumerate(kids):
            need = rows[y[:, b] == 1]
            for dest in product(nodes, repeat=len(need)):
                temp = np.zeros((22, 32), int)
                for stage, node in zip(need, dest):
                    temp[stage, node] = 1
                if (temp.T @ v.NEED <= caps).all():
                    x |= temp.astype(bool)
                    break
            else:
                break
        else:
            chosen.append((pair[j]-1, x))
            scores.append((w*torch.tensor(y)).sum((1, 2)))
    probs = torch.stack(scores, 1).softmax(1)
    out = u.new_zeros(2, 3)
    for slot, (choice, x) in enumerate(chosen):
        out[:, choice] += probs[:, slot]
        for m in range(2):
            torch.testing.assert_close(base.tree_logp(x, u[m], plan).exp(), probs[m, slot])
    return out


def calc(actor, inputs, mask, caps, routes):
    ctx = tuple(t.detach().clone() for t in inputs)
    ctx[4].requires_grad_()
    encoded = actor.encode(ctx)
    a, gate = actor(encoded, torch.ones(22, 32, dtype=torch.bool), 32)
    # Every root split feasible. Other rows integrate to one in each mode.
    l, r = a[:, 1, :16].mean(-1), a[:, 1, 16:].mean(-1)
    p = gate.softmax(0) @ torch.stack([l, r, l+r], 1).softmax(1)
    g, = torch.autograd.grad(p[0], ctx[4])
    out = []
    with torch.no_grad():
        encoded = actor.encode(ctx)
        for incidence in routes:
            u, gate = actor(encoded, torch.tensor(mask), 4, incidence)
            left = marginal(u, mask, 28, 1, caps)
            right = marginal(u, mask, 24, 21, caps)
            joint = left.T @ torch.diag(gate.softmax(0)) @ right
            torch.testing.assert_close(joint.sum(), torch.tensor(1.))
            independent = joint.sum(1)[:, None]*joint.sum(0)
            out.append((joint.numpy(), (joint-independent).numpy()))
    def tv(a):
        return float(np.abs(a).sum()/2)
    return dict(root=p.detach().tolist(), grad=g.tolist(), n=int((g.abs()>1e-12).sum()),
                tables=[a.tolist() for a, b in out], dependence=[tv(b) for a, b in out],
                effect=tv(out[0][0]-out[1][0]), interaction=tv(out[0][1]-out[1][1]))


def main():
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    git = shutil.which("git") or r"C:\tool\Git\Git\cmd\git.exe"
    sha = subprocess.check_output([git, "rev-parse", "HEAD"], text=True).strip()
    dll = load_library(DLL)
    cat, routes = read_catalog(dll), read_routes(dll)
    caps, x, old, _, _ = ex.example(cat, routes)
    x[[0, 1, 20, 21], [26, 29, 30, 25]] = 1
    assert (x.T @ v.NEED <= caps).all() and (x.sum(1) == 1).all()
    mask = x.reshape(22, 8, 4).any(2).repeat(4, 1)
    frame = np.zeros(157)
    frame[:32] = cat.nodes[:, 0]
    frame[32:96] = caps.T.ravel()
    frame[112:156] = cat.stages[:, 3:5].T.ravel()
    obs = np.zeros(13160)
    obs[6144:6848] = old.ravel()
    inputs = state(obs, 8, frame, 1)
    r = torch.tensor(routes.reshape(1024, 104))
    swap = r.clone()
    swap[[30*32+25, 30*32+27]] = r[[30*32+27, 30*32+25]]
    data = {}
    for seed in (12201, 12202):
        for arm in ("gat", "cut", "dot"):
            torch.manual_seed(seed)
            net = Actor(cat, routes, arm)
            key = f"{arm}-{seed}"
            data[key] = {}
            for tag in ("pre", "post"):
                if tag == "post":
                    net.load_state_dict(torch.load(ROOT/(key+".pt"), weights_only=True))
                z = calc(net, inputs, mask, caps, (r, swap))
                assert (z["effect"] == 0.) == (arm == "cut")
                data[key][tag] = z
    write("joint.json", dict(sha=sha, rows=data))


if __name__ == "__main__":
    main()
