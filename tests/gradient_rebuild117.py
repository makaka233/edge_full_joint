"""Re-evaluate only the frozen REBUILD116 sample paths, no updates."""
from time import monotonic
import numpy as np
import torch
import verify_rebuild115 as v
from verify_rebuild117 import source, save, matrix, OUT, HASH
from training.environment import load_library, read_catalog


def tree_logp(x, u, plan):
    result = u.new_zeros(())
    for kids, fl, fr in plan.values():
        chosen = np.stack([x[:, part].any(1) for part in kids])
        active = chosen.any(0)
        if not active.any():
            continue
        groups = [tuple(i for i in g if active[i]) for g in v.GROUPS]
        ix = tuple(slice(len(g)+1) if g else 0 for g in groups)
        left = torch.as_tensor(fl[ix], dtype=u.dtype)
        z = torch.as_tensor(fr[ix], dtype=u.dtype)
        scores = torch.stack([u[:, part].mean(1) for part in kids])
        # Same grouped normalizer as the sampler. The sampled numerator is
        # already known from the union of final placements under each child.
        for g in groups:
            if not g:
                continue
            ind, ids, _ = v.patterns(len(g))
            w = (torch.as_tensor(ind, dtype=u.dtype) @ scores[:, g].reshape(-1)).exp()
            size = len(g)+1
            mat = u.new_zeros(size**2).index_add(0, torch.as_tensor(ids), w).reshape(size, size)
            z = torch.tensordot(z, mat, dims=([0], [1]))
        result = result + (scores*torch.as_tensor(chosen)).sum() - (left*z).sum().log()
    return result


def column_logp(x, u, plan, code):
    remaining = v.ALL
    result = u.new_zeros(())
    for n, masks, sub, future in plan:
        allowed = sub if future[-1] else sub[future[code[remaining & ~masks]]]
        y = torch.as_tensor(x[:, n], dtype=u.dtype)
        z = torch.as_tensor(allowed) @ u[:, n]
        result = result + y @ u[:, n] - torch.logsumexp(z, 0)
        remaining &= ~int(x[:, n] @ v.BITS)
        assert future[code[remaining]]
    assert remaining == 0
    return result


def verify(sha):
    start = monotonic()
    rows, man, _ = source()
    assert man["torch"] == str(torch.__version__) and man["numpy"] == np.__version__
    root = OUT/"gradient"
    root.mkdir(parents=True, exist_ok=False)
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    code = v.codes()
    assert v.check_small(code) == [24, 11]
    cat = read_catalog(load_library())
    opts = {c: v.options(c) for c in v.CAP}
    nets = {}
    for seed in (11501, 11502, 11503, 11504):
        torch.manual_seed(seed)
        nets[seed] = v.Sites().eval()
    keys, param, positions, errors = [], [], [], []
    calls = backs = 0
    rng = np.random.default_rng(117)
    for sid, record in sorted(man["initial"].items()):
        frame = np.array(record["frame"])
        nodes, stages = cat.nodes.copy(), cat.stages.copy()
        nodes[:, 0] = frame[:32]
        stages[:, 3:5] = frame[112:156].reshape(2, 22).T
        caps = list(map(tuple, frame[32:96].reshape(2, 32).T.astype(int)))
        obs = v.observation(type(cat)(nodes, cat.links, stages), caps)
        tp, cp = [], []
        for step in (1, -1):
            order = list(range(32))[::step]
            tp.append(v.tree_plan(order, caps))
            cp.append(v.column_plan(order, caps, opts))
        for seed, net in nets.items():
            calls += 1
            assert calls <= 16
            s = net(obs)
            np.testing.assert_array_equal(s.detach().numpy(), man["scores"][sid][str(seed)])
            params = tuple(net.parameters())
            for m in ("tree", "column"):
                for rev in (0, 1):
                    for j in range(6):
                        key = f"{sid}-{seed}-{rev}-{m}-{j}"
                        x = matrix(man, key)
                        def lp(u):
                            if m == "tree":
                                return tree_logp(x, u, tp[rev])
                            return column_logp(x, u, cp[rev], code)
                        p = lp(s)
                        bit_error = abs(-p.item()/np.log(2)-rows[key]["bits"])
                        assert bit_error < 1e-8, (key, bit_error)
                        backs += 1
                        assert backs <= 384
                        du, *dparams = torch.autograd.grad(p, (s, *params), retain_graph=True)
                        v1 = du.numpy().copy()
                        v2 = torch.cat([g.flatten() for g in dparams]).numpy().copy()
                        assert np.isfinite(v1).all() and np.isfinite(v2).all()
                        # Independent perturbation of stored scores, no additional net calls.
                        with torch.no_grad():
                            d = torch.as_tensor(rng.normal(size=(22, 32)))
                            delta = 1e-5
                            num = (lp(s+d*delta)-lp(s-d*delta)).item()/(2*delta)
                            fd_error = abs(num-(du*d).sum().item())
                            assert fd_error < 1e-6, (key, fd_error)
                            # Scalar bias of last linear layer shifts all scores equally.
                            assert abs(v1.sum()-v2[-1]) < 1e-9
                        positions.append(v1.ravel())
                        param.append(v2)
                        keys.append(key)
                        errors.append([bit_error, fd_error])
            print(sid, seed, calls, backs, round(monotonic()-start, 1), flush=True)
    assert calls == 16 and backs == len(set(keys)) == 384
    with (root/"scores.npz").open("xb") as stream:
        np.savez(stream, sha=sha, keys=keys, param=param, positions=positions, errors=errors)
    save(root/"end.json", dict(sha=sha, source=HASH, forward=calls, backward=backs,
                               dimensions=[len(param[0]), len(positions[0])],
                               max_errors=np.max(errors, axis=0).tolist(), seconds=monotonic()-start))
