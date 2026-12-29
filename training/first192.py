"""Optional first-coverage normalization for the frozen H3 sampling interface.

For each still-uncovered stage retain its total unnormalized mass under the
first three dynamic features. Use all features for the conditional location.
No change to prefix legality, STOP, or any already-covered stage's logits.
"""
import numpy as np
import torch

from training import agent192 as base
from simulation.catalog192 import AP, M


def _logits(b, c, d, mask, covered):
    """Behavior path, with one log-mass correction per live uncovered row."""
    logits = b + np.einsum("ij,ij->i", d, c)
    if not np.isfinite(logits).all():
        raise FloatingPointError("nonfinite first-coverage logits")
    legal = mask[:-1].reshape(M, -1)
    live = ~covered & legal.any(1)
    # Zero *features* make both models identical for all parameter values.
    # Zero current coefficients do not imply equality of their derivatives.
    if live.any() and np.any(d[:, 3:]):
        ok = legal[live]
        rows = logits[:-1].reshape(legal.shape)
        short = b[:-1] + np.einsum("ij,ij->i", d[:-1, :3], c[:-1, :3])

        def mass(scores):
            values = np.where(ok, scores[live], -np.inf)
            top = values.max(axis=1, keepdims=True)
            return top + np.log(np.exp(values-top).sum(axis=1, keepdims=True))

        rows[live] += mass(short.reshape(legal.shape)) - mass(rows)
    return logits


class FirstTrace(base.Trace):
    def replay(self, net):
        """Differentiate both row normalizers on the exact behavior masks."""
        b, c = net(self.z)
        if c.shape != (b.numel(), 11) or b.dtype != torch.double or c.dtype != torch.double:
            raise ValueError("first needs double per-cell context coefficients")
        d = torch.from_numpy(self.dynamic)
        ids = torch.from_numpy(self.ids)
        mask = torch.from_numpy(self.mask)
        logits = b + (d*c).sum(-1)
        if np.any(self.dynamic[..., 3:]):
            steps, n = len(ids), self.x.shape[1]
            legal = mask[:, :-1].reshape(steps, M, n)
            # Step k sees precisely ids[:k]. Resource pins are not selections.
            entered = torch.zeros((steps, M), dtype=torch.long)
            entered[1:].scatter_(1, (ids[:-1]//n)[:, None], 1)
            live = (entered.cumsum(0) == 0) & legal.any(-1)
            invalid = ~legal[live]
            rows = logits[:, :-1].reshape(steps, M, n)
            short = b[:-1] + (d[:, :-1, :3]*c[:-1, :3]).sum(-1)

            def mass(scores):
                # Exclude empty rows before logsumexp, including forced STOP.
                return scores[live].masked_fill(invalid, -torch.inf).logsumexp(-1)

            shift = mass(short.reshape_as(rows)) - mass(rows)
            offsets = logits.new_zeros(live.shape).masked_scatter(live, shift)
            logits = torch.cat(((rows+offsets[..., None]).flatten(1), logits[:, -1:]), 1)
        logp = logits.masked_fill(~mask, -torch.inf).log_softmax(-1)
        return logp.gather(1, ids[:, None])[:, 0], logp


def sample(w, actor, model, rates, rng, *, fixed=None, factor=False):
    if factor is False:
        return base.sample(w, actor, model, rates, rng, fixed=fixed, factor=False)
    if factor != "first":
        raise ValueError("expected False or 'first'")
    s = w.s
    n, size = s.n, M*s.n
    z = base.features(w, rates)
    with torch.no_grad():
        b, c = (t.numpy() for t in actor(z))
    if b.shape != (size+1,) or c.shape != (size+1, 11) or b.dtype != np.float64 or c.dtype != np.float64:
        raise ValueError("first needs double per-cell context coefficients")
    if fixed is not None:
        fixed = np.asarray(fixed)
        if (fixed.ndim != 1 or not len(fixed) or fixed.dtype.kind not in "iu"
                or fixed[-1] != size or (fixed < 0).any() or (fixed > size).any()):
            raise ValueError("invalid fixed path or missing stop")
    rates = np.ascontiguousarray(rates, dtype="d")
    if rates.shape != (AP, 8) or not np.isfinite(rates).all() or (rates < 0).any():
        raise ValueError("rates")
    if not np.isfinite(model.table).all():
        raise FloatingPointError("response")

    x = np.zeros((M, n), np.uint8)
    load = np.zeros(n+s.edges)
    ids, logp, masks, seq = [], [], [], []
    underflow, max_range, prev = 0, 0., -1
    lib = base._flow()
    h = lib.e192_flow(n, s.edges, *map(base.ptr, (s.route, s.dst, s.entry, s.work, s.mb,
                                                w.caps[w.t], rates, model.table)))
    if not h:
        raise base.native_error()
    try:
        with base.Prefix(s, w.pins) as prefix:
            for step in range(size+1):
                mask = prefix.choices(prev).astype(bool)
                raw = np.zeros((size+1, 5), dtype="d")
                if lib.e192_next(h, prev, base.ptr(mask), base.ptr(raw), base.ptr(load)):
                    raise base.native_error()
                d = base.contextual(raw, mask, n)
                if getattr(model, "scale", False):
                    d = base.rescale(d, mask)
                scores = _logits(b, c, d, mask, x.any(1))
                scores[~mask] = -np.inf
                centered = scores - np.max(scores)
                valid = centered[mask]
                if not np.isfinite(valid).all():
                    raise ArithmeticError("nonfinite first-coverage log weight")
                max_range = max(max_range, -float(valid.min()))
                lost = int((np.exp(valid) == 0).sum())
                underflow += lost
                normalizer = np.logaddexp.reduce(valid) if lost else np.log(np.exp(centered).sum())
                j = int(np.argmax(scores + base.race(rng, len(scores)))) if fixed is None else int(fixed[step])
                if not mask[j]:
                    raise ValueError("replay of infeasible action")
                ids.append(j)
                masks.append(mask)
                seq.append(d)
                logp.append(centered[j]-normalizer)
                if j == size:
                    break
                x.flat[j] = 1
                prev = j
        if ids[-1] != size or (fixed is not None and len(ids) != len(fixed)):
            raise ValueError("stop")
        w.check(x)
        return FirstTrace(z, np.stack(masks), np.stack(seq), np.asarray(ids, "int64"),
                          np.array(logp), x, load, factor, underflow, max_range)
    finally:
        lib.e192_finish(h)
