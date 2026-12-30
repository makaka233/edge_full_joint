"""Fold one H7 deployment into its exact score at the physical opportunity.

Immediate use after sampling, while the behavior policy is unchanged::

    mark = fold_path(actor, trace, step=k, seed=actual_d_seed)
    # Retain any separate physical-fitting inputs before releasing the Trace.
    del trace
    world.advance(mark.x)
    mark.check_execution(world.previous)
    visits.append(mark)

Use a clockscore192.ClockArm per arm with ordinary T marks, PathScore D marks
and the native S report. Pass these arms to *this* module's score_pair.
No path score is assigned to an individual draw. All log probabilities
in one D path have the same physical action time and cost-to-go.

The caller supplies masks from Prefix, a checked physical world, real stream
keys, disjoint parameter blocks and fixed policies over both trajectories.
No physics, sampling of new deployments, fitting or optimizer lives here.
"""
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256

import numpy as np
import torch

from training import clockscore192 as clock
from training.agent192 import ContextActor, M, Trace
from training.noise192 import race


require = clock._require
D_WIDTH = 3387  # the registered ContextActor only
TOL = 1.e-7


@dataclass(frozen=True, slots=True)
class PathScore:
    """Immutable receipt, using byte-owned arrays that cannot be made writable.

    'score' is d log p(ordered path)/d theta, flattened in actor.parameters()
    order. The log probability is not a marginal over all orders of X.
    """
    step: int
    seed: int
    actor_id: str
    replay_error: float
    _matrix: bytes
    _ids: bytes
    _lp: bytes
    _forced: bytes
    _score: bytes

    @property
    def x(self):
        return np.frombuffer(self._matrix, np.uint8).reshape(M, -1)

    @property
    def ids(self):
        return np.frombuffer(self._ids, np.int64)

    @property
    def lp(self):
        return np.frombuffer(self._lp, np.float64)

    @property
    def forced(self):
        return np.frombuffer(self._forced, np.bool_)

    @property
    def score(self):
        return np.frombuffer(self._score, np.float64)

    @property
    def nbytes(self):
        """Array payload, excluding Python metadata and the policy digest."""
        return sum(map(len, (self._matrix, self._ids, self._lp, self._forced, self._score)))

    def check_execution(self, actual):
        """Check the actual installed matrix, length and final STOP."""
        _matrix(actual)
        require(np.array_equal(self.x, actual), 'deployment changed')
        _actions(self.ids, actual)
        require(self.lp.shape == self.ids.shape == self.forced.shape
                and np.isfinite(self.lp).all() and (self.lp <= 1.e-12).all()
                and not self.lp[self.forced].any(), 'path likelihood')
        require(self.score.shape == (D_WIDTH,) and np.isfinite(self.score).all()
                and (not self.forced.all() or not self.score.any())
                and 0 <= self.replay_error <= TOL, 'path score')


def _matrix(x):
    require(isinstance(x, np.ndarray) and x.ndim == 2 and x.shape[0] == M and x.shape[1] > 0
            and x.dtype.kind in 'biu' and np.isin(x, (0, 1)).all() and x.any(1).all(), 'deployment')


def _actions(ids, x):
    require(isinstance(ids, np.ndarray) and ids.dtype == np.int64
            and ids.shape == (int(x.sum())+1,) and ids[-1] == x.size
            and np.array_equal(np.sort(ids[:-1]), np.flatnonzero(x)), 'ordered path or STOP')


def _identity(actor):
    h = sha256()
    for name, p in actor.named_parameters():
        require(p.device.type == 'cpu' and p.dtype == torch.float64 and p.requires_grad
                and torch.isfinite(p).all().item(), 'expected trainable finite H7 CPU doubles')
        h.update(name.encode()+b'\0')
        h.update(p.detach().numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def _behavior(actor, trace, seed):
    """Independently reproduce H7 NumPy scores and all keyed draws, including STOP."""
    z, x, ids = trace.z, trace.x, trace.ids
    require(isinstance(z, torch.Tensor) and z.shape == (*x.shape, 18)
            and z.device.type == 'cpu' and z.dtype == torch.float64
            and not z.requires_grad and torch.isfinite(z).all().item(), 'observation')
    shape = (len(ids), x.size+1)
    for a, dims, dtype in ((trace.mask, shape, np.bool_), (trace.dynamic, (*shape, 11), np.float64),
                           (trace.logp, (len(ids),), np.float64)):
        require(isinstance(a, np.ndarray) and a.shape == dims and a.dtype == dtype
                and np.isfinite(a).all(), 'incomplete trace')
    require((trace.logp <= 1.e-12).all(), 'invalid behavior probability')
    forced = trace.mask.sum(1) == 1
    require(not trace.logp[forced].any(), 'forced probability')
    b, coeff = (v.numpy() for v in actor(z))
    rng = np.random.default_rng(seed)
    occupied = np.zeros_like(x, dtype=bool)
    for chosen, legal, dynamic in zip(ids, trace.mask, trace.dynamic, strict=True):
        require(legal[chosen] and not legal[:-1][occupied.ravel()].any()
                and legal[-1] == occupied.any(1).all(), 'invalid prefix')
        logits = b+np.einsum('ij,ij->i', dynamic, coeff)
        require(np.isfinite(logits).all(), 'nonfinite logits')
        logits[~legal] = -np.inf
        # H7 consumes random words for all cells, also on forced transitions.
        require(int(np.argmax(logits+race(rng, len(logits)))) == chosen, 'sample replay')
        if chosen != x.size:
            occupied.flat[chosen] = True
    require(np.array_equal(x, occupied), 'path and action differ')
    return forced


def fold_path(actor: ContextActor, trace: Trace, *, step: int, seed: int) -> PathScore:
    """One local reverse pass. Safe under rollout no_grad, never writes Parameter.grad.

    Supply the exact initial seed of the H7 default_rng for this deployment.
    The ID authenticates parameter equality across receipts, not RNG provenance.
    """
    require(type(actor) is ContextActor and type(trace) is Trace and trace.factor is False,
            'expected an unfactored H7 ContextActor trace')
    require(not torch.is_inference_mode_enabled(), 'use no_grad, not inference_mode')
    step, seed = clock._key(step), clock._key(seed)
    _matrix(trace.x)
    _actions(trace.ids, trace.x)
    policy = _identity(actor)
    forced = _behavior(actor, trace, seed)
    with torch.enable_grad():
        chosen, full = trace.replay(actor)
        logp = chosen.detach().numpy()
        table = full.detach().numpy()
        error = float(np.max(np.abs(logp-trace.logp)))
        require(error <= TOL and not logp[forced].any() and np.isfinite(table[trace.mask]).all()
                and np.isneginf(table[~trace.mask]).all(), 'behavior logp replay')
        gradient = torch.autograd.grad(chosen.sum(), tuple(actor.parameters()))
        # Broadcast reductions may return strided gradients (e.g. one node).
        score = torch.cat([g.reshape(-1) for g in gradient]).detach().numpy()
    require(policy == _identity(actor), 'actor changed during path scoring')
    receipt = PathScore(step, seed, policy, error, trace.x.astype(np.uint8, copy=False).tobytes(),
                        trace.ids.tobytes(), trace.logp.tobytes(), forced.tobytes(), score.tobytes())
    receipt.check_execution(trace.x)
    return receipt


def _trigger(mark, k, fire, width):
    require(isinstance(mark, Mapping) and clock._field(mark, 'kind') == 'T'
            and clock._key(clock._field(mark, 'step')) == k, 'T clock')
    ids = clock._numeric(mark, 'ids', (1,), 'iu')
    lp = clock._numeric(mark, 'lp', (1,))
    masks = clock._numeric(mark, 'masks', (1, 1), 'u')
    require(ids[0] == fire and lp[0] <= 1.e-12 and masks.dtype == np.uint8 and masks[0, 0] == 0xc0,
            'T decision or mask')
    return clock._key(clock._field(mark, 'seed')), clock._numeric(mark, 'scores', (1, width))[0]


def _deployment(arm, width):
    """Align T and D by absolute opportunity, retaining earlier scores on holds."""
    trigger = clock._numeric(arm.arrays, 'trigger', (None,), 'i')
    k = len(trigger)
    require(k > 0 and trigger[0] == -1 and np.isin(trigger[1:], (0, 1)).all(), 'trigger')
    x = clock._numeric(arm.arrays, 'x', (k, M, None), 'biu')
    require(isinstance(arm.visits, Sequence) and len(arm.visits) == k-1+np.count_nonzero(trigger),
            'missing or extra visits')
    marks = iter(arm.visits)
    path_ids, seeds = set(), []
    increments = np.zeros((k, width+D_WIDTH))
    for j, fire in enumerate(trigger):
        if j:
            seed, increments[j, :width] = _trigger(next(marks), j, fire, width)
            seeds.append(seed)
        if fire:
            mark = next(marks)
            require(isinstance(mark, PathScore) and clock._key(mark.step) == j, 'D clock')
            mark.check_execution(x[j])
            require(isinstance(mark.actor_id, str) and len(mark.actor_id) == 64, 'actor ID')
            path_ids.add(mark.actor_id)
            seeds.append(clock._key(mark.seed))
            increments[j, width:] = mark.score
        else:
            clock._same(x[j], x[j-1], 'changed matrix on hold')
    require(len(path_ids) == 1 and len(set(seeds)) == len(seeds), 'actor or key changed')
    return increments.cumsum(0), set(seeds), path_ids.pop()


def score_pair(left: clock.ClockArm, right: clock.ClockArm, *, t_width=3, s_width=64) -> clock.PairScores:
    """Exact folded counterpart of clockscore192.score_pair, with H7 D blocks.

    The original _deployment requires a full [draws,parameters] score table.
    This adapter consumes one real D path gradient instead. Keep the original
    physical checks and S integral. Do not zip trajectories or fabricate rows.
    """
    dt, ds = clock._key(t_width), clock._key(s_width)
    require(dt > 0 and ds > 0, 'widths')
    for name in ('external_id', 'policy_id'):
        a = getattr(left, name)
        require(isinstance(a, str) and a.strip() and a == getattr(right, name), name)
    clock._same(clock._key(clock._field(left.row, 'hash')), clock._key(clock._field(right.row, 'hash')),
                'arrival digest')
    streams = [(clock._key(arm.s_key), clock._key(arm.s_arm)) for arm in (left, right)]
    require(streams[0] != streams[1] and all(j in (0, 1) for _, j in streams), 'S stream')
    la, ka, actor_a = _deployment(left, dt)
    lb, kb, actor_b = _deployment(right, dt)
    require(la.shape == lb.shape and left.arrays['x'].shape == right.arrays['x'].shape and actor_a == actor_b,
            'horizon, system or D actor mismatch')
    require(not (ka & kb) and not (ka | kb).intersection(s for s, _ in streams), 'T/D stream overlap')
    a, sa, ia, ha, n = clock._stream(left, len(la), ds)
    b, sb, ib, hb, m = clock._stream(right, len(lb), ds)
    require(n == m, 'request count')
    clock._same(ha, hb, 'external history')
    a, b = a[:, None], b[:, None]
    raw = .5*np.hstack((a*la+b*lb, ia+ib))
    paired = .5*np.hstack(((a-b)*(la-lb), ia+ib-b*sa-a*sb))
    g, p = raw.sum(0), paired.sum(0)
    require(np.isfinite(g).all() and np.isfinite(p).all(), 'nonfinite gradient')
    return clock.PairScores(n, float(.5*(a.sum()+b.sum())), g, p, raw, paired)
