"""EXP125R2 deterministic loss weights for retained macro critic records.

Only the fixed simulation length and already observed period enter these
weights. No rewards, target values, actions or future outcomes are inspected.
The weights apply to critic losses, never to old deployment actor scores.
"""
from __future__ import annotations
import math


def _configuration(world_length, block_size):
    if (int(world_length) != world_length or int(block_size) != block_size
            or world_length < 1 or block_size < 1 or world_length % block_size):
        raise ValueError('Positive integer simulation length divisible by update block required')
    return int(world_length), int(block_size), int(world_length // block_size)


def prefix_loss_weights(observed_through, *, balanced=False, world_length=168, block_size=8):
    """Return one weight for each retained actual period 1..observed_through.

    For original mean loss every weight is 1 / observed_through. In the
    balanced condition a period first admitted at boundary j receives
    M / (N * (M-j+1)) each time it is presented. Summed through the real
    endpoint N, every period has weight M/N and total mass remains M.

    The caller must SUM these weighted losses, not average them again and not
    normalize the weights within each update. Per-update mass intentionally
    changes; it is reported by ``nominal_weight_audit``. A shorter observed
    prefix is not claimed to have equal accumulated period weights.
    """
    n, k, m = _configuration(world_length, block_size)
    if (int(observed_through) != observed_through or observed_through < k
            or observed_through > n or observed_through % k):
        raise ValueError('Observed frontier must be a real completed update boundary')
    h = int(observed_through)
    if not balanced:
        return [1. / h] * h
    return [m / (n * (m - ((period-1)//k))) for period in range(1, h+1)]


def nominal_weight_audit(*, balanced=False, world_length=168, block_size=8, observed_through=None):
    """Exact deterministic schedule audit; no optimizer or physical execution.

    ``effective_period_count`` is the Kish count of accumulated nominal loss
    weights. It is NOT the count of independent transitions, gradients or
    statistically independent samples; correlations are not estimated here.
    """
    n, k, m = _configuration(world_length, block_size)
    h = n if observed_through is None else observed_through
    prefix_loss_weights(h, balanced=balanced, world_length=n, block_size=k)
    cumulative=[0.] * int(h)
    presentations=[0] * int(h)
    updates=[]
    for frontier in range(k, int(h)+1, k):
        weights=prefix_loss_weights(frontier, balanced=balanced, world_length=n, block_size=k)
        for i, weight in enumerate(weights):
            cumulative[i] += weight
            presentations[i] += 1
        updates.append(dict(observed_through=frontier, presented=frontier,
            loss_mass=math.fsum(weights), minimum_weight=min(weights), maximum_weight=max(weights)))
    mass=math.fsum(cumulative)
    return dict(balanced=bool(balanced),simulation_length=n,block_size=k,
        observed_through=int(h),true_endpoint_reached=int(h)==n,
        independent_period_records=int(h),sample_presentations=sum(presentations),
        optimizer_boundaries=len(updates),cumulative_loss_mass=mass,
        cumulative_weight_ratio=max(cumulative)/min(cumulative),
        effective_period_count=mass*mass/math.fsum(w*w for w in cumulative),
        period_weights=[dict(period=i+1,presentations=presentations[i],
            cumulative_weight=w) for i,w in enumerate(cumulative)],updates=updates,
        interpretation='Nominal critic loss coefficients only, not independent physical samples or actual Adam influence.')
