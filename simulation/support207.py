"""Necessary long-run work inequalities. No placement or policy uses this audit."""
import numpy as np
from scipy.special import ndtr


def support(w):
    # Gaussian tilting by exp(.30*local) shifts the mean of the Gaussian
    # entering Phi for content by .28*.30. All OU factors are stationary
    # and ergodic. The 96 equally spaced phases of the daily cosine sum to 0.
    mean_scale = .7+.6*ndtr(.28*.30/np.sqrt(2))
    rate = w['base'].sum(0)*mean_scale
    off = w['offset'][:-1]
    avail = w['speed']*.775
    pieces = w['reference_seconds']*rate[w['biz']]
    whole = np.add.reduceat(pieces, off)
    R, S = (np.add.reduceat(w[k], off) for k in ('r','s'))
    fits = (R[:,None] <= w['ram']+1e-9) & (S[:,None] <= w['ssd']+1e-9)
    each = ((w['r'][:,None] <= w['ram']+1e-9) & (w['s'][:,None] <= w['ssd']+1e-9))
    def ratio(need, available):
        return [float(a/b) if b>0 else (None if a>0 else 0.) for a,b in zip(need,available)]
    single = ratio(whole, fits @ avail)
    stage = ratio(pieces, each @ avail)
    # Every subset of whole services can use at most the union of their sites,
    # even under unconstrained redeployment and perfect clairvoyance.
    masks = np.arange(1, 2**len(whole))[:,None]
    selected = ((masks >> np.arange(len(whole))) & 1).astype(bool)
    cap = (selected @ fits) @ avail
    demand = selected @ whole
    k = np.argmax(np.divide(demand, cap, out=np.full_like(cap, np.inf), where=cap>0))
    return dict(mean_scale=mean_scale, expected_hz=w['base'].sum(), names=w['names'],
                whole_sites=fits.sum(1), whole_pressure=single, stage_pressure=stage,
                total_pressure=whole.sum()/avail.sum(), blocked=bool(np.any(demand>cap+1e-10)),
                critical_services=w['names'][selected[k]], critical_demand=demand[k],
                critical_supply=cap[k], critical_ratio=ratio([demand[k]],[cap[k]])[0])
