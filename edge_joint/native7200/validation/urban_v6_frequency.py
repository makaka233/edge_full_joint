"""Same-policy V5 B subsets. No resampling, optimizer steps or simulated returns."""
from collections import Counter
from itertools import combinations
import json
from math import log, pi
from statistics import mean, median

import numpy as np

from edge_d.paired_readout import probes
from .environment_b import table
from .environment_b_pair import require
from .urban_v5 import DRAWS, SEEDS, TRAIN
from .urban_v5_training import _read


def _check(actual, expected, label):
    x, y = np.asarray(actual), np.asarray(expected)
    require(x.shape == y.shape and np.isfinite(x).all() and
            np.allclose(x, y, atol=1e-11, rtol=1e-10), 'V5 B mismatch: '+label)


def _vectors(batch, info, expected):
    u = np.asarray(info['probes'])
    _check(u, expected, 'registered probes')
    _check(u[::2], -u[1::2], 'antithetic pairs')
    gram = u[::2] @ u[::2].T
    _check(gram, np.diag(gram.diagonal()), 'orthogonal directions')
    _check([float(r['log_density']) for r in batch],
           -.5 * ((u*u).sum(1) + 4*log(2*pi)), 'train log density')
    y = np.array([float(r['reward']) for r in batch])
    _check(y, info['rewards'], 'training rewards')
    diff = y[::2] - y[1::2]
    _check(diff, info['differences'], 'paired differences')
    c = diff[:, None] * u[::2] / 2
    g = c.mean(0)
    norm = np.linalg.norm(g)
    _check(g, info['gradient'], 'score gradient')
    _check(norm, info['raw_gradient_norm'], 'gradient norm')
    # A zero pair has no defined direction. Never omit it or report a cosine of zero.
    require(norm > 0 and np.all(np.linalg.norm(c, axis=1) > 0), 'Undefined subset direction')
    _check(np.subtract(info['after'], info['before']), g/norm, 'normalized update')
    return c


def _subsets(seed, v, c):
    slots = [case[1] for case in TRAIN[v]]
    g = c.mean(0)
    energy = np.sum(c*c, axis=1)
    share = energy / energy.sum()
    peak = int(share.argmax())
    _check(energy.sum(), 16*(g@g), 'additive squared norms')
    for m in (1, 2, 4):
        rows, estimates = [], []
        for group in combinations(range(4), m):
            ids = list(group)
            h = c[ids].mean(0)
            estimates.append(h)
            cos = float((h@g) / (np.linalg.norm(h)*np.linalg.norm(g)))
            error = float(((h-g)@(h-g)) / (g@g))
            w = share[ids].sum()
            _check(cos, np.sqrt(w), 'cosine identity')
            _check(error, 1 + ((4/m)**2 - 8/m)*w, 'squared error identity')
            half = {(0, 1): 'first', (2, 3): 'second'}.get(group, '')
            ordered = ids[0] % m == 0 and ids[-1] == ids[0]+m-1
            rows.append(dict(seed=seed, step=v+1, gs=2*m, pairs=','.join(map(str, ids)),
                             slots=','.join(str(slots[i]) for i in ids), half=half,
                             dominant_slot=slots[peak], dominant_share=float(share[peak]),
                             cosine=cos, relative_squared_error=error,
                             weighted_projection=cos*m/4, ordered=ordered))
        _check(np.mean(estimates, axis=0), g, 'uniform subset average')
        _check(mean(r['relative_squared_error'] for r in rows), 4/m-1, 'uniform relative error')
        # Equal total path length, fixed parameters. This is not a sequence of new policies.
        total = sum(r['weighted_projection'] for r in rows if r['ordered'])
        for row in rows:
            row['ordered_projection'] = total if row['ordered'] else None
            yield row


def audit(root, out):
    """Cross-check train.csv against the batches and updates, then enumerate V5 B subsets."""
    train, _ = _read(root)
    rows = []
    for v, keys in enumerate(DRAWS):
        saved = json.loads((root/f'update{v+1}.json').read_bytes())
        expected = probes(keys).numpy()
        for s in SEEDS:
            batch = [r for r in train if r['policy']=='B' and
                     (int(r['seed']), int(r['version'])) == (s, v)]
            rows.extend(_subsets(s, v, _vectors(batch, saved[f's{s}_B'], expected)))

    by_gs = {}
    for gs in (2, 4, 8):
        group = [r for r in rows if r['gs']==gs]
        cos = [r['cosine'] for r in group]
        by_gs[str(gs)] = dict(
            subsets=len(group), median_cosine=median(cos), mean_cosine=mean(cos),
            below_half=sum(x < .5 for x in cos),
            mean_relative_squared_error=mean(r['relative_squared_error'] for r in group),
            median_ordered_projection=median(r['ordered_projection'] for r in group if r['ordered']))
    full = [r for r in rows if r['gs']==8]
    table(out/'frequency.csv', rows)
    return dict(new_gs=0, batches=len(full), rows=len(rows), by_gs=by_gs,
                dominant_slot_counts=dict(Counter(str(r['dominant_slot']) for r in full)),
                median_dominant_share=median(r['dominant_share'] for r in full),
                first_half_median_cosine=median(r['cosine'] for r in rows if r['half']=='first'),
                second_half_median_cosine=median(r['cosine'] for r in rows if r['half']=='second'))
