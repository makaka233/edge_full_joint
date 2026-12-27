"""Compare frozen initialization and pre-update teachers on the same REBUILD175 pairs.

Run from the project root:
python -B research/REBUILD175/transfer.py --run F_175001_b --until 20
No checkpoint, simulation advance or parameter update. Static path incidence
is reconstructed from the original scenario table by pressure.py.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[name] = '1'

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.REBUILD175.diagnose import R, read, compare
from research.REBUILD175.pressure import path_incidence
from training.learn175 import AREA, Learner


def initial(meta):
    for source in ('agents/actor175.py', 'agents/physics175.py',
                   'simulation/native/scenario.hpp', 'training/learn175.py'):
        if hashlib.sha256((ROOT / source).read_bytes()).hexdigest() != meta['source'][source]:
            raise RuntimeError(f'initialization source changed: {source}')
    torch.manual_seed(meta['seed'])
    # The policy is initialized before the teacher in the actual training run.
    # Reconstruct that exact RNG state rather than calling Physical() directly.
    return Learner(meta['variant']).physics.eval()


def metrics(truth, pred):
    cpu = slice(0, 704)
    wire = slice(704, 2992)
    a, b = truth.sum(1), pred.sum(1)
    mask = abs(a) > 1.e-5
    def score(q, p):
        return dict(correct=int(((q*p > 0) & (abs(q) > 1.e-5)).sum()),
                    informative=int((abs(q)>1.e-5).sum()),
                    ratio_to_zero=compare(q, p),
                    mae=float(abs(p-q).mean()) if len(q) else None,
                    median_ae=float(np.median(abs(p-q))) if len(q) else None)
    result = score(a,b)
    for key, span in [('cpu', cpu), ('wire', wire)]:
        result[key] = score(truth[:,span].sum(1), pred[:,span].sum(1))
        result[key]['coordinate_ratio_to_zero'] = compare(truth[:,span], pred[:,span])
    result['aligned_abs_delta_fraction'] = (
        float(np.sum(abs(a[mask]) * (a[mask]*b[mask] > 0)) / np.sum(abs(a[mask])))
        if mask.any() else None)
    return result


def summaries(y, init, before):
    total = y.sum(1)
    e0 = abs(init.sum(1)-total)
    e1 = abs(before.sum(1)-total)
    s0, s1 = init.sum(1)*total > 0, before.sum(1)*total > 0
    informative = abs(total) > 1.e-5
    masks = dict(all=np.ones(len(y),bool), small=abs(total) < AREA,
                 large=abs(total) >= AREA, extreme=abs(total) >= 100*AREA)
    out = {}
    for name, m in masks.items():
        out[name] = dict(n=int(m.sum()),
                         initial=metrics(y[m], init[m]),
                         pre_update=metrics(y[m], before[m]),
                         smaller_error=int(((e1 < e0) & m).sum()),
                         larger_error=int(((e1 > e0) & m).sum()),
                         direction_fixed=int((~s0 & s1 & m & informative).sum()),
                         direction_lost=int((s0 & ~s1 & m & informative).sum()),
                         error_ratio_to_initial=compare((total-init.sum(1))[m],
                                                        (before.sum(1)-init.sum(1))[m]))
    return out


@torch.no_grad()
def audit(run, rows, start):
    meta = json.loads((run/'run.json').read_text('utf8'))
    model = initial(meta)
    route = torch.from_numpy(path_incidence().astype('uint8').reshape(1024,104).T.copy())
    truth, init, before, details = [], [], [], []
    keys = ('h','valid','previous','residual','nodes','stages','links','alpha',
            'feedback','t','detail','joint','carry')
    for row in rows:
        if 1 < row['step'] < start:
            continue
        with np.load(run/row['trace'], allow_pickle=False) as d:
            i, j = 2*row['pair'], 8
            x = torch.from_numpy(d['x']).float()
            obs = {k:torch.from_numpy(d[k]) for k in keys}
            obs['beta'] = torch.from_numpy(d['demand_beta'])
            for k, v in obs.items():
                if not torch.equal(v[i],v[j]):
                    raise AssertionError(f"not common boundary {row['step']} {k}")
            obs['routes'] = route.repeat(len(x),1,1)
            frozen = model(obs,x)['y'].numpy()
            online = d['prediction']
            if row['step'] == 1:
                check = float(np.max(abs(frozen - online)))
                np.testing.assert_array_equal(frozen, online)
            if row['step'] < start:
                continue
            def delta(v):
                return v[i].astype('float64')-v[j].astype('float64')
            a, p0, p1 = (delta(d['boundary_dwell']),
                          delta(frozen[:,3296:]),delta(online[:,3296:]))
            # Logging subtracts in float32, then accumulates in double. Use
            # this convention only for the replay check. The audit itself
            # follows diagnose.py and promotes both operands before subtraction.
            for v,key in ((d['boundary_dwell'],'delta_actual'),
                          (online[:,3296:],'delta_pred')):
                np.testing.assert_allclose((v[i]-v[j]).sum(dtype='float64'),
                                           row[key],rtol=1.e-10,atol=1.e-5)
            truth.append(a)
            init.append(p0)
            before.append(p1)
            details.append(dict(step=row['step'], main=i, fork=j, split=row['split'],
                                bits=row['swap_bits'], actual=float(a.sum()),
                                initial=float(p0.sum()), pre_update=float(p1.sum())))
    report = summaries(*map(np.stack,(truth,init,before)))
    return dict(run=run.name, seed=meta['seed'], commit=meta['commit'], start=start,
                until=rows[-1]['step'], first_update_max_abs_replay_error=check,
                units='ordinary-period request seconds, main minus fork',
                large_min=AREA, extreme_min=100*AREA,
                comparison='same observed pair, frozen seed versus forward before each update',
                notes='extreme is a subset of large, error ratios use sums of squares, '
                      'CPU and wire metrics use the same grouping by total true difference',
                groups=report, pairs=details)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', required=True)
    p.add_argument('--until', required=True, type=int)
    p.add_argument('--start', type=int, default=1)
    args = p.parse_args()
    if not 1 <= args.start <= args.until:
        p.error('require 1 <= start <= until')
    run = (R / args.run).resolve()
    if run.parent != R.resolve():
        p.error('use an existing REBUILD175 run name')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    output = audit(run, read(run,args.until),args.start)
    dest = run / f'transfer_{args.start:04d}_{args.until:04d}.json'
    dest.write_text(json.dumps(output,indent=2,allow_nan=False),encoding='utf8')
    print(dest, 'initial replay max error',output['first_update_max_abs_replay_error'])
    for name, z in output['groups'].items():
        print(name, z['n'], 'correct and SSE/zero', *[
            (z[m]['correct'],z[m]['ratio_to_zero']) for m in ('initial','pre_update')],
            'closer/further',z['smaller_error'],z['larger_error'])


if __name__ == '__main__':
    main()
