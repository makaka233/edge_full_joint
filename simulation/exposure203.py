"""Reconcile hardware assumptions against whole-system dispatch logs.
Nominal exposure is not a counterfactual time prediction.
"""
import json

import numpy as np

from training.physical203 import ROOT, make


def measure(folder, audit, arm):
    parts = []
    for cell in audit['cells']:
        if cell['arm'] != arm:
            continue
        seed = cell['seed']
        w = make(seed, 1, 'portfolio')
        with np.load(folder / f'{seed}_{arm}.npz') as data:
            counts = data['visits'][-1]
        matrix = w['mat_gflop'][:, None] / np.where(w['sku'] == 9124, 48., 537.6)
        memory = w['scan_mib'][:, None] * 2**20 / (w['gbps_core'] * 1e9)
        scalar = w['scalar_ms'][:, None] * .001 / w['v_cpu']
        np.testing.assert_allclose(matrix + memory + scalar, w['work'], rtol=1e-12)
        assert w['p'].max() <= w['cpu'].min()
        assert cell['stable']
        visits = counts / w['p'][:, None]
        parts.append([cell['N'], *(float(np.sum(visits * c)) for c in (matrix, memory, scalar))])
    total = np.sum(parts, axis=0)
    assert len(parts) == 8 and total[0] > 0
    return dict(requests=int(total[0]), **dict(zip(
        ['matrix_ms', 'read_ms', 'scalar_ms'], total[1:] * 1000 / total[0])))


def main():
    for label, baseline in [('portfolio_full', 'chains'), ('check_full', 'easy')]:
        folder = ROOT / label
        suffix = '_easy' if baseline == 'easy' else ''
        audit = json.loads((folder / f'audit{suffix}.json').read_text())
        results = {arm: measure(folder, audit, arm) for arm in [baseline, 'layers']}
        print(label, results)
        (folder / 'nominal_exposure.json').write_text(json.dumps(results, indent=2), encoding='utf8')


if __name__ == '__main__':
    main()
