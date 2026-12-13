"""Subset geometry is conditional on a single archived actor, never on a retrained one."""
import csv
import json

import numpy as np
import pytest

from edge_joint.native7200.validation import urban_v6_frequency as freq
from edge_joint.native7200.validation.urban_v5 import ROOT


def test_registered_subset_audit(tmp_path):
    report = freq.audit(ROOT/'run', tmp_path)
    json.dumps(report, allow_nan=False)
    with (tmp_path/'frequency.csv').open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == report['rows'] == 16*11
    assert report['batches'] == 16 and report['new_gs'] == 0
    assert report['dominant_slot_counts']['6'] == 12
    for gs, size, below, mse in [('2',64,47,3), ('4',96,43,1), ('8',16,0,0)]:
        stat = report['by_gs'][gs]
        assert stat['subsets'] == size and stat['below_half'] == below
        assert stat['mean_relative_squared_error'] == pytest.approx(mse)
    assert report['by_gs']['4']['median_ordered_projection'] == pytest.approx(.593734636)
    assert report['first_half_median_cosine'] == pytest.approx(.209776332)
    assert report['second_half_median_cosine'] == pytest.approx(.977692939)


@pytest.mark.parametrize('field', ['log_density', 'reward', 'differences', 'probes', 'gradient', 'after'])
def test_inconsistent_saved_credit(field):
    root = ROOT/'run'
    with (root/'train.csv').open(encoding='utf-8', newline='') as stream:
        batch = [r for r in csv.DictReader(stream) if r['arm'].startswith('s15_B_v0_')]
    info = json.loads((root/'update1.json').read_bytes())['s15_B']
    expected = np.array(info['probes'])
    if field in ('log_density', 'reward'):
        batch[0][field] = '0'
    elif field == 'probes':
        info[field][0][0] += 1
    else:
        info[field][0] += 1
    with pytest.raises(ValueError, match='V5 B mismatch'):
        freq._vectors(batch, info, expected)
