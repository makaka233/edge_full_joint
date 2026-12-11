"""Prevent an incomplete run from passing a behavioral-equality audit."""
from edge_joint.native7200.paths import PROJECT, PACKAGE, NATIVE, FIXTURES, CONFIG as CONFIG_DIR, TESTS, RESULTS
import csv
import json
from pathlib import Path
import sys

import pytest

ROOT=PROJECT
from edge_joint.native7200.validation.compare_resume import complete_run


def make_run(folder, *, gs=(0, 1), status='DONE', requests=2,
             final_time=14401.50001, pending=False, reward=-1.):
    # Explicit test data, not a physical experiment or learned policy result.
    summary = dict(status=status, seed=13, gs=2, requests=requests, timeouts=0,
                   final_physical_seconds=final_time, final_physics_verify={'code': 0},
                   raw_rewards=[-1., -1.], e2e_ms=[100., 100.])
    (folder / 'seed13_summary.json').write_text(json.dumps(summary))
    for kind in ('raw', 'engineering'):
        columns = ('gs', 'arrived', 'completed', 'timed_out', 'reward_source',
                   'reward_raw', 'e2e_penalized_ms') if kind == 'raw' else ('gs', 'arrivals')
        with (folder / f'seed13_{kind}.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, columns)
            writer.writeheader()
            for period in gs:
                row = (dict(gs=period, arrived=1, completed=0 if pending else 1,
                            timed_out=0, reward_source='FULL_PHYSICAL_ARRIVAL_PERIOD',
                            reward_raw=reward, e2e_penalized_ms=100.)
                       if kind == 'raw' else dict(gs=period, arrivals=1))
                writer.writerow(row)


def test_complete_run_requires_nonempty_consistent_accounts(tmp_path):
    make_run(tmp_path)
    assert complete_run(tmp_path, 13)['requests'] == 2


@pytest.mark.parametrize('changes', [
    {'gs': ()}, {'gs': (0, 0)}, {'gs': (1, 0)}, {'gs': (0,)},
    {'status': 'PAUSED'}, {'requests': 3}, {'final_time': 14400.},
    {'pending': True}, {'reward': -2.},
])
def test_incomplete_or_inconsistent_accounts_are_rejected(tmp_path, changes):
    make_run(tmp_path, **changes)
    with pytest.raises(AssertionError):
        complete_run(tmp_path, 13)
