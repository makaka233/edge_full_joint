"""Synthetic accounting contracts, never reported as physical experiment data."""
from edge_joint.native7200.paths import PROJECT, PACKAGE, NATIVE, FIXTURES, CONFIG as CONFIG_DIR, TESTS, RESULTS
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT=PROJECT

from edge_joint.native7200.deployment_resources import holding_cost, switch_cost
from edge_joint.native7200.training_records import ENGINEERING_COLUMNS, settle_period, settled_record, write_engineering, write_reward_history


@pytest.fixture
def deployment():
    old = np.zeros((28, 32), dtype=bool)
    old[np.arange(28), np.arange(28)] = True
    layout = old.copy()
    layout[0, 0] = False
    layout[0, 1] = True
    return dict(old=old, layout=layout, action='REDEPLOY')


@pytest.mark.parametrize('action', ['BOOTSTRAP', 'KEEP', 'REDEPLOY'])
def test_original_arithmetic_and_arrival_owner(deployment, action):
    deployment['action'] = action
    if action != 'REDEPLOY':
        deployment['layout'] = deployment['old'].copy()
    cohort = dict(mean_penalized_s=.125, arrived=17, completed=15, timed_out=2)
    row = settled_record(7, deployment, cohort)
    expected = -(10 * .125 + holding_cost(deployment['layout'])
                 + switch_cost(deployment['old'], deployment['layout']))
    assert row == dict(
        gs=7, reward_raw=expected, e2e_penalized_ms=125., arrived=17,
        completed=15, timed_out=2, action=action,
        replicas=int(deployment['layout'].sum()),
        reward_source='FULL_PHYSICAL_ARRIVAL_PERIOD',
    )


def test_delayed_credit_uses_saved_layout_pair_not_live_layout(deployment):
    saved = {k: v.copy() if hasattr(v, 'copy') else v for k, v in deployment.items()}
    cohort = dict(mean_penalized_s=.4, arrived=1, completed=1, timed_out=0)
    expected = settled_record(2, saved, cohort)
    deployment['layout'][:] = True  # Simulates later layout; not this cohort's cost.
    history, calls = [], []

    class Learner:
        def settle(self, period, action, reward):
            assert history == []  # Original admission-before-history ordering.
            calls.append((period, action, reward))

    settle_period(2, saved, cohort, Learner(), history)
    assert history == [expected]
    assert calls == [(2, 'REDEPLOY', expected['reward_raw'])]
    assert np.array_equal(saved['layout'], saved['layout'].astype(bool))
    assert saved['layout'].sum() == 28


def test_failed_credit_is_not_recorded(deployment):
    class Learner:
        def settle(self, *args):
            raise RuntimeError('test admission failure')

    history = []
    cohort = dict(mean_penalized_s=0., arrived=0, completed=0, timed_out=0)
    with pytest.raises(RuntimeError, match='test admission failure'):
        settle_period(0, deployment, cohort, Learner(), history)
    assert history == []


def test_csv_order_and_precision_are_preserved(tmp_path):
    row = dict(gs=0, reward_raw=-3.2028164245657575,
               e2e_penalized_ms=311.54202453266583, arrived=181,
               completed=181, timed_out=0, action='BOOTSTRAP', replicas=393,
               reward_source='FULL_PHYSICAL_ARRIVAL_PERIOD')
    write_reward_history(tmp_path, 13, [row], 1)
    assert (tmp_path / 'seed13_raw.csv').read_bytes() == (
        b'gs,action,reward_raw,e2e_penalized_ms,arrived,completed,timed_out,replicas,reward_source\r\n'
        b'0,BOOTSTRAP,-3.2028164245657575,311.54202453266583,181,181,0,393,FULL_PHYSICAL_ARRIVAL_PERIOD\r\n'
    )


@pytest.mark.parametrize('periods', [[0, 0], [0], [1, 2]])
def test_missing_or_duplicate_credit_cannot_write_final_ledger(tmp_path, periods):
    with pytest.raises(RuntimeError, match='Missing/duplicate'):
        write_reward_history(tmp_path, 13, [dict(gs=i) for i in periods], 2)
    assert not (tmp_path / 'seed13_raw.csv').exists()


def test_engineering_output_never_changes_reward_history(tmp_path):
    row = dict.fromkeys(ENGINEERING_COLUMNS, 0)
    row.update(arrival_mode='source-thinning', rss_max_kib=-1)
    original = row.copy()
    write_engineering(tmp_path, 13, [row])
    content = (tmp_path / 'seed13_engineering.csv').read_text()
    assert content.splitlines()[0] == ','.join(ENGINEERING_COLUMNS)
    assert 'reward' not in content.splitlines()[0]
    assert row == original
