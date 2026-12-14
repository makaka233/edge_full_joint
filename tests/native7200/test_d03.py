"""D03 score, real boundary restore, and held-out failure bookkeeping."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import main
from comparison.d03 import (ARR, H, SCB, INITS, MILESTONES, TRAIN, VALID, actor_for,
                            evaluate_root, generator, initial, summarize)
from comparison.d03_review import diagnosis, verify_arm
from simulation.reward import holding_cost, switch_cost, system_reward
from training.deployment import Pair, startup_pair_loss


def test_d03_split_and_dispatch(tmp_path, monkeypatch, capsys):
    assert not set(TRAIN).intersection(VALID)
    assert len(INITS) == 2 and MILESTONES == (0, 1, 3, 6, 9, 12)
    assert generator(13, 1, 7401, 0).initial_seed() != generator(13, 1, 7401, 1).initial_seed()
    monkeypatch.setattr(main, 'RESULTS', tmp_path)
    assert main.main(['d03', '--dry-run', '--output', str(tmp_path/'D03/test')]) == 0
    output = capsys.readouterr().out
    assert 'comparison.d03' in output and '"physical_execution_possible": true' in output
    assert main.main(['d03', '--dry-run', '--review', str(tmp_path/'D03/test'),
                      '--output', str(tmp_path/'D03/check')]) == 0
    output = capsys.readouterr().out
    assert 'comparison.d03_review' in output and '"physical_execution_possible": false' in output
    assert not list(tmp_path.iterdir())


def test_d03_plateau_is_not_success():
    fixed = dict(startup=1., settled=4, weighted_ms=500., reward=-11.)
    rows = [dict(step=k, mean=dict(startup=.01, settled=0, weighted_ms=None, reward=None),
                 hold=fixed, history_bits=12 if k < 3 else 8, noise_bits=100 if k < 3 else 19)
            for k in MILESTONES]
    result = diagnosis(rows, fixed)
    assert result['plateau'] and result['early_history_loss']
    assert result['noise_contraction_steps'] == [3, 6, 9, 12]
    assert not result['effective_fast'] and result['dynamic_gain'] is None
    for row in rows[2:]:
        row['mean'] = fixed
    result = diagnosis(rows, fixed)
    assert result['fast_start'] and not result['effective_fast']
    for row in rows[2:]:
        row['mean'] = dict(fixed, weighted_ms=400., reward=-10.)
    assert diagnosis(rows, fixed)['effective_fast']


def test_d03_credit_keeps_failed_arm_and_only_actual_second_score():
    mu = torch.zeros(2, requires_grad=True)
    warm = torch.zeros_like(mu, requires_grad=True)
    eps, eta = torch.tensor([1., 2.]), torch.tensor([3., 4.])
    pair = Pair(mu.detach(), eps, .5, None, None)
    loss = startup_pair_loss(mu, pair, [60, 360], [None, (warm, -eta)])
    loss.backward()
    torch.testing.assert_close(mu.grad, eps*300/480)
    torch.testing.assert_close(warm.grad, eta*120/480)
    a, b = (torch.zeros_like(mu, requires_grad=True) for _ in range(2))
    da, db = torch.autograd.grad(startup_pair_loss(mu, pair, [480, 300], [(a, eta), (b, -eta)]), (a, b))
    torch.testing.assert_close(da, -eta*.5)
    torch.testing.assert_close(db, eta*.125)
    for invalid in ([240, 0], [-1, 0], [None, 0], [481, 0]):
        with pytest.raises(ValueError):
            startup_pair_loss(mu, pair, invalid, [None, None])
    with pytest.raises(ValueError):
        startup_pair_loss(mu, pair, [0, 239], [None, (warm, -eta)])
    delta = torch.autograd.grad(startup_pair_loss(mu, pair, [1, 1], [None, None]), mu)[0]
    torch.testing.assert_close(delta, torch.zeros_like(mu))


def test_d03_no_partial_mean():
    rows = [dict(name=f'static-{s}', outcomes={'hold': dict(
        complete=None if s == VALID[0] else dict(reward=-1, e2e_ms=100, counts=[2, 3]),
        second=None if s == VALID[0] else {}, startup=0 if s == VALID[0] else 1)}) for s in VALID]
    result = summarize(rows, [])['static']
    assert result == dict(n=4, startup=.75, reached_second=3, settled=3, weighted_ms=None, reward=None)


def test_d03_live_request_snapshot_and_settlement(tmp_path):
    rows = np.zeros(4, dtype=ARR)
    rows['t'] = [1., H-1e-5, H+1., 2*H-1e-5]
    rows['id'] = rows['user'] = np.arange(4)
    tape = SimpleNamespace(seed=0, cut=[0, 2, 4, 4], rows=rows, times=rows['t'], identity='tiny')
    counts = np.zeros((32, 10), dtype=int)
    counts[0, 0] = 2
    tape.history = lambda: SimpleNamespace(macro_time=H, period=2, history=[counts])
    schedule = SCB(lambda owner, when, stage, obs, mask: next(i for i in range(32) if mask[i]))
    x = initial(41).astype(bool)
    masks, audit = {}, {}
    result = evaluate_root(tmp_path, schedule, tape, x, 'tiny',
                           {'dynamic': (actor_for(13).eval(), None)}, masks, audit)
    assert result['prefix']['pending'] == [1] and audit['seconds'] == 60
    for mode, row in result['outcomes'].items():
        full = row['complete']
        assert full['counts'] == [2, 2] and row['passed'] == 480 and row['seconds'] > H
        second = masks['tiny-'+mode+'-1']
        verify_arm([result['prefix'], row['second']], [x, second], row)
        with pytest.raises(AssertionError):
            verify_arm([result['prefix'], row['second']], [x, second], dict(row, passed=479))
        assert full['raw'] == [system_reward(full['means'][0], holding_cost(x)),
                               system_reward(full['means'][1], holding_cost(second), switch_cost(x, second))]
        assert full['p99_ms'] >= full['p95_ms'] > 0
