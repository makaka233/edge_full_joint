"""Exact finite probability tree and memory-only ledger tests, no simulator or policy import."""
from copy import deepcopy
from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from training.clockscore192 import ClockArm, _deployment, score_pair


THETA = np.array([.41, -.26, .36])
WIDTHS = (1, 1, 1)


def bernoulli(theta, feature):
    p = 1./(1.+np.exp(-feature*theta))
    for j, prob in enumerate((1.-p, p)):
        yield j, prob, (j-p)*feature


def mark(kind, step, side, ids, scores, probabilities, masks):
    return dict(kind=kind, step=step, seed=1000*side + 10*step + int(kind == 'D'),
                ids=np.array(ids), scores=np.array(scores)[:, None],
                lp=np.log(probabilities), masks=np.packbits(masks, axis=1))


def deployment(theta, t, side):
    # One stage, two sites. Either order is possible, each path includes STOP.
    for i, p, a in bernoulli(theta, 1.+.25*t):
        for extra, q, b in bernoulli(theta, -.7+.1*i+.25*t):
            x = np.zeros((1, 2), np.uint8)
            x[0, i] = 1
            ids, scores, mass = [i], [a, b], [p, q]
            masks = [[1, 1, 0], [i, 1-i, 1]]
            if extra:
                x[0, 1-i] = 1
                ids.append(1-i)
                scores.append(0.)
                mass.append(1.)
                masks.append([0, 0, 1])
            ids.append(2)
            yield x, p*q, mark('D', t, side, ids, scores, mass, masks)


def dispatch(x, theta, t):
    if x.sum() == 1:
        yield int(x.argmax()), 1., 0.
    else:
        yield from bernoulli(theta, .9+.2*t)


def tree(theta, side=0):
    """Each assignment is an exact branch, with two requests and no stochastic draws."""
    wt, wd, ws = theta
    for x, p, d0 in deployment(wd, 0, side):
        for j, r, s0 in dispatch(x, ws, 0):
            for fire, q, g in bernoulli(wt, 1.+.3*j):
                tm = mark('T', 1, side, [fire], [g], [q], [[1, 1]])
                suffix = deployment(wd, 1, side) if fire else [(x, 1., None)]
                for y, u, d1 in suffix:
                    for k, v, s1 in dispatch(y, ws, 1):
                        # Request 0: 1 s of residence before S. Request 1:
                        # arrives at 14399, dispatches at 14400.5 during drain.
                        a = 1.+(1.+2*j+.25*x.sum())
                        b = 1.5+(1.+k+.5*(k != j)+.2*fire+.125*y.sum())
                        yield p*r*q*u*v, (x, y, d0, tm, d1, r, v, s0, s1, a, b)


def record(branch, side=0):
    x, y, d0, tm, d1, r, v, s0, s1, a, b = branch
    free0, free1 = int(x.sum()>1), int(y.sum()>1)
    f = np.zeros((16, 24))
    f[:, 18] = f[:, 19] = np.arange(1, 17)*900.
    f[-1, 19] = 14399.+b
    f[[0, -1], :2] = 1
    f[0, 2:4], f[-1, 2:4] = a, b
    f[:, 20:23] = f[:, 3].cumsum()[:, None]
    f[-1, 4] = 1
    f[[0, -1], 5:7] = 1
    f[0, 7], f[-1, 7] = free0, free1
    f[:, 8] = f[:, 3]
    i0 = (a-1.)*s0
    i1 = i0 + b*s0 + (b-1.5)*s1
    state = np.array([[7200., a, a, np.log(r), s0, i0],
                      [14399.+b, a+b, a+b, np.log(r)+np.log(v), s0+s1, i1]])
    counts = np.array([[8, 1, 1, 0, 1, free0], [16, 2, 2, 0, 2, free0+free1]], np.uint64)
    z = dict(trigger=np.array([-1, int(d1 is not None)]), x=np.stack([x, y]), frame=f,
             history=f[:, 0, None, None].astype(int), state=state, counts=counts)
    row = dict(hash=19, requests=2, decisions=2, free=free0+free1,
               total=a+b, elapsed_physical=14399.+b)
    final = dict(sum_logp=state[-1, 3], score=[s0+s1], gradient=[i1], events=2, free=free0+free1,
                 drain_events=1, drain_free=free1, final_area=a+b)
    visits = [d0, tm] if d1 is None else [d0, tm, d1]
    return ClockArm(z, visits, row, final, 'same-system-tape', 'same-frozen-policy', 123456, side)


def objective(theta):
    return sum(p*(branch[-2]+branch[-1]) for p, branch in tree(theta))


def test_exact_joint_expectation_matches_objective_derivative():
    arms = [[(p, record(branch, side)) for p, branch in tree(THETA, side)] for side in (0, 1)]
    assert len(arms[0]) == len(arms[1]) == 46
    np.testing.assert_allclose(sum(p for p, _ in arms[0]), 1., atol=1.e-15)
    raw, paired = np.zeros(3), np.zeros(3)
    area = 0.
    for (p, a), (q, b) in product(*arms):
        result = score_pair(a, b, WIDTHS)
        assert result.requests == 2
        raw += p*q*result.raw
        paired += p*q*result.paired
        area += p*q*result.area
    eps = 2.e-5
    finite = np.array([(objective(THETA+e) - objective(THETA-e))/(2*eps) for e in np.eye(3)*eps])
    assert (np.abs(finite) > 1.e-4).all()
    np.testing.assert_allclose(area, objective(THETA), rtol=1.e-12)
    np.testing.assert_allclose(raw, finite, rtol=1.e-7, atol=1.e-9)
    np.testing.assert_allclose(paired, finite, rtol=1.e-7, atol=1.e-9)
    print('exact expectation, raw, paired, max FD error', area, raw, paired,
          max(np.max(np.abs(g-finite)) for g in (raw, paired)))


def mixed():
    left = next(b for _, b in tree(THETA) if b[4] is None and b[0].sum() == 2)
    right = next(b for _, b in tree(THETA, 1) if b[4] is not None and b[0].sum() == 1
                 and b[1].sum() == 2 and b[-1] != left[-1])
    return record(left), record(right, 1)


def test_exact_event_clock_and_independent_opportunity_baseline():
    a, b = mixed()
    result = score_pair(a, b, WIDTHS)
    assert len(a.visits) == 2 and len(b.visits) == 3
    assert result.paired_intervals[0, 0] == 0.
    assert result.paired_intervals.shape == (2, 3)
    expected = np.zeros(3)
    for own, other in ((a, b), (b, a)):
        total = own.row['total']
        opp = other.row['total']
        cost0 = own.arrays['state'][0, 1]
        other0 = other.arrays['state'][0, 1]
        for mark_ in own.visits:
            suffix = total-opp
            if mark_['step']:
                suffix -= cost0-other0
            expected[int(mark_['kind']=='D')] += .5*suffix*mark_['scores'].sum()
        s0, s = own.arrays['state'][:, 4]
        expected[2] += .5*((total-1.-opp)*s0 +
                           (total-cost0-1.5-(opp-other0))*(s-s0))
    np.testing.assert_allclose(result.paired, expected, atol=1.e-12)
    naive = .5*sum(np.diff(np.r_[0., e.arrays['state'][:, 1]])@e.arrays['state'][:, 4]
                   for e in (a, b))
    assert abs(naive-result.raw[2]) > 1.e-4
    np.testing.assert_allclose(score_pair(b, a, WIDTHS).paired, expected, atol=1.e-12)


def test_equal_number_of_calls_must_still_use_absolute_opportunities():
    a, b = mixed()
    for arm, t in ((a, 1), (b, 2)):
        x, _, d0 = next(deployment(.1, 0, arm.s_arm))
        y, _, d1 = next(deployment(.1, t, arm.s_arm))
        seq = [d0]
        trig = np.array([-1, int(t == 1), int(t == 2)])
        for k in (1, 2):
            seq.append(mark('T', k, arm.s_arm, [trig[k]], [.3], [.5], [[1, 1]]))
            if k == t:
                seq.append(d1)
        arm3 = replace(arm, visits=seq, arrays=dict(trigger=trig, x=np.stack([x, x, y])))
        td, _ = _deployment(arm3, WIDTHS)
        assert td[0, 0] == 0 and td[t, 1] != td[t-1, 1]
        assert td[3-t, 1] == td[2-t, 1]


@pytest.mark.parametrize('bad', ['hash', 'shared_s', 'shared_td', 'policy', 'tape', 'history',
                                 'missing_d', 'extra_t', 'stop', 'masked', 'hold', 'forced',
                                 'time', 'open', 'missing_s', 'early_end', 'events', 'drain_free',
                                 'integral', 'infinite', 'step', 'truncated', 'wrong_width'])
def test_invalid_pairs_are_rejected(bad):
    a, b = deepcopy(mixed())
    if bad == 'hash':
        b.row['hash'] += 1
    elif bad == 'shared_s':
        b = replace(b, s_arm=0)
    elif bad == 'shared_td':
        b.visits[0]['seed'] = a.visits[0]['seed']
    elif bad == 'policy':
        b = replace(b, policy_id='other')
    elif bad == 'tape':
        b = replace(b, external_id='other')
    elif bad == 'history':
        b.arrays['history'] = np.repeat(b.arrays['history'], 2, axis=1)
        b.arrays['history'][:, 0] = 0
    elif bad == 'missing_d':
        b.visits.pop()
    elif bad == 'extra_t':
        b.visits.insert(0, b.visits[1])
    elif bad == 'stop':
        b.visits[0]['ids'][-1] = 1
    elif bad == 'masked':
        b.visits[0]['masks'][0] = 0
    elif bad == 'hold':
        a.arrays['x'][1, 0, 0] = 0
    elif bad == 'forced':
        a.visits[0]['scores'][-1] = .1
    elif bad == 'time':
        b.arrays['frame'][7, 19] += 1
    elif bad == 'open':
        b.arrays['frame'][-1, 23] = 1
    elif bad == 'missing_s':
        del b.s_report['gradient']
    elif bad == 'early_end':
        b.s_report['final_area'] -= 1
    elif bad == 'events':
        b.arrays['counts'][-1, 4] = 1
    elif bad == 'drain_free':
        b.s_report['drain_free'] = 2
    elif bad == 'integral':
        b.s_report['gradient'][0] += 1
    elif bad == 'infinite':
        b.arrays['state'][-1, 4] = np.inf
    elif bad == 'step':
        b.visits[-1]['step'] = 0
    elif bad == 'truncated':
        b.arrays['trigger'] = b.arrays['trigger'][:1]
    else:
        b.visits[0]['scores'] = b.visits[0]['scores'].ravel()
    with pytest.raises(ValueError):
        score_pair(a, b, WIDTHS)



def test_existing_clock_events_when_requested():
    """Opt-in read-only regression. No simulator, weights restored or training dependencies."""
    import hashlib
    import json
    import os
    from pathlib import Path

    folder = os.getenv('CLOCKSCORE_PROBE')
    if not folder:
        pytest.skip('set CLOCKSCORE_PROBE to an archived s_clock evidence directory')
    folder = Path(folder)
    manifest = json.loads((folder/'summary.json').read_bytes())['hashes']
    for name, h in manifest.items():
        assert hashlib.sha256((folder/name).read_bytes()).hexdigest() == h
    discrepancies = []
    for ix in (19298061, 19298062):
        arms, paths = [], []
        for side in (0, 1):
            tag = f'{ix}_{side}'
            record_ = json.loads((folder/f'{tag}.json').read_bytes())
            with np.load(folder/f'{tag}.npz', allow_pickle=False) as f:
                fields = ('frame', 'trigger', 'counts', 'state', 'history', 'x')
                z = {name: f[name] for name in fields}
                def stamp(keys):
                    return hashlib.sha256(b''.join(f[name].tobytes() for name in keys)).hexdigest()
                external = stamp(('cdf', 'caps'))
                policy = stamp(('weights_T', 'weights_D', 'weights_S'))
                marks = []
                for item in record_['TD_keys']:
                    code = item['kind']+str(item['step'])
                    marks.append(dict(**item, **{k: f[code+'_'+k] for k in ('lp', 'ids', 'masks', 'scores')}))
                events, scores, remaining = f['events'], f['event_score'], f['post_action_area']
                s = events[:, 0] == 2
                drain = s & (events[:, 2] >= len(z['frame'])*900)
                free = events[:, 6] == 0
                # These archives did not save the separate probe-end object.
                # Reconstitute its numerical fields from the terminal native
                # snapshot, then check against the independent full event sum.
                last = z['state'][-1]
                final = dict(events=s.sum(), free=(s & free).sum(), drain_events=drain.sum(),
                             drain_free=(drain & free).sum(), final_area=last[1], sum_logp=last[3],
                             score=last[4:68], gradient=last[68:])
                arms.append(ClockArm(z, marks, record_['row'], final, external, policy,
                                     record_['S_key'], record_['S_counter_arm']))
                paths.append((events[:, 1].astype(int), scores, remaining))
        assert len(arms[0].visits) != len(arms[1].visits)
        result = score_pair(*arms)
        raw, paired = np.zeros_like(result.raw), np.zeros_like(result.paired)
        for side, (steps, scores, remaining) in enumerate(paths):
            opposite = arms[1-side].arrays['state'][:, 1]
            baseline = opposite[-1] - np.r_[0., opposite[:-1]][steps]
            raw += .5*(remaining@scores)
            paired += .5*((remaining-baseline)@scores)
        for expected, measured in ((raw, result.raw), (paired, result.paired)):
            for sl in (slice(0, 3), slice(3, 8), slice(8, 72)):
                err = np.linalg.norm(expected[sl]-measured[sl])/max(1., np.linalg.norm(expected[sl]))
                discrepancies.append(err)
                assert err < 1.e-8
    print('max clock gradient relative error:', max(discrepancies))
