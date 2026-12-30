"""H10 registration, prefix and receipt tests without workers or native code."""
import json
from pathlib import Path

import pytest

from research.REBUILD192 import quartet_panels as qp


def test_exact_registered_development_grid():
    jobs = list(qp.plan())
    baseline = [j for j in qp.ep.plan('ext_full_1') if j['update'] <= 1536]
    assert len(jobs) == len({j['name'] for j in jobs}) == 36
    assert qp.train_args() == ['study192', 'quartet', 'learn', '--run', 'h10_quartet',
        '--seed', '1931001', '--steps', '12', '--pairs', '2', '--updates', '1536', '--workers', '4']
    assert qp.SHORT == (0, 8, 24, 48, 96, 160, 256, 384, 512, 640, 768, 896,
                        960, 992, 1000, 1024, 1152, 1280, 1408, 1536)
    assert qp.LONG == (48, 512, 1000, 1536)
    for job, ref in zip(jobs, baseline, strict=True):
        assert all(job[k] == ref[k] for k in ('first', 'systems', 'steps', 'at', 'update'))
        assert job['cmd'][4:] == ['study192', 'quartet', 'validate', '--run', job['name'],
            '--source', 'h10_quartet', '--first', str(job['first']), '--systems', str(job['systems']),
            '--steps', str(job['steps']), '--workers', '2', '--at', *map(str, job['at'])]
        assert job['name'] == f"h10_quartet_dev_{job['first']}_{job['update']}"
    assert sum(len(j['at'])*j['systems'] for j in jobs) == 512
    assert sum(len(j['at'])*j['systems']*j['steps'] for j in jobs) == 16512
    with pytest.raises(ValueError):
        list(qp.plan('ext_full_1'))


def lines(rows):
    return b''.join((json.dumps(r)+'\n').encode() for r in rows)


def sample():
    pairs = [(0, 1), (2, 3), (0, 2), (1, 3), (0, 3), (1, 2)]
    updates = [dict(update=i, delta=.02 if i == 1 else 0., changed=1,
                    pair=[dict(arms=p, max_error=1.e-8) for p in pairs]) for i in (1, 2)]
    episodes = [dict(update=i, seed=1931001, steps=12, split='fit', observations=i-1,
                     index=qp.estate(i), arm=a, hash=94+i, requests=7000+i, nodes=25,
                     source_count=1, integration_error=0.) for i in (1, 2) for a in range(4)]
    return updates, episodes


def test_one_system_four_arms_and_real_zero_updates():
    assert qp.estate(1) == 12199432449672116418
    u, e = map(lines, sample())
    row = qp.committed(u, e, 2)
    assert row['nonzero'] == 1 and row['zero_updates'] == [2]
    assert (row['systems'], row['episodes'], row['deployments']) == (2, 8, 96)
    assert row['episodes_sha'] == qp.ep.digest(e)
    assert qp.committed(u+b'{', e+b'{', 2) == row
    assert qp.committed(u[:-1], e, 2) is None
    assert qp.committed(u, e[:-1], 2) is None


@pytest.mark.parametrize('field,value', [('index', 12), ('hash', 123), ('requests', 42),
    ('source_count', 2), ('integration_error', 2.e-6), ('observations', 2), ('arm', 0)])
def test_reject_spurious_source_and_misaligned_arms(field, value):
    u, e = sample()
    e[-1][field] = value
    with pytest.raises(ValueError):
        qp.committed(lines(u), lines(e), 2)


def test_validate_all_matchings_and_cumulative_changes():
    for change in ('order', 'error', 'missing', 'count', 'delta'):
        u, e = sample()
        pairs = u[1]['pair']
        if change == 'order':
            pairs[4], pairs[5] = pairs[5], pairs[4]
        elif change == 'error':
            pairs[-1]['max_error'] = 1.001e-7
        elif change == 'missing':
            del pairs[2:]
        elif change == 'count':
            u[1]['changed'] = 2
        else:
            u[1]['delta'] = float('nan')
        with pytest.raises(ValueError):
            qp.committed(lines(u), lines(e), 2)


def test_final_close_and_no_budget_padding(monkeypatch):
    u, e = map(lines, sample())
    monkeypatch.setattr(qp, 'BUDGET', 2)
    for a, b in ((u+b'{', e), (u, e+b'{')):
        with pytest.raises(ValueError):
            qp.committed(a, b, 2)
    monkeypatch.setattr(Path, 'is_file', lambda p: True)
    monkeypatch.setattr(Path, 'read_bytes', lambda p: u if p.name == 'updates.jsonl' else e)
    monkeypatch.setattr(qp.ep, 'pending_json', lambda _: None)
    job = dict(update=2, at=[2])
    assert qp.ledger(job) is None
    summary = dict(changed=1, systems=2, updates=2, episodes=8, deployments=96)
    monkeypatch.setattr(qp.ep, 'pending_json', lambda _: summary)
    assert qp.ledger(job)['nonzero'] == 1
    summary['changed'] = 2
    with pytest.raises(ValueError):
        qp.ledger(job)


def test_only_intended_dev_reuse(monkeypatch):
    job = next(qp.plan())
    ref = next(qp.ep.plan(qp.REFERENCE))
    entries = {job['name']: job['cmd'][4:], ref['name']: ref['cmd'][4:],
               qp.SOURCE: qp.train_args(), qp.REFERENCE: qp.ep.train_args(qp.REFERENCE)}
    monkeypatch.setattr(Path, 'glob', lambda p, _: [p/n/'run.json' for n in (*entries, 'offline')])
    monkeypatch.setattr(qp.ep, 'pending_json', lambda p: dict(revision='abc')
                        if p.parent.name == 'offline' else dict(argv=['entry', *entries[p.parent.name]]))
    assert qp.domains() == 5
    entries['unregistered'] = ref['cmd'][4:]
    with pytest.raises(ValueError):
        qp.domains()
    entries['unregistered'] = qp.train_args()
    with pytest.raises(ValueError):
        qp.domains()


def test_waiting_or_mismatched_ext_receipt(monkeypatch):
    job = next(qp.plan())
    ext = {'19401000': [98, 920, 'history', 'opening']}
    record = dict(job=next(qp.ep.plan(qp.REFERENCE))['name'], event='started', external=ext, sha='abc')
    monkeypatch.setattr(Path, 'is_file', lambda _: True)
    monkeypatch.setattr(Path, 'read_bytes', lambda _: lines([record]))
    assert qp.reference(job, ext) is None
    record['event'] = 'finished'
    assert qp.reference(job, ext)['summary'] == 'abc'
    with pytest.raises(ValueError):
        qp.reference(job, {'19401000': [98, 920, 'different', 'opening']})


def test_checked_job_observation_counts_and_complete_receipt(monkeypatch):
    job = next(qp.plan())
    names = qp.ep.panel_files(job)
    keys = {f'{qp.SOURCE}-{u}-base': u for u in job['at']}
    rows = {}
    for i in range(job['first'], job['first']+job['systems']):
        rows[f'{i}.json'] = {k: [dict(index=i, split='dev', arm=0, steps=12, seed=qp.ep.eval_seed(i),
            update=None, observations=u, integration_error=0., hash=9, requests=20, total=15,
            delay=.75, backlog=1, copies=40)] for k, u in keys.items()}
    result = dict(requests=240, peak=1, cases=12, delay=.75, median=.75, severe=0, copies=40)
    rows.update({'run.json': {}, 'sources.json': {k: 'digest' for k in keys},
                 'summary.json': dict(wall=1, results={k: result for k in keys})})
    monkeypatch.setattr(Path, 'iterdir', lambda p: (p/n for n in names))
    monkeypatch.setattr(qp.ep, 'read', lambda p: rows[p.name])
    monkeypatch.setattr(qp, 'sha', lambda _: 'digest')
    monkeypatch.setattr(qp, 'ledger', lambda _: dict(updates=48, nonzero=47))
    monkeypatch.setattr(qp, 'metadata', lambda *args: None)
    monkeypatch.setattr(qp, 'training_source', lambda: ({}, 'digest'))
    monkeypatch.setattr(qp, 'reference', lambda *args: None)
    seen = []
    def physical(p, r):
        seen.append(p.name)
        return 'history', 'opening'
    monkeypatch.setattr(qp.ep, 'physical', physical)
    checked = qp.check(job)
    assert len(set(seen)) == 48
    event = dict(job=job['name'], event='finished', **checked)
    monkeypatch.setattr(Path, 'read_bytes', lambda _: lines([event]))
    assert qp.complete(job)
    event['event'] = 'started'
    assert not qp.complete(job)
    event['event'] = 'finished'
    rows['19401000.json'][f'{qp.SOURCE}-48-base'][0]['observations'] = 96
    assert not qp.complete(job)
