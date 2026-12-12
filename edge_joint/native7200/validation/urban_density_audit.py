"""Coupled row-count and host allocation audit, isolated from policy training."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import traceback

import numpy as np
from scipy import optimize
import torch

from edge_d.density_head import DensityHead
from edge_d.graph_action import DELTA, FeasibleHead, Proposal
from edge_d.score_calibration import StartupScale
from edge_d.urban_graph import UrbanGraphPolicy, observe
from ..paths import PROJECT
from .urban_density_physics import ROOT, OLD, SCORES_SHA, SEEDS
from .urban_graph_audit import fingerprint, save
from .urban_graph_history import _sealed, load_prefix
from .urban_score_audit import (CASES, digest, experiment_identity, matrix, read,
                                record, require)
from .urban_score_metrics import compare


def identity():
    info = experiment_identity()
    files = [PROJECT/'edge_d/density_head.py', PROJECT/'research'/ROOT.name/'PROTOCOL.md',
             Path(__file__), Path(__file__).with_name('urban_density_physics.py'),
             Path(__file__).with_name('urban_score_physics.py')]
    info['source_sha256'].update({p.relative_to(PROJECT).as_posix(): digest(p) for p in files})
    info.update(control_sha256=SCORES_SHA, sigma=.5, q_limit_s=30, m_limit_s=240)
    return info


def matched(head, action):
    """Offline comparator ONLY. Re-optimize B under Q's realized total."""
    x = action.solution.matrix
    control = FeasibleHead(head.sizes, head.capacities)
    total = int(x.sum())
    control.constraints += (optimize.LinearConstraint(np.ones((1, x.size)), total, total),)
    control.time_limit_s = 240.
    z = action.latent.cpu().numpy()
    m = control.solve(z)
    k = np.rint(z / DELTA).astype(np.int64)
    require(m.matrix.sum() == total and m.objective >= k[x].sum()
            and action.solution.objective >= m.objective + head.prefix[m.matrix.sum(1)].sum(),
            'Control total or objective ordering failed')
    return Proposal(m, action.mean, action.latent, None)


def counts(x, head):
    rows = x.sum(1)
    heavy = rows[head.sizes[:, 0] >= 2.75]
    return dict(by_stage=rows.tolist(), heavy=int(heavy.sum()), heavy_singles=int((heavy == 1).sum()),
                row_sd=float(rows.std()), density=float(x.mean()))


def describe(action, head, hw, state):
    return dict(**record(action, hw, state), **counts(action.solution.matrix, head))


def one(model, scale, seed, day, period, old):
    hw, hist, evidence = load_prefix(day, period)
    require((old['seed'], old['day'], old['period']) == (seed, day, period)
            and old['input'] == evidence and old['model'] == fingerprint(model)
            and old['offset'] == scale.offset, 'Different model, calibration or history')
    state = observe(hw, **hist)
    scores = model.scores(state)
    head = DensityHead(state.constraints.sizes, state.constraints.capacities)
    require(0 < head.rho < .5 and head.time_limit_s == 30., 'Unregistered score law')
    q, m = [], []
    controls = [old['means']['B'], *old['samples']['B']]
    for k in range(-1, 4):
        key = None if k < 0 else 10000*seed + 100*day + period + k*1000000
        generator = None if key is None else torch.Generator().manual_seed(key)
        print('Q', seed, day, period, key, flush=True)
        draw = scale.propose(head, scores, 'B', generator=generator)
        item = describe(draw, head, hw, state)
        expected = controls[k+1]
        require(item['latent_sha256'] == expected['latent_sha256'] and key == expected.get('key'),
                'Different B and Q scores or key')
        if key is not None:
            grad = torch.autograd.grad(draw.log_density, scores)[0]
            torch.testing.assert_close(grad, ((draw.latent-draw.mean.detach()) / .25).float())
            item.update(key=key, log_density=float(draw.log_density.detach()), score_norm=float(grad.norm()))
        q.append(item)
        print('SOLVED', seed, day, period, key, item['replicas'], item['solver_s'], flush=True)
        if period == 0 and k <= 0:
            print('M', seed, day, key, flush=True)
            other = matched(head, draw)
            row = describe(other, head, hw, state)
            row['key'] = key
            row['moved'] = int((other.solution.matrix & ~draw.solution.matrix).sum())
            row['between_stages'] = int(np.maximum(0, np.subtract(item['by_stage'], row['by_stage'])).sum())
            m.append(row)
    require(fingerprint(model) == old['model'], 'Parameter mutation')
    b = [dict(**r, **counts(matrix(r), head)) for r in controls]
    return dict(seed=seed, day=day, period=period, model=old['model'], input=evidence,
                rho=head.rho, margins=head.margins.tolist(), offset=scale.offset, Q=q, M=m, B=b)


def summarize(rows):
    metrics = {}
    for seed in SEEDS:
        group = [r for r in rows if r['seed'] == seed]
        require(len(group) == 6 and len({r['offset'] for r in group}) == 1, 'Incomplete seed')
        weights = [.5 if not r['period'] else 1. for r in group]
        metrics[seed] = {}
        for arm in ('B', 'Q'):
            cold = [r[arm][0]['matrix_sha256'] for r in group if not r['period']]
            require(len(set(cold)) == 1, 'Cold action was not reproducible')
            raw = []
            for r in group:
                mean, *samples = r[arm]
                rec = compare(matrix(mean), [matrix(s) for s in samples])
                for field in ('replicas', 'singles', 'heavy', 'heavy_singles', 'row_sd', 'ram', 'ssd'):
                    rec['mean_'+field] = mean[field]
                    rec['sample_'+field] = np.mean([s[field] for s in samples])
                raw.append(rec)
            metrics[seed][arm] = {k:float(np.average([r[k] for r in raw], weights=weights)) for k in raw[0]}
    return metrics


def name(args):
    return 's%d_day%d_p%d.json' % args


def audit(out):
    archive = OLD/'completed'
    seals = json.loads(_sealed(archive/'summary.json', SCORES_SHA))['hashes']
    hw, hist, _ = load_prefix(23, 0)
    cold = observe(hw, **hist)
    models = {}
    for seed in SEEDS:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            model = UrbanGraphPolicy().eval()
        with torch.no_grad():
            models[seed] = model, StartupScale.fit(model.scores(cold))

    def worker(seed):
        for args in CASES:
            if args[0] != seed:
                continue
            file = name(args)
            try:
                old = json.loads(_sealed(archive/file, seals[file]))
                row = one(*models[seed], *args, old)
                save(out/file, row)
                print('PASS', file, flush=True)
            except Exception:
                save(out/(file+'.failure.json'), dict(traceback=traceback.format_exc()))
                traceback.print_exc()

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(worker, SEEDS))
    require(all((out/name(t)).is_file() for t in CASES), 'Incomplete audit. Physics blocked.')
    rows = [read(out/name(t)) for t in CASES]
    save(out/'summary.json', dict(status='verified', metrics=summarize(rows),
         actions={a:sum(len(r[a]) for r in rows) for a in 'QM'},
         hashes={p.name:digest(p) for p in sorted(out.glob('*.json'))}))


def selected(folder):
    summary = read(folder/'summary.json')
    expected = {name(t) for t in CASES} | {'identity.json'}
    require(summary['status'] == 'verified' and summary['actions'] == {'Q':60, 'M':8}
            and set(summary['hashes']) == expected
            and all(digest(folder/p) == v for p, v in summary['hashes'].items()), 'Unverified scores')
    require(read(folder/'identity.json')['source_sha256'] == identity()['source_sha256'], 'Source drift')
    cases = {23:{}, 26:{}}
    for t in CASES:
        seed, day, period = t
        row = read(folder/name(t))
        require((row['seed'], row['day'], row['period']) == t
                and len(row['Q']) == 5 and len(row['M']) == (0 if period else 2), 'Wrong case')
        if period:
            continue
        for idx, mode in enumerate(('mean', 'sample')):
            key = None if not idx else 10000*seed + 100*day
            for arm in 'QM':
                a = row[arm][idx]
                require(a.get('key') == key and a['latent_sha256'] == row['B'][idx]['latent_sha256'],
                        'Control pairing changed')
                cases[day][f's{seed}_{arm}_{mode}'] = matrix(a)
    return cases


def run(out, physics_from):
    require(ROOT.resolve() in out.parents, f'Choose a fresh folder under {ROOT}')
    torch.set_num_threads(1)
    info = identity()
    if physics_from:
        from .urban_density_physics import run as replay
        folder = physics_from.resolve()
        cases = selected(folder)
        del info['new_physical_gs']
        info.update(planned_gs=18, score_summary_sha256=digest(folder/'summary.json'))
    out.mkdir(parents=True, exist_ok=False)
    save(out/'identity.json', info)
    if physics_from:
        replay(out, cases)
    else:
        audit(out)
