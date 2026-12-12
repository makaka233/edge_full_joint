"""Two-factor paired diagnostic. Physical replay is a separate, gated command."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import traceback

import numpy as np
import torch

from edge_d.graph_action import DELTA
from edge_d.score_calibration import StartupScale
from edge_d.urban_graph import UrbanGraphPolicy, observe
from ..paths import RESULTS, PROJECT
from .environment_b_design import legal
from .urban_graph_audit import fingerprint, identity, save
from .urban_graph_history import load_prefix
from .urban_score_metrics import decompose, compare


ROOT = RESULTS / 'URBAN_D_SCORE_20261213'
BASE = RESULTS / 'URBAN_D_GRAPH_20261213' / 'check'
CASES = list(product((13, 14), (23, 26), (0, 4, 8)))
ARMS = 'ABCD'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def experiment_identity():
    info = identity()
    files = [PROJECT / 'edge_d/score_calibration.py',
             PROJECT / 'research' / ROOT.name / 'PROTOCOL.md',
             Path(__file__), Path(__file__).with_name('urban_score_metrics.py')]
    info['source_sha256'].update({p.relative_to(PROJECT).as_posix(): digest(p) for p in files})
    return info


def record(action, hw, state, expected=None):
    sol = action.solution
    x = sol.matrix
    require(legal(x, hw), 'Infeasible output')
    fingerprint_x = sha256(x).hexdigest()
    fingerprint_z = sha256(action.latent.numpy()).hexdigest()
    if expected is not None:
        require(expected['matrix_sha256'] == fingerprint_x and expected['latent_sha256'] == fingerprint_z,
                'Failed exact original reproduction')
    row_counts = x.sum(1)
    used = (x.T @ state.constraints.sizes).sum(0) / state.constraints.capacities.sum(0)
    return dict(matrix_hex=np.packbits(x).tobytes().hex(), matrix_sha256=fingerprint_x,
                latent_sha256=fingerprint_z, replicas=int(x.sum()), singles=int((row_counts == 1).sum()),
                full_rows=int((row_counts == 32).sum()), ram=float(used[0]), ssd=float(used[1]),
                objective=sol.objective, upper_bound=sol.upper_bound, solver_s=sol.seconds)


def matrix(row):
    x = np.unpackbits(np.frombuffer(bytes.fromhex(row['matrix_hex']), np.uint8)).reshape(28, 32).astype(bool)
    require(sha256(x).hexdigest() == row['matrix_sha256'], 'Action bytes disagree')
    return x


def check_shift(a, b, offset):
    k = round(offset / DELTA)
    diff = torch.round(a.latent / DELTA) - torch.round(b.latent / DELTA)
    require(bool((diff == k).all()), 'Shift perturbed relative integer scores')
    change = int(a.solution.matrix.sum()) - int(b.solution.matrix.sum())
    require(k * change >= 0, 'Violation of monotonicity')


def case(seed, day, period, *, cold_cache=None):
    torch.set_num_threads(1)
    hw, hist, evidence = load_prefix(day, period)
    truth = read(BASE / f'seed{seed}_day{day}_p{period}.json')
    require(evidence == read(BASE / f'history_{day}_{period}.json'), 'Input provenance drift')
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = UrbanGraphPolicy().eval()
    require(fingerprint(model) == truth['model_sha256'], 'Weight drift')
    state = observe(hw, **hist)
    scores = model.scores(state)
    cold = observe(hw, counts=hist['counts'][:0], utilization=hist['utilization'][:0], old=None)
    with torch.no_grad():
        scale = StartupScale.fit(model.scores(cold))
    result = dict(seed=seed, day=day, period=period, input=evidence, model=truth['model_sha256'],
                  offset=scale.offset, sigma=scale.sigma, variance_ratio=(.5/scale.sigma)**2,
                  decomposition=decompose(scores.detach().numpy()), means={}, samples={a:[] for a in ARMS})
    if cold_cache is not None:
        require(period == 0 and seed == 13, 'Recovery limited to failed identical inputs')
        state.constraints.time_limit_s = 240.
    if cold_cache:
        means = cold_cache
        require(torch.equal(means[0].mean, scores.double()), 'Cold mean cache mismatch')
        result['mean_reused_from'] = 's13_day23_p0'
    else:
        means = []
        for a in 'AB':
            print('MEAN', seed, day, period, a, flush=True)
            means.append(scale.propose(state.constraints, scores, a))
        if cold_cache is not None:
            cold_cache.extend(means)
    check_shift(*means, scale.offset)
    for arm, action in zip('AB', means):
        result['means'][arm] = record(action, hw, state, truth['mean'] if arm == 'A' else None)
    for k in range(4):
        key = seed*10000 + day*100 + period + k*1000000
        draws = {}
        for arm in ARMS:
            g = torch.Generator().manual_seed(key)
            draw = scale.propose(state.constraints, scores, arm, generator=g)
            draws[arm] = draw
            item = record(draw, hw, state, truth['sample'] if arm == 'A' and k == 0 else None)
            grad = torch.autograd.grad(draw.log_density, scores)[0]
            sigma = scale.parameters(arm)[1]
            torch.testing.assert_close(grad, ((draw.latent-draw.mean.detach()) / sigma**2).float())
            item.update(key=key, log_density=float(draw.log_density.detach()), score_norm=float(grad.norm()))
            result['samples'][arm].append(item)
        for a, b in [('A','B'), ('C','D')]:
            check_shift(draws[a], draws[b], scale.offset)
        eps = [(draws[a].latent-draws[a].mean.detach())/scale.parameters(a)[1] for a in ARMS]
        for other in eps[1:]:
            torch.testing.assert_close(eps[0], other, rtol=0, atol=1e-10)
    result['metrics'] = {}
    for arm in ARMS:
        m = result['means']['A' if arm in 'AC' else 'B']
        samples = result['samples'][arm]
        metrics = compare(matrix(m), [matrix(x) for x in samples])
        for key in ('replicas', 'singles', 'full_rows', 'ram', 'ssd'):
            metrics['mean_'+key] = m[key]
            metrics['sample_'+key] = float(np.mean([x[key] for x in samples]))
        result['metrics'][arm] = metrics
    require(fingerprint(model) == truth['model_sha256'], 'Parameter mutation')
    return result


def summarize(rows):
    report = {}
    for seed in (13, 14):
        group = [row for row in rows if row['seed'] == seed]
        require(len(group) == 6 and len({(x['offset'],x['sigma']) for x in group}) == 1,
                'Expected a frozen per-initialization calibration')
        weights = [.5 if not x['period'] else 1. for x in group]
        metrics = {}
        for a in ARMS:
            metrics[a] = {k:float(np.average([r['metrics'][a][k] for r in group], weights=weights))
                          for k in group[0]['metrics'][a]}
        for a in 'BCD':
            metrics[a]['aligned_without_diversity_loss'] = (
                metrics[a]['mean_hamming'] < metrics['A']['mean_hamming']
                and metrics[a]['marginal_error'] < metrics['A']['marginal_error']
                and metrics[a]['pair_hamming'] >= metrics['A']['pair_hamming'])
        report[str(seed)] = metrics
    return report


def audit(out, previous=None):
    errors, rows = [], []
    if previous is not None:
        # Locked first run. Copy only verified full cases, never accept a
        # time-limited solution. Both dates have exactly the same cold input.
        seal = sha256(b''.join(p.read_bytes() for p in sorted(previous.glob('*.json')))).hexdigest()
        require(seal == 'e3564e16105dfccd4942ceedef556154c4c0cdcf75547532739706d7a7d98478',
                'Unrecognized partial run')
        cache = []
        for args in CASES:
            name = 's%d_day%d_p%d' % args
            if (previous / (name + '.failure.json')).is_file():
                row = case(*args, cold_cache=cache)
            else:
                row = read(previous / (name + '.json'))
            save(out / (name + '.json'), row)
            rows.append(row)
            print('VERIFIED', name, flush=True)
        finish(out, rows)
        return
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs = [(args, pool.submit(case, *args)) for args in CASES]
        for args, task in jobs:
            name = 's%d_day%d_p%d' % args
            try:
                row = task.result()
                save(out / (name + '.json'), row)
                rows.append(row)
                print('PASS', name, flush=True)
            except Exception:
                errors.append(name)
                save(out / (name + '.failure.json'), dict(traceback=traceback.format_exc()))
                traceback.print_exc()
    require(not errors, f'No physical replay allowed. Failed cases {errors}')
    finish(out, rows)


def finish(out, rows):
    save(out/'summary.json', dict(status='verified', actions=len(rows)*18, metrics=summarize(rows),
         hashes={p.name:digest(p) for p in sorted(out.glob('*.json'))}))


def selected(folder):
    summary = read(folder/'summary.json')
    require(summary['status'] == 'verified' and summary['actions'] == 216, 'Incomplete zero-GS audit')
    expected = {'s%d_day%d_p%d.json' % t for t in CASES} | {'identity.json'}
    require(set(summary['hashes']) == expected and
            all(digest(folder/name) == v for name,v in summary['hashes'].items()), 'Evidence mismatch')
    recorded = read(folder/'identity.json')['source_sha256']
    current = experiment_identity()['source_sha256']
    # The original certified batch predates --reuse-references. The driver
    # gained that flag after scoring; every policy and metric file must match.
    driver = Path(__file__).relative_to(PROJECT).as_posix()
    if recorded[driver] == 'ec9608cc7dec84078dea7bb3deae140b45259af9759af6af0926c05fddced68b':
        current[driver] = recorded[driver]
    require(recorded == current, 'Score source changed')
    cases = {23:{}, 26:{}}
    for seed, day, period in CASES:
        if period:
            continue
        row = read(folder/f's{seed}_day{day}_p0.json')
        require((row['seed'], row['day'], row['period']) == (seed,day,0), 'Wrong case')
        for arm in ARMS:
            if arm in 'AB':
                cases[day][f's{seed}_{arm}_mean'] = matrix(row['means'][arm])
            cases[day][f's{seed}_{arm}_sample'] = matrix(row['samples'][arm][0])
    return cases


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--output', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--physics-from', type=Path)
    mode.add_argument('--complete-from', type=Path)
    parser.add_argument('--reuse-references', type=Path)
    parser.add_argument('--density', action='store_true',
                        help='Run the separate Q/M density audit (18 GS with --physics-from)')
    args = parser.parse_args()
    if args.density:
        if args.complete_from or args.reuse_references:
            parser.error('Density uses its own locked controls')
        from .urban_density_audit import run
        run(args.output.resolve(), args.physics_from)
        return
    if args.reuse_references and not args.physics_from:
        parser.error('Reference reuse requires --physics-from')
    out = args.output.resolve()
    if ROOT.resolve() not in out.parents:
        parser.error(f'Use a new directory below {ROOT}')
    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=False)
    info = experiment_identity()
    if args.physics_from is None:
        if args.complete_from:
            info.update(continuation_of=read(args.complete_from/'identity.json')['commit'],
                        offline_time_limit_s=240, reused_complete=10)
        save(out/'identity.json', info)
        audit(out, args.complete_from)
    else:
        from .urban_score_physics import run_physics
        folder = args.physics_from.resolve()
        cases = selected(folder)
        del info['new_physical_gs']
        info.update(score_summary_sha256=digest(folder/'summary.json'), planned_gs=26,
                    replay_code_sha256=digest(Path(__file__).with_name('urban_score_physics.py')))
        save(out/'identity.json', info)
        run_physics(out, cases, args.reuse_references)


if __name__ == '__main__':
    main()
