"""Static, paired CP-SAT encodings; no environment creation or simulator call.

Run at project root, e.g. python research/REBUILD159/solver_encoding_benchmark.py
The resources and observed demand are read from preserved experimental evidence.
This is solver engineering evidence, never a deployment-policy training sample.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import time

import numpy as np
import ortools
from ortools.sat.python import cp_model


class FirstSolution(cp_model.CpSolverSolutionCallback):
    def __init__(self):
        super().__init__()
        self.seconds = None

    def on_solution_callback(self):
        if self.seconds is None:
            self.seconds = float(self.wall_time)


def solve_case(case, need, caps, encoding):
    scores, utility = np.array(case['scores']), np.array(case['utility'])
    table = utility[:, None] * np.log(np.arange(1, 33))
    divisor = max(1., float(abs(scores).max()), float(abs(table).max()))
    score = np.rint(scores * (100000. / divisor)).astype(np.int64)
    table = np.rint(table * (100000. / divisor)).astype(np.int64)
    model = cp_model.CpModel()
    x = [[model.new_bool_var(f'x_{i}_{j}') for j in range(32)] for i in range(22)]
    for row in x:
        model.add(sum(row) >= 1)
    for j in range(32):
        for r in range(2):
            model.add(sum(int(need[i, r])*x[i][j] for i in range(22)) <= int(caps[j, r]))
    objective = [int(score[i, j])*x[i][j] for i in range(22) for j in range(32)]
    for i in range(22):
        if not table[i].any():
            continue
        if encoding == 'element':
            index = model.new_int_var(0, 31, f'count_minus_one_{i}')
            model.add(index+1 == sum(x[i]))
            benefit = model.new_int_var(0, int(table[i, -1]), f'log_count_utility_{i}')
            model.add_element(index, table[i].tolist(), benefit)
            objective.append(benefit)
        elif encoding == 'incremental':
            z = [model.new_bool_var(f'count_ge_{i}_{k}') for k in range(2, 33)]
            model.add(sum(x[i]) == 1 + sum(z))
            for a, b in zip(z[:-1], z[1:], strict=True):
                model.add(a >= b)
            objective.append(int(table[i, 0]))
            objective.extend(int(table[i, k]-table[i, k-1])*z[k-1] for k in range(1, 32))
        elif encoding in ('hypograph', 'minimum'):
            if (np.diff(table[i], n=2) > 0).any():
                raise ValueError('supporting lines require verified discrete concavity')
            count = sum(x[i])
            benefit = model.new_int_var(0, int(table[i, -1]), f'log_count_utility_{i}')
            lines = [int(table[i, k])+int(table[i, k+1]-table[i, k])*(count-(k+1))
                     for k in range(31)]
            if encoding == 'minimum':
                model.add_min_equality(benefit, lines)
            else:
                for line in lines:
                    model.add(benefit <= line)
            objective.append(benefit)
        else:
            raise ValueError(encoding)
    model.maximize(sum(objective))
    assert not model.validate(), model.validate()
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = 0
    solver.parameters.randomize_search = False
    solver.parameters.max_time_in_seconds = 3.
    solver.parameters.relative_gap_limit = 0.
    solver.parameters.absolute_gap_limit = 0.
    first = FirstSolution()
    started = time.perf_counter()
    status = solver.solve(model, first)
    result = dict(case=case['id'], encoding=encoding, status=solver.status_name(status),
                  seconds=time.perf_counter()-started, first_incumbent_seconds=first.seconds,
                  branches=int(solver.num_branches), conflicts=int(solver.num_conflicts),
                  table_nonconcave_rows=int((np.diff(table, n=2, axis=1) > 0).any(1).sum()),
                  divisor=divisor)
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        matrix = np.array([[solver.value(v) for v in row] for row in x], dtype=np.int64)
        copies = matrix.sum(1)
        assert (copies >= 1).all() and (matrix.T @ need <= caps).all()
        direct = int((score*matrix).sum()+table[np.arange(22), copies-1].sum())
        assert direct >= round(solver.objective_value)
        if encoding != 'hypograph':
            assert direct == round(solver.objective_value)
        gap = max(0., solver.best_objective_bound-direct)
        result.update(objective=float(direct), solver_objective=float(solver.objective_value),
                      auxiliary_slack=int(direct-round(solver.objective_value)),
                      bound=float(solver.best_objective_bound),
                      gap=float(gap), relative_gap=float(gap/max(1.,abs(direct))),
                      copies=int(copies.sum()), per_stage=copies.tolist(), legal=True,
                      exact_integer_objective=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--samples', type=int, default=64)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--output', default='runs/results/REBUILD159/encoding_benchmark')
    parser.add_argument('--encodings', nargs='+', default=['element', 'incremental'])
    args = parser.parse_args()
    source = Path('runs/results/REBUILD159/action_interface_probe.json')
    resource = json.loads(source.read_text())
    need, caps = np.array(resource['need']), np.array(resource['caps'])
    traces = []
    for path in sorted(Path('runs/results/REBUILD159/probe-20261224-121841').glob('demand_log-*.json')):
        if 'progress' in path.name:
            continue
        trace = json.loads(path.read_text())
        for t, step in enumerate(trace['steps']):
            traces.append((str(path), t, np.array(step['demand_work'])))
    cases = []
    for n in range(args.samples):
        path, period, demand = traces[n % len(traces)]
        rng = np.random.default_rng(np.random.SeedSequence([159051, n]))
        u, v = rng.normal(0., .3, 22), rng.normal(0., .5, (22, 32))
        utility = demand * np.logaddexp(0., u) / np.log(2.)
        cases.append(dict(id=n, source=path, period=period, kind='cold' if period == 0 else 'warm',
                          demand=demand.tolist(), raw_u=u.tolist(), scores=v.tolist(), utility=utility.tolist()))
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    evidence = dict(physical_steps=0, training_updates=0, ortools=ortools.__version__,
                    resource_source=str(source), resource_seed=resource['environment_resource_seed'],
                    need=need.tolist(), caps=caps.tolist(), concurrent_jobs=args.workers,
                    time_limit_per_solve=3., workers_per_solve=1, random_seed=0,
                    raw_distribution='u ~ N(0,0.3^2); v ~ N(0,0.5^2); utility=d*softplus(u)/log(2)',
                    cases=cases)
    out.with_suffix('.inputs.json').write_text(json.dumps(evidence, indent=2)+'\n')
    results = []
    with out.with_suffix('.jsonl').open('w') as stream, ThreadPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(solve_case, case, need, caps, encoding)
                for case in cases for encoding in args.encodings]
        for job in as_completed(jobs):
            result = job.result()
            results.append(result)
            stream.write(json.dumps(result)+'\n')
            stream.flush()
            if len(results) % 16 == 0:
                print(f'{len(results)}/{len(jobs)} static solves completed', flush=True)
    summary = dict(samples=args.samples, results=results)
    for encoding in args.encodings:
        rows = [r for r in results if r['encoding'] == encoding]
        feasible = [r for r in rows if r.get('legal')]
        summary[encoding] = dict(total=len(rows), feasible=len(feasible),
                                optimal=sum(r['status']=='OPTIMAL' for r in rows),
                                unknown=sum(r['status']=='UNKNOWN' for r in rows),
                                mean_seconds=float(np.mean([r['seconds'] for r in rows])),
                                max_first_incumbent=max((r['first_incumbent_seconds'] for r in feasible), default=None),
                                max_relative_gap=max((r['relative_gap'] for r in feasible), default=None),
                                median_relative_gap=float(np.median([r['relative_gap'] for r in feasible])) if feasible else None)
    out.with_suffix('.summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k != 'results'}, indent=2))


if __name__ == '__main__':
    main()
