"""Static feasibility/timing probe for a proposed CPU objective; no simulation."""
import json
import sys
import time
from pathlib import Path

import numpy as np
from ortools.sat.python import cp_model

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from training.environment import Environment, load_library, read_catalog


def solve(caps, cpu, need, work_rate, scores):
    model = cp_model.CpModel()
    x = [[model.new_bool_var(f"x_{i}_{j}") for j in range(32)] for i in range(22)]
    for i in range(22):
        model.add(sum(x[i]) >= 1)
    for j in range(32):
        for r in range(2):
            model.add(sum(int(need[i, r])*x[i][j] for i in range(22)) <= int(caps[j, r]))
    quantum = 1000
    ratio_quantum = 10000
    terms = [[] for _ in range(32)]
    for i in range(22):
        count_index = model.new_int_var(0, 31, f"count_index_{i}")
        model.add(count_index+1 == sum(x[i]))
        table = np.ceil(quantum*work_rate[i]/np.arange(1, 33)).astype(int)
        per_copy = model.new_int_var(int(table[-1]), int(table[0]), f"work_{i}")
        model.add_element(count_index, table.tolist(), per_copy)
        for j in range(32):
            load = model.new_int_var(0, int(table[0]), f"load_{i}_{j}")
            model.add(load == per_copy).only_enforce_if(x[i][j])
            model.add(load == 0).only_enforce_if(x[i][j].Not())
            terms[j].append(load)
    max_load = int(np.ceil(quantum*work_rate).sum())
    max_ratio = int(np.ceil(ratio_quantum*max_load/np.floor(cpu.min()*quantum)))
    queue = []
    for j in range(32):
        ratio = model.new_int_var(0, max_ratio, f"ratio_{j}")
        model.add(ratio*int(np.floor(quantum*cpu[j])) >= sum(terms[j])*ratio_quantum)
        cost = model.new_int_var(0, 256*max_ratio, f"cost_{j}")
        for n in range(5):
            model.add(cost >= 4**n*ratio-(2**n-1)**2*ratio_quantum)
        queue.append(cost)
    neural = np.rint(.01*scores*ratio_quantum).astype(int)
    model.maximize(sum(int(neural[i, j])*x[i][j] for i in range(22) for j in range(32))-sum(queue))
    assert not model.validate(), model.validate()
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = 0
    solver.parameters.max_time_in_seconds = 3.
    started = time.perf_counter()
    status = solver.solve(model)
    result = dict(status=solver.status_name(status), seconds=time.perf_counter()-started,
                  variables=len(model.proto.variables), constraints=len(model.proto.constraints),
                  calls=1, hints=0, engine_step_calls=0)
    if status not in (cp_model.FEASIBLE, cp_model.OPTIMAL):
        return result
    matrix = np.array([[solver.value(v) for v in row] for row in x], dtype=np.uint8)
    counts = matrix.sum(1)
    used = matrix.T @ need
    assert (counts >= 1).all() and (used <= caps).all()
    rho = (work_rate[:, None]*matrix/counts[:, None]).sum(0)/cpu
    phi = np.max(np.stack([4**n*rho-(2**n-1)**2 for n in range(5)]), axis=0)
    result.update(copies=counts.tolist(), legal=True, packed=np.packbits(matrix).tobytes().hex(),
                  objective=float(solver.objective_value), bound=float(solver.best_objective_bound),
                  uniform_cpu_utilization=rho.tolist(), max_uniform_cpu_utilization=float(rho.max()),
                  uniform_cpu_queue_proxy=float(phi.sum()))
    return result


if __name__ == "__main__":
    dll = load_library()
    catalog = read_catalog(dll)
    rates = np.array([15.792857142857143, 15.128571428571428, 14.7, 13.885714285714286,
                      15.492857142857144, 17, 16, 14.25])
    service = catalog.stages[:, 0].astype(int)
    rows = []
    for seed in [159400001, 159400002]:
        with Environment(dll, seed, 168, occupancy=True) as env:
            frame = env.resources()
            assert env.report().time == 0
        row = solve(frame[32:96].reshape(2, 32).T, frame[:32], catalog.stages[:, 6:8].astype(int),
                    rates[service]*frame[112:134], np.random.default_rng(seed).normal(size=(22, 32)))
        row["scene"] = seed
        rows.append(row)
        print(json.dumps({k: row[k] for k in ["scene", "status", "seconds", "variables", "constraints"]}))
    output = ROOT / "runs/results/REBUILD159/cpu_objective_static_probe.json"
    output.write_text(json.dumps(dict(meaning="Static timing only; no performance or stability evidence.",
                                      quantum=1000, ratio_quantum=10000, score_coefficient=.01, rows=rows), indent=2)+"\n")
