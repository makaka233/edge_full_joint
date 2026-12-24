"""Read-only physical accounting. Never calls Environment.step or sets a layout."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from training.environment import CURRENT_ENGINE, Environment, load_library, read_catalog


def main():
    dll = load_library()
    catalog = read_catalog(dll)
    population = np.array([1400, 1000, 800, 300.0])
    preference = np.array([[.31, .22, .17, .13, .17],
                           [.16, .20, .14, .34, .16],
                           [.13, .15, .34, .12, .26],
                           [.13, .26, .12, .10, .39]])
    rates = np.r_[(population * .30 / 14) @ preference, [17, 16, 14.25]]
    service = catalog.stages[:, 0].astype(int)
    work = catalog.stages[:, 3]
    demand = rates[service] * work
    classes = {
        "light": [2, 5, 8, 11, 14, 17],
        "index": [0, 3, 6, 9, 12, 15, 18, 20],
        "verification": [1, 4, 7, 10, 13, 16, 19, 21],
    }
    with Environment(dll, seed=159001, periods=1, occupancy=True) as env:
        frame = env.resources()
        observation, valid = env.observe()
        time = env.report().time
    assert time == 0 and valid == 0
    result = {
        "purpose": "Source-derived nominal accounting; zero-time resource read only; no placement and no simulator step.",
        "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "engine_sha256": hashlib.sha256(CURRENT_ENGINE.read_bytes()).hexdigest(),
        "nominal_initial_service_rates_per_second": rates.tolist(),
        "nominal_initial_total_arrival_rate": float(rates.sum()),
        "baseline_cpu_capacity_total": float(catalog.nodes[:, 0].sum()),
        "nominal_initial_cpu_demand_total": float(demand.sum()),
        "classes": {name: {"stages_zero_based": ix,
                            "cpu_demand": float(demand[ix].sum()),
                            "cpu_demand_fraction": float(demand[ix].sum() / demand.sum())}
                    for name, ix in classes.items()},
        "stages": [dict(stage=i, service=int(service[i]),
                         rate=float(rates[service[i]]), work=float(work[i]),
                         cpu_demand=float(demand[i]),
                         ram=float(catalog.stages[i, 6]), ssd=float(catalog.stages[i, 7]),
                         demand_over_18_cpu=float(demand[i] / 18),
                         demand_over_27_cpu=float(demand[i] / 27))
                   for i in range(len(service))],
        "zero_time_frame": {"seed": 159001, "time": time, "valid_history_bins": valid,
                            "nan_count": int(np.isnan(observation).sum()),
                            "cpu": frame[:32].tolist(),
                            "ram": frame[32:64].tolist(), "ssd": frame[64:96].tolist(),
                            "work": frame[112:134].tolist(),
                            "input": frame[134:156].tolist(),
                            "cpu_total": float(frame[:32].sum()),
                            "ram_total": float(frame[32:64].sum()),
                            "ssd_total": float(frame[64:96].sum()),
                            "nominal_rate_current_work_demand": float((rates[service] * frame[112:134]).sum())},
    }
    out = ROOT / "runs/results/REBUILD159/physics_static_diagnostic.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"path": str(out.relative_to(ROOT)),
                      "nominal_arrival_rate": float(rates.sum()),
                      "nominal_cpu_demand": float(demand.sum()),
                      "cpu_share_by_class": {k: v["cpu_demand_fraction"] for k, v in result["classes"].items()},
                      "simulator_time": time}, indent=2))


if __name__ == "__main__":
    main()
