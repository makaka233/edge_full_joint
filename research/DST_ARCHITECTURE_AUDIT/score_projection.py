"""Research-only placement interface: stage/node scores, fixed stage/price-class quotas, RAM/SSD."""
import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

CAPACITY_TOLERANCE = 1e-8
DEFAULT_RESOURCES = Path(__file__).resolve().parents[2] / "configs/frozen/EXP114/resource_tables.json"


@dataclass
class Projection:
    layout: np.ndarray
    top_k_classes: int
    milp_classes: int


def price_classes(capacities):
    """Equal RAM and SSD capacities imply equal native holding prices per stage."""
    capacities = np.asarray(capacities, dtype=float)
    if (capacities.ndim != 2 or capacities.shape[1] != 2 or not len(capacities)
            or not np.isfinite(capacities).all() or np.any(capacities <= 0)):
        raise ValueError("Expected positive, finite per-node RAM and SSD capacities")
    _, classes = np.unique(capacities, axis=0, return_inverse=True)
    return [np.flatnonzero(classes == i) for i in range(int(classes.max()) + 1)]


def placement_quotas(layout, capacities):
    """Count replicas for every stage and every sorted RAM/SSD capacity class."""
    layout = np.asarray(layout)
    groups = price_classes(capacities)
    if layout.ndim != 2 or layout.shape[1] != len(capacities) or not np.isin(layout, (0, 1)).all():
        raise ValueError("Expected a binary matrix with one column per host")
    return np.column_stack([layout[:, hosts].sum(axis=1, dtype=int) for hosts in groups])


def project_class(scores, quotas, sizes, capacities):
    stages, hosts = scores.shape
    candidate = np.zeros((stages, hosts), dtype=bool)
    ranking = np.argsort(-scores, axis=1, kind="stable")
    for stage, count in enumerate(quotas):
        candidate[stage, ranking[stage, :count]] = True
    if np.all(candidate.T @ sizes <= capacities + CAPACITY_TOLERANCE):
        return candidate, False

    # Variable order is (stage, host). The RAM/SSD rows are (resource, host).
    counts = np.kron(np.eye(stages), np.ones((1, hosts)))
    resources = np.kron(sizes.T, np.eye(hosts))
    capacity_limit = capacities.T.reshape(-1)
    result = milp(-scores.ravel(), integrality=np.ones(scores.size),
                  bounds=Bounds(0., 1.),
                  constraints=(LinearConstraint(counts, quotas, quotas),
                               LinearConstraint(resources, -np.inf, capacity_limit)),
                  options={"mip_rel_gap": 0.})
    if result.status == 2:
        raise ValueError("Stage quotas have no feasible assignment in this capacity class")
    if not result.success or result.x is None:
        raise RuntimeError(f"Assignment optimizer failed: {result.message}")
    return result.x.reshape(stages, hosts) > .5, True


def project_scores(scores, quotas, sizes, capacities):
    """Maximize total selected score under exact quotas and per-host resource limits."""
    groups = price_classes(capacities)
    capacities = np.asarray(capacities, dtype=float)
    scores = np.asarray(scores, dtype=float)
    sizes = np.asarray(sizes, dtype=float)
    quotas = np.asarray(quotas)
    if (scores.ndim != 2 or not len(scores) or scores.shape[1] != len(capacities)
            or not np.isfinite(scores).all()):
        raise ValueError("Expected finite scores for every stage and host")
    if sizes.shape != (len(scores), 2) or not np.isfinite(sizes).all() or np.any(sizes < 0):
        raise ValueError("Expected finite, nonnegative RAM and SSD sizes per stage")
    if quotas.shape != (len(scores), len(groups)) or not np.issubdtype(quotas.dtype, np.integer):
        raise ValueError("Expected integer quotas per stage and capacity class")
    if (np.any(quotas < 0) or np.any(quotas > np.array([len(g) for g in groups]))
            or np.any(quotas.sum(axis=1) < 1)):
        raise ValueError("Quota violates stage coverage or host count")
    layout = np.zeros_like(scores, dtype=bool)
    milp_classes = 0
    for i, hosts in enumerate(groups):
        layout[:, hosts], used_solver = project_class(scores[:, hosts], quotas[:, i], sizes, capacities[hosts])
        milp_classes += used_solver
    if (not np.array_equal(placement_quotas(layout, capacities), quotas)
            or np.any(layout.T @ sizes > capacities + CAPACITY_TOLERANCE)):
        raise RuntimeError("Optimizer output failed the original quota or RAM/SSD constraint")
    return Projection(layout, len(groups) - milp_classes, milp_classes)


def unpack_matrix(packed, shape):
    bits = np.unpackbits(np.frombuffer(bytes.fromhex(packed), dtype=np.uint8))
    return bits.reshape(shape).astype(bool)


def reconstruct(matrix_dir, resources):
    raw = json.loads(resources.read_text(encoding="utf-8"))
    sizes = np.array([[r["ram"], r["ssd"]] for r in raw["stages"]], dtype=float)
    capacities = np.array([[r["available_ram"], r["available_ssd"]] for r in raw["nodes"]], dtype=float)
    shape = len(sizes), len(capacities)
    rows = []
    for seed in range(20261113, 20261118):
        for case in ("A", "B"):
            path = matrix_dir / f"{seed}_{case}" / "optimization.jsonl"
            with path.open(encoding="utf-8") as f:
                record = json.loads(next(f))
            if record["period"] != 1:
                raise ValueError(f"Missing initial physical deployment in {path}")
            original, target = [unpack_matrix(record[k], shape) for k in ("original", "deployed")]
            quotas = placement_quotas(original, capacities)
            if not np.array_equal(placement_quotas(target, capacities), quotas):
                raise ValueError("Direct target changed the original stage or resource-price quota")
            projection = project_scores(target.astype(float), quotas, sizes, capacities)
            wrong = int(np.count_nonzero(projection.layout ^ target))
            if wrong:
                raise AssertionError("A feasible binary target did not reconstruct exactly")
            rows.append(dict(seed=seed, case=case, period=1, original_matrix=record["original"],
                             target_matrix=record["deployed"], original_to_target_bits=int((original ^ target).sum()),
                             replicas=int(target.sum()), reconstruction_errors=wrong,
                             top_k_classes=projection.top_k_classes, milp_classes=projection.milp_classes,
                             max_ram_utilization=float((target.T @ sizes / capacities)[:, 0].max()),
                             max_ssd_utilization=float((target.T @ sizes / capacities)[:, 1].max())))
    return dict(experiment="target_representability", resources_sha256=sha256(resources.read_bytes()).hexdigest(),
                shape=shape, price_classes=len(price_classes(capacities)), rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix-runs", type=Path, required=True)
    parser.add_argument("--resources", type=Path, default=DEFAULT_RESOURCES)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = reconstruct(args.matrix_runs, args.resources)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
