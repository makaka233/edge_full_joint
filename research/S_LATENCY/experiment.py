"""Short system-delay policy fit and independent paired tests for the stage scheduler."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path

from .dispatch import DispatchWeights


# Bootstrap placements of two separate 2,048-GS policies on EXP115.20261207.test.3.
# Only the 28x32 matrices are reused; training rollouts generate fresh arrivals.
TRAIN_LAYOUTS = (
    "aa6ff8f9fdfbfaff89d3eadd80fbddc8887bdfecc2fff8c189dbf899c07bfee8"
    "985aa8e88009e0ff980198ff98d2c8fdd850d8ebd851ccf9d85190c1807fb881"
    "8bffdac18d7bd8f081d5c8d98050cdc9885bfaa9d854caee9571daffc8a0caff"
    "c943db99d8c0f8fd80ffcc41807fc8a2",
    "fa7bf8fffffffbffc9d7fddf80ffd9c8987bdbe8c0fff8c18a4bf989845bfec9"
    "98daf8ec8801c8ff880198ff89d0c8ffd850d8efd851ccddc85198c180fff881"
    "8affdac189ffd9e484d9c8d98451cec9885bfba98854c8ff9061daffa8c4c8ff"
    "c853cac998c0f8f980ffc84180ffc882",
)
TRAIN_CASES = ((20270223, 0), (20270311, 3))
TEST_SEEDS = (20261113, 20261117)

# Ordered before evaluation. A tie favors the first candidate. Coefficients are
# unitless and multiply seconds; the current transfer + own CPU finish has unit weight.
CANDIDATES = (
    (1, 1, 1), (1, 0, 1), (0, 1, 1), (.5, 1, 1), (1.5, 1, 1),
    (1, .5, 1), (1, 2, 1), (1, 1, .25), (1, 1, 2),
    (1, 2, .5), (.75, 1.5, .5), (1.25, 1.5, 1.5),
)


@dataclass(frozen=True)
class Job:
    folder: Path
    seed: int
    part: str
    index: int
    periods: int
    policy: str
    weights: tuple | None = None
    layout: str | None = None
    reference: Path | None = None


def save(path, record):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2, sort_keys=True, allow_nan=False)


def read(path):
    return json.loads(path.read_bytes())


def execute(job):
    from .replay import run_case
    weights = None if job.weights is None else DispatchWeights(*job.weights)
    run_case(job.folder, seed=job.seed, part=job.part, index=job.index, periods=job.periods,
             policy=job.policy, weights=weights, layout=job.layout, reference=job.reference)
    return job.folder


def run_jobs(jobs, workers):
    if workers < 1:
        raise ValueError("At least one worker is required")
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[variable] = "1"
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for folder in pool.map(execute, jobs, chunksize=1):
            print(folder, flush=True)


def paired(folders):
    """Verify demand, active layouts, commands and fees before comparing policies."""
    first = folders[0]

    def deployment(path):
        with (path / "periods.jsonl").open(encoding="utf-8") as stream:
            rows = map(json.loads, stream)
            return [[r[k] for k in ("period", "action", "requests", "active_matrix",
                                    "holding_cost", "switch_cost")] for r in rows]

    flows = read(first / "flows.json")
    placements = deployment(first)
    for other in folders[1:]:
        if read(other / "flows.json") != flows or deployment(other) != placements:
            raise ValueError(f"Different requests, installed deployments or costs: {other}")
    return flows["request_identity_sha256"]


def fit(args):
    if not 1 <= args.periods <= 8:
        raise ValueError("A DS short episode supports one to eight periods")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    save(root / "registration.json", dict(training_cases=TRAIN_CASES, layouts=TRAIN_LAYOUTS,
         candidates=CANDIDATES, weight_names=["chain", "externality", "inbound"], periods=args.periods,
         objective="pooled request-mean native penalized E2E seconds", tie_break="first grid index",
         independent_tests=TEST_SEEDS))
    jobs = []
    for i, triplet in enumerate(CANDIDATES):
        for (seed, index), layout in zip(TRAIN_CASES, TRAIN_LAYOUTS, strict=True):
            jobs.append(Job(root / f"weight{i:02d}_seed{seed}", seed, "DS", index, args.periods,
                            "candidate", triplet, layout))
    run_jobs(jobs, args.workers)
    hashes = [paired([j.folder for j in jobs if j.seed == seed]) for seed, _ in TRAIN_CASES]
    if len(set(hashes)) != len(TRAIN_CASES):
        raise ValueError("Training traces unexpectedly identical")
    results = []
    for i, weights in enumerate(CANDIDATES):
        cases = [read(j.folder / "metrics.json") for j in jobs if j.weights == weights]
        counts = sum(m["requests"] for m in cases)
        delay = sum(m["task_penalized"] * m["requests"] for m in cases) / counts
        results.append(dict(index=i, weights=asdict(DispatchWeights(*weights)), mean_ms=1000*delay,
                            requests=counts, cases=cases))
    best = min(results, key=lambda record: record["mean_ms"])
    policy = dict(weights=best["weights"], grid_index=best["index"], train_mean_ms=best["mean_ms"],
                  train_request_hashes=hashes)
    save(root / "fit.json", results)
    save(root / "policy.json", policy)
    print(json.dumps(policy, ensure_ascii=False))


def evaluate(args):
    if not 1 <= args.periods <= 168:
        raise ValueError("Test horizon must be between one and 168 periods")
    root = args.output.resolve()
    policy = read(args.policy)
    fit_weights = DispatchWeights(**policy["weights"])
    root.mkdir(parents=True, exist_ok=False)
    refs = [p.resolve(strict=True) for p in args.references]
    save(root / "registration.json", dict(policy=policy, periods=args.periods, test_seeds=TEST_SEEDS,
                                        reference_directories=[str(p) for p in refs], arms=args.arms))
    jobs = []
    for seed, ref in zip(TEST_SEEDS, refs, strict=True):
        for arm in args.arms:
            weights = fit_weights if arm == "fit" else DispatchWeights()
            jobs.append(Job(root / str(seed) / arm, seed, "test", 0, args.periods,
                            "p3" if arm == "p3" else "candidate",
                            None if arm == "p3" else (weights.chain, weights.externality, weights.inbound),
                            reference=ref))
    run_jobs(jobs, args.workers)
    by_seed = {}
    for seed in TEST_SEEDS:
        folders = [j.folder for j in jobs if j.seed == seed]
        request_hash = paired(folders)
        if request_hash in policy["train_request_hashes"]:
            raise ValueError("Test demand equals a training trace")
        by_seed[seed] = dict(request_hash=request_hash,
                             metrics={folder.name: read(folder / "metrics.json") for folder in folders})
    save(root / "comparison.json", by_seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("fit", help="Fit S weights with short paired training rollouts")
    test = commands.add_parser("evaluate", help="Run frozen fitted S and controls on both test cases")
    for command in (train, test):
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--workers", type=int, default=3)
    train.add_argument("--periods", type=int, default=4)
    test.add_argument("--periods", type=int, default=168)
    test.add_argument("--policy", type=Path, required=True)
    test.add_argument("--references", type=Path, nargs=2, required=True, metavar=("SEED13", "SEED17"))
    test.add_argument("--arms", choices=("p3", "physics", "fit"), nargs="+", default=["p3", "physics", "fit"])
    args = parser.parse_args()
    (fit if args.command == "fit" else evaluate)(args)


if __name__ == "__main__":
    main()
