"""Run the preregistered EXP116 frozen five-scheme comparison."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
import torch

from comparison.exp116_frozen import scenario
from comparison.exp116_frozen.constraints import Constraints
from comparison.exp116_frozen.deterministic import CurrentWork, choose_node
from comparison.exp116_frozen.fitness import Inputs
from comparison.exp116_frozen.method import saa
from edge_d.world import stable_seed
from edge_joint import adaptive_training as at, matched_service as native
from edge_joint.adaptive_storage import random_state, restore_random, run_lock
from edge_joint.joint_report import physical_evaluation
from scripts import exp088_run as physics, exp090_run as metrics, exp093_learning as completion
from scripts.exp115_train import make_case
from scripts.joint_compare_frozen import dumps, file_hash, request_records


ROOT = Path("runs/results/EXP116_FIVE_SCHEME_FROZEN")
COLD_START_ROOT = Path("runs/results/EXP116_FIVE_SCHEME_COLD_START")
BRANCH = "research/exp116-five-scheme-frozen"
SEEDS = (20261113, 20261117)
SCHEMES = ("P1", "P2", "P3", "P4", "P5")
PERIODS = 168
PACKAGE = Path("comparison/exp116_frozen")
scenario.CONFIG = PACKAGE / "levels.json"
STATIC_BUDGET = PACKAGE / "budget.json"
PHYSICAL_INPUTS = ("runs/results/EXP043/protocol.json", "runs/results/EXP112/protocol.json",
                   "runs/results/EXP114/protocol.json", "runs/results/EXP114/resource_tables.json")


def read(path):
    return json.loads(Path(path).read_bytes())


def job_path(plan, name):
    revision = plan.get("rerun", {}).get(name)
    return ROOT / "jobs" / (f"{revision}/{name}" if revision else name)


def write(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("x", encoding="utf-8") as f:
        f.write(dumps(data) + "\n")


def coverage(env):
    """A RAM/SSD coverage witness using the original EXP116 MILP constraints."""
    stages, nodes = env.K, env.N
    stage_constraints = np.kron(np.eye(stages), np.ones((1, nodes)))
    res_constraints = np.vstack([np.kron(env.spec[:, k][None, :], np.eye(nodes)) for k in range(2)])
    result = milp(np.ones(stages * nodes), integrality=np.ones(stages * nodes),
                  bounds=Bounds(0, 1), options={"time_limit": 60},
                  constraints=[LinearConstraint(stage_constraints, 1, np.inf),
                               LinearConstraint(res_constraints, -np.inf, env.capacity.T.ravel())])
    if result.x is None:
        return dict(status="infeasible" if result.status == 2 else "unknown", solver_status=int(result.status))
    matrix = np.rint(result.x).reshape(stages, nodes).astype(bool)
    if not Constraints(env.spec, env.capacity).legal(matrix):
        raise ValueError("Coverage witness violates the registered resource constraints")
    return dict(status="feasible", solver_status=int(result.status), matrix=matrix.tolist())


def model_path(seed, scheme):
    if scheme == "P2":
        return Path(f"runs/results/EXP115/mono/seed{seed}/models/last.pt")
    return Path(f"runs/results/DST_FORMAL_5040/resume_01/snapshots/{seed}/4400.pt")


def source_check(source):
    subprocess.run(["git", "diff", "--exit-code", source, "--", "configs", "edge_d", "edge_s",
                    "edge_joint", "comparison", "scripts", ":(exclude)comparison/exp116_frozen"], check=True)
    # The executable package can be untracked on the active research branch.
    for f in PACKAGE.iterdir():
        if f.is_file() and f.suffix in {".py", ".json"}:
            if subprocess.check_output(["git", "show", f"{source}:{f.as_posix()}"]) != f.read_bytes():
                raise ValueError(f"Working file differs from source: {f}")


def register():
    from scripts.prepare_joint_inputs import prepare

    prepare(check_only=True)
    if (ROOT / "registration.json").exists():
        raise FileExistsError("This run already has a sealed plan")
    source = subprocess.check_output(["git", "rev-parse", BRANCH], text=True).strip()
    source_check(source)
    scenario.ROOT = ROOT / "preflight"
    candidate = read("runs/results/EXP112/protocol.json")["candidate"]
    cases = {str(seed): make_case(seed, "test", 0, h=PERIODS) for seed in SEEDS}
    shapes, environments, aliases = {}, {}, []
    for family, spec in scenario.levels().items():
        for level in spec["levels"]:
            point = f"{family}.{level}"
            snapshots = {}
            sample = {}
            for seed, case in cases.items():
                for organization in ("multi", "mono"):
                    env = scenario.world(case, candidate, organization, family, level)
                    snapshots[f"{seed}.{organization}"] = scenario.fp(scenario.snapshot(env))
                    sample[organization] = env
            key = scenario.fp(snapshots)
            if key not in shapes:
                shapes[key] = point
                environments[point] = dict(family=family, level=level, signature=key,
                                           coverage={k: coverage(v) for k, v in sample.items()})
            aliases.append(dict(family=family, level=level, environment=shapes[key]))
    jobs = {f"{point}.{seed}.{scheme}": dict(environment=point, seed=seed, scheme=scheme,
                                            organization="mono" if scheme == "P2" else "multi")
            for point in environments for seed in SEEDS for scheme in SCHEMES}
    baseline = next(row["environment"] for row in aliases if row["family"] == "S1" and row["level"] == 1)
    assert environments[baseline]["family"] == "S1" and environments[baseline]["level"] == 1
    models = {str(seed): {scheme: dict(path=model_path(seed, scheme).as_posix(),
                       sha256=file_hash(model_path(seed, scheme))) for scheme in ("P1", "P2")}
              for seed in SEEDS}
    write(ROOT / "registration.json",
          dict(source=source, training_GS=0, periods=PERIODS, physical_limit=len(jobs) * PERIODS,
               baseline=baseline, evaluation_cases=cases, candidate=candidate, models=models,
               inputs={f: file_hash(Path(f)) for f in PHYSICAL_INPUTS},
               baseline_reference="runs/results/DST_FORMAL_5040/resume_01/training/episodes/paired/20261113/holdout/gs_4400.json",
               environments=environments, aliases=aliases, jobs=jobs))
    print(f"Registered {len(aliases)} levels, {len(environments)} unique worlds, {len(jobs)} jobs", flush=True)


def register_cold_start(source):
    from scripts.prepare_joint_inputs import prepare

    prepare(check_only=True)
    source_check(source)
    reference_root = Path("runs/results/EXP116_FIVE_SCHEME_FROZEN")
    reference_path = reference_root / "registration.r02.json"
    reference = read(reference_path)
    stop = read("runs/results/DST_cold_v2_validation_4400/checkpoints_at_user_stop.json")
    saved = {row["seed"]: row for row in stop["seeds"]}
    plan = {key: reference[key] for key in ("training_GS", "periods", "physical_limit", "baseline",
            "evaluation_cases", "candidate", "inputs", "environments", "aliases", "jobs", "models")}
    plan.update(source=source, historical_source=reference["source"],
                historical_registration=dict(path=reference_path.as_posix(), sha256=file_hash(reference_path)))
    for seed in SEEDS:
        row = saved[seed]
        if row["resume_gs"] != 2384:
            raise ValueError(f"Wrong common stopped checkpoint for seed {seed}")
        plan["models"][str(seed)]["P1"] = dict(path=row["last_pt"], sha256=row["sha256"], training_gs=2384)
    for path, sha in plan["inputs"].items():
        if file_hash(Path(path)) != sha:
            raise ValueError(f"An EXP116 frozen input differs: {path}")
    native.install("multi")
    for seed in SEEDS:
        for scheme in ("P1", "P2"):
            load_model(plan, dict(seed=seed, scheme=scheme, organization="mono" if scheme == "P2" else "multi"))
    prior = {}
    for name, job in plan["jobs"].items():
        revision = reference.get("rerun", {}).get(name)
        folder = reference_root / "jobs" / (f"{revision}/{name}" if revision else name)
        receipt = read(folder / "receipt.json")
        if any(receipt[k] != v for k, v in job.items()) or receipt["status"] != "complete":
            raise ValueError(f"Historical receipt differs from the registered task: {name}")
        prior[name] = dict(request_sha256=receipt["request_sha256"], metrics=receipt["metrics"],
                           source=receipt["source"])
    plan["historical_receipts"] = prior
    write(ROOT / "registration.json", plan)
    print(f"Registered {len(plan['jobs'])} 168-period trajectories at {source}", flush=True)


def static_matrix(case, point, candidate, output, seed):
    budget = read(STATIC_BUDGET)
    # Physical state is never advanced in the optimizer. Only exogenous demand
    # states from independent training keys contribute to its sampling weights.
    total = np.zeros((32, 10))
    evidence = []
    for index, mode in enumerate(budget["training_distribution_modes"]):
        key = lambda tag: stable_seed("static-SAA-training-v1", seed, index, tag)
        cs = dict(id=f"static.training.{seed}.{index}", seed=seed, index=index,
                  part="offline_training_samples", split="train", slots=budget["distribution_periods"],
                  lifecycle=dict(plan_seed=key("plan"), mode=mode, offset=0),
                  **{tag: key(tag) for tag in ("population", "scene", "decoder", "traffic")})
        if any(cs[tag] == case[tag] for tag in ("population", "scene", "traffic")):
            raise ValueError("Offline GASS and evaluation keys overlap")
        env = scenario.world(cs, candidate, family=point["family"], level=point["level"])
        inputs = Inputs.from_environment(env)
        weighted = np.zeros_like(total)
        for i in range(cs["slots"]):
            weighted += env.w.node_demand()
            if i + 1 < cs["slots"]:
                env.w.advance()
        total += weighted
        evidence.append(dict(case=cs, plan=env.w.user_plan.identity, demand_weights=weighted.tolist()))
    witness = np.asarray(point["coverage"]["multi"]["matrix"], dtype=bool)
    constraints = Constraints(inputs.spec, inputs.capacity)
    solution = saa(inputs, constraints, total / total.sum(), witness, budget,
                   stable_seed("static-GASS-v1", seed))
    matrix = np.asarray(solution["matrix"], dtype=bool)
    if not constraints.legal(matrix):
        raise ValueError("GASS emitted an illegal matrix")
    write(output / "static_solution.json", dict(solution=solution, sample_sources=evidence, gradients=0))
    return matrix


def deterministic_hooks(learner):
    current = []
    base = physics.ForkableMeasuredSimulator
    def schedule(obs, mask):
        sim, req = current[-1]
        stage = sim.c.services[req.arrival.service][req.index]
        if not np.array_equal(mask, sim.deployment[stage]):
            raise ValueError("Deterministic dispatch mask differs from the active layout")
        state = CurrentWork(tuple(r.capacity for r in sim.cpu), tuple(r.outstanding() for r in sim.cpu),
                            tuple(sim.inflight_cpu), tuple(r.capacity for r in sim.wired),
                            tuple(r.outstanding() for r in sim.wired), sim.w.routes[req.source],
                            float(sim.w.stages[stage, 0]), float(sim.w.stages[stage, 1]))
        return choose_node(state, mask)

    class Observer(base):
        def ready(self, req, previous=None):
            current.append((self, req))
            try:
                return super().ready(req, previous)
            finally:
                current.pop()

    return patch.object(physics, "ForkableMeasuredSimulator", Observer), patch.object(
        learner.s, "scheduler", lambda rng, epsilon: schedule)


def fixed(learner, env, case, matrix, period_hook):
    """One native, terminal interval for periodic aggregate or GASS static."""
    clock = random_state()
    actions = learner.s.actions
    final = []
    def boundary(env, sim, period, phase):
        if phase == "end":
            final[:] = [sim]
            period_hook(period, sim)
    cfg = replace(learner.cfg, periods=PERIODS, freeze_ds=True, macro_mode="redeploy",
                  d_observation="original")
    schedules = [matrix] + [None] * (PERIODS - 1) if matrix is not None else None
    factory = native.MonoSimulator if learner.arm == "mono" else physics.ForkableMeasuredSimulator
    try:
        rows, _, _ = at.episode(cfg, env, learner.d, learner.s, learner.gate, case["scene"],
                                case["split"], case["index"] + 1, recorded_matrices=schedules,
                                control=at.RolloutControl(environment_seed=case["population"],
                                    fixed_decoder_key=case["decoder"], sample_d=False, epsilon=0.),
                                simulator_factory=factory, boundary=boundary, profile=True)
    finally:
        learner.s.actions = actions
        restore_random(clock)
    sim = final[0]
    assert sim.now == PERIODS * 24 + env.tail
    if learner.arm == "mono":
        assert sim.internal_wire == 0 and not hasattr(learner, "t")
    ledger = completion.attach_real_completions(rows, sim)
    return dict(rows=rows, ledger=ledger, metrics=metrics.statistics(rows, ledger, sim.active_requests))


def load_model(plan, job):
    scheme, seed = job["scheme"], job["seed"]
    model = plan["models"][str(seed)]["P2" if scheme == "P2" else "P1"]
    path = Path(model["path"])
    assert model["sha256"] == file_hash(path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    assert checkpoint["seed"] == seed and checkpoint["state"]["arm"] == job["organization"]
    if scheme == "P2":
        assert checkpoint["arm"] == "mono" and checkpoint["training_gs"] == 7056
    else:
        assert checkpoint["arm"] == "paired" and checkpoint["checkpoint_gs"] == model.get("training_gs", 4400)
    saved = checkpoint["state"]
    learner = native.Learners(seed, saved.get("t", {}).get("meta", {}).get("scales"), arm=job["organization"])
    learner.restore(saved)
    return learner, model


def execute(plan, name):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    job = plan["jobs"][name]
    scheme, seed = job["scheme"], job["seed"]
    point = plan["environments"][job["environment"]]
    qualification = point["coverage"][job["organization"]]["status"]
    output = job_path(plan, name)
    output.mkdir(parents=True, exist_ok=False)
    if qualification != "feasible":
        write(output / "receipt.json", dict(job, status=qualification, physical_GS=0))
        return
    case, candidate = plan["evaluation_cases"][str(seed)], plan["candidate"]
    scenario.ROOT = output / "private"
    native.ROOT = output / "private"
    native.install(job["organization"])
    learner, model = load_model(plan, job)
    initial = native.digest(learner.state())
    weights = learner.hashes()
    actions = dict(D=0, S=0, T=0)
    matrix = static_matrix(case, point, candidate, output, seed) if scheme == "P4" else None

    def track(name):
        def count(*args):
            actions[name] += 1
        return count

    def no_update(*args, **kwargs):
        raise RuntimeError("An optimizer was invoked during frozen evaluation")

    def open_world(cs, matrix):
        return scenario.world(cs, matrix, job["organization"], point["family"], point["level"])

    def progress(period, sim=None):
        if period % 8 == 0:
            native.write(output / "progress.json", dict(physical_GS=period))

    with ExitStack() as checks:
        checks.enter_context(torch.no_grad())
        checks.enter_context(patch.object(torch.optim.Adam, "step", no_update))
        checks.enter_context(patch.object(torch.optim.AdamW, "step", no_update))
        checks.enter_context(learner.d.register_forward_pre_hook(track("D")))
        if hasattr(learner, "t"):
            checks.enter_context(learner.t.online.register_forward_pre_hook(track("T")))

        online = learner.s.online
        if hasattr(online, "costs"):
            # OutcomeScheduler uses its frozen NumPy inference cache at dispatch.
            costs = online.costs

            def counted_costs(features):
                actions["S"] += 1
                return costs(features)

            checks.enter_context(patch.object(online, "costs", counted_costs))
        else:
            checks.enter_context(online.register_forward_pre_hook(track("S")))

        if scheme in ("P2", "P4"):
            result = fixed(learner, open_world(case, candidate), case, matrix, progress)
        elif scheme == "P3":
            simulator, scheduler = deterministic_hooks(learner)
            with patch.object(native, "world", open_world), simulator, scheduler:
                result = physical_evaluation(learner, case, candidate, include_ledger=True, on_period=progress)
        else:
            with patch.object(native, "world", open_world):
                result = physical_evaluation(learner, case, candidate, include_ledger=True, on_period=progress,
                                             policy="2h" if scheme == "P5" else "joint")
    assert native.digest(learner.state()) == initial and learner.hashes() == weights
    rows = result["rows"]
    assert len(rows) == PERIODS and rows[-1]["score_deadline"] == 4040
    assert all(r["conservation_error"] < 1e-5 and r["capacity_error"] < 1e-5 for r in rows)
    assert actions["T"] == (PERIODS - 1 if scheme in ("P1", "P3") else 0)
    assert (actions["S"] == 0) == (scheme == "P3")
    if scheme == "P4":
        assert actions["D"] == 0 and len({r["active_matrix"] for r in rows}) == 1
    if scheme in ("P2", "P5"):
        assert all(row["action"] == "REDEPLOY" for row in rows[1:])
    if plan.get("baseline_reference") and scheme == "P1" and seed == SEEDS[0] and job["environment"] == plan["baseline"]:
        expected = read(plan["baseline_reference"])
        assert result["external_step_hashes"] == expected["external_step_hashes"]
        for new, old in (("reward", "reward_mean"), ("total", "total_cost")):
            assert abs(result["metrics"][new] - expected["summary"][old]) < 1e-10
        assert abs(result["metrics"]["task_penalized"] * 1000 - expected["summary"]["penalized_e2e_ms"]) < 1e-8
    request_hash = hashlib.sha256()
    with gzip.open(output / "requests.jsonl.gz", "wt", encoding="utf-8", compresslevel=2) as log:
        for row in request_records(result):
            identity = [row[k] for k in ("id", "user", "period", "arrival", "service", "access")]
            request_hash.update(dumps(identity).encode() + b"\n")
            log.write(dumps(row) + "\n")
    historical = plan.get("historical_receipts", {}).get(name)
    if historical is not None and request_hash.hexdigest() != historical["request_sha256"]:
        raise ValueError(f"Historical request pairing failed for {name}")
    with gzip.open(output / "periods.jsonl.gz", "wt", encoding="utf-8", compresslevel=2) as log:
        for row in rows:
            log.write(dumps(row) + "\n")
    write(output / "receipt.json", dict(job, status="complete", physical_GS=PERIODS, model=model,
          source=plan["source"], weights=weights, frozen_state=initial, gradients=0, network_calls=actions,
          request_sha256=request_hash.hexdigest(), ordinal_case=case["id"], metrics=result["metrics"]))


def summarize(plan):
    outputs = []
    pairs = defaultdict(list)
    for name in plan["jobs"]:
        receipt = job_path(plan, name) / "receipt.json"
        if not receipt.exists():
            continue
        row = read(receipt)
        if row["status"] == "complete":
            pairs[row["environment"], row["seed"]].append(row)
        m = row.get("metrics", {})
        outputs.append(dict(job=name, status=row["status"], environment=row["environment"], seed=row["seed"],
                            scheme=row["scheme"], **{k: m.get(k) for k in (
                "requests", "task_e2e", "task_penalized", "p99", "reward", "holding",
                "switch", "initial", "total", "censored", "dropped", "severe", "terminal", "changes")}))
    for key, arms in pairs.items():
        if len({arm["request_sha256"] for arm in arms}) > 1:
            raise RuntimeError(f"Request identity mismatch for {key}")
    with (ROOT / "comparison.csv").open("w", newline="", encoding="utf-8") as file:
        if outputs:
            csv_out = csv.DictWriter(file, fieldnames=list(outputs[0]))
            csv_out.writeheader()
            csv_out.writerows(outputs)
    deltas = []
    for (environment, seed), arms in sorted(pairs.items()):
        baseline = next((arm["metrics"] for arm in arms if arm["scheme"] == "P1"), None)
        if baseline is None:
            continue
        for arm in arms:
            if arm["scheme"] == "P1":
                continue
            other = arm["metrics"]
            deltas.append(dict(environment=environment, seed=seed, scheme=arm["scheme"],
                               **{f"delta_{k}": other[k] - baseline[k] for k in (
                                   "task_penalized", "p99", "reward", "total", "censored", "dropped",
                                   "severe", "terminal", "changes")}))
    if deltas:
        with (ROOT / "paired_deltas.csv").open("w", newline="", encoding="utf-8") as file:
            csv_out = csv.DictWriter(file, fieldnames=list(deltas[0]))
            csv_out.writeheader()
            csv_out.writerows(deltas)
    done = [row for row in outputs if row["status"] == "complete"]
    if plan.get("historical_receipts") and done:
        historical = []
        for row in done:
            before = plan["historical_receipts"][row["job"]]["metrics"]
            historical.append(dict(job=row["job"], environment=row["environment"], seed=row["seed"],
                                   scheme=row["scheme"], **{f"delta_{k}": row[k] - before[k] for k in (
                                       "task_penalized", "p99", "reward", "total", "censored", "terminal", "changes")}))
        with (ROOT / "historical_deltas.csv").open("w", newline="", encoding="utf-8") as file:
            csv_out = csv.DictWriter(file, fieldnames=list(historical[0]))
            csv_out.writeheader()
            csv_out.writerows(historical)
    native.write(ROOT / "progress.json", dict(jobs_complete=len(done), accounted_jobs=len(outputs),
                 cases_with_five_completed=len([v for v in pairs.values() if len(v) == 5]),
                 registered_jobs=len(plan["jobs"]), physical_GS=len(done) * PERIODS, gradients=0))


def run(plan, workers, registration):
    source_check(plan["source"])
    assert all(file_hash(Path(f)) == sha for f, sha in plan["inputs"].items())
    def process(name):
        folder = job_path(plan, name)
        if (folder / "receipt.json").exists():
            return
        revision = plan.get("rerun", {}).get(name)
        log = ROOT / "logs" / (f"{revision}/{name}.log" if revision else f"{name}.log")
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("xb") as stream:
            subprocess.run([sys.executable, "-u", "-m", __spec__.name, "worker", name,
                            "--registration", str(registration), "--root", str(ROOT)],
                           stdout=stream, stderr=subprocess.STDOUT, check=True,
                           env=dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                                    OPENBLAS_NUM_THREADS="1"))
    with run_lock(ROOT), ThreadPoolExecutor(max_workers=workers) as pool:
        for baseline in (True, False):
            jobs = [n for n, job in plan["jobs"].items() if (job["environment"] == plan["baseline"]) == baseline]
            for _ in pool.map(process, jobs):
                summarize(plan)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("register", "register-cold-start", "run", "worker", "report"))
    parser.add_argument("job", nargs="?")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--registration", type=Path)
    parser.add_argument("--source", help="Committed evaluator used for registration")
    parser.add_argument("--root", type=Path)
    args = parser.parse_args()
    ROOT = args.root or (COLD_START_ROOT if args.action == "register-cold-start" else ROOT)
    args.registration = args.registration or ROOT / "registration.json"
    if args.action == "register":
        register()
    elif args.action == "register-cold-start":
        if args.source is None:
            parser.error("register-cold-start requires the committed --source")
        register_cold_start(args.source)
    else:
        plan = read(args.registration)
        if args.action == "worker":
            execute(plan, args.job)
        elif args.action == "report":
            summarize(plan)
        else:
            run(plan, args.workers, args.registration)
