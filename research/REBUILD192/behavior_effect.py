"""Frozen-H1 transfer audit. No optimizer, parameter fitting, or training writes.

Run once from the root:
python -B -m research.REBUILD192.behavior_effect --run h1_behavior_a --workers 2
"""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import argparse
import json
import math
import os
import time
import traceback

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np
import torch

from simulation.catalog192 import draw, provision, key
from simulation.world192 import OUT, STEP
from training.agent192 import Actor, Forecast, Response
from training.learn192 import paired_gradient, unit, vector, rollout
from training.run192 import start, write


SOURCE = OUT / "h1_full"
SEED = 192921
UPDATES = range(65, 129)
LR = .04
DRAWS = 5000
MODES = ("before", "after", "severe_only", "normal_only")


def check(ok, context):
    if not ok:
        raise ValueError(context)


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def ledger():
    def rows(name, width):
        with (SOURCE / name).open(encoding="utf8") as f:
            # Only the fixed prefix is needed. No observation of later returns.
            return [json.loads(next(f)) for _ in range(128 * width)]

    logged = rows("updates.jsonl", 1)
    episodes = rows("episodes.jsonl", 4)
    result = {}
    for u in UPDATES:
        update = logged[u-1]
        check(update["update"] == u and update["delta"] > 0, ("not an actor step", u))
        batch = episodes[(u-1)*4:u*4]
        for j, row in enumerate(batch):
            index = key("fit", SEED, ("estate", u, j // 2))
            check(row["split"] == "fit" and row["arm"] == j % 2 and row["steps"] == 12
                  and row["index"] == index and row["seed"] == SEED and row["update"] == u,
                  ("source order mismatch", u, j))
        result[u] = (update, batch)
    return result


def frozen(k):
    path = SOURCE / f"w{k:05d}.pt"
    data = torch.load(path, map_location="cpu", weights_only=True)
    check(data["seed"] == SEED and data["update"] == k, str(path))
    actor = Actor().eval()
    actor.load_state_dict(data["actor"])
    forecast = Forecast().eval()
    forecast.load_state_dict(data["forecast"])
    response = Response()
    for name, value in data["response"].items():
        setattr(response, name, value.numpy())
    response.unit = response.work = True
    response.extend = False
    return actor, forecast, response, fingerprint(path)


def replay_one(row, base):
    """Rebuild pins, cached layers, and outstanding tasks by exact replay."""
    index, arm, u = row["index"], row["arm"], row["update"]
    s = provision(draw("fit", index))
    args = SimpleNamespace(steps=12, seed=SEED, factor="renew")
    e = rollout(s, s.exogenous(STEP * 12), *base[:3], u, arm, args)
    path = SOURCE / f"e{u:05d}_{index}_{arm}.npz"
    for name in ("hash", "requests", "total", "backlog", "delay", "exp_underflow"):
        check(e.row[name] == row[name], ("ledger mismatch", str(path), name))
    with np.load(path, allow_pickle=False) as tape:
        check(set(tape.files) == set(e.tape), ("tape inventory", str(path)))
        for name, actual in e.tape.items():
            check(np.array_equal(tape[name], actual), ("tape mismatch", str(path), name))
    return e, fingerprint(path)


def reconstruct(pool, folder, u, original, base, after):
    logged, batch = original
    old = base[0]
    before = vector(old)
    raw, reports, tapes = [], [], []
    for i, expected in enumerate(logged["pair"]):
        # Two arms at a time bound memory. Only autograd scores are needed.
        jobs = [pool.submit(replay_one, batch[2*i+j], base) for j in range(2)]
        (a, ah), (b, bh) = [job.result() for job in jobs]
        g, report = paired_gradient(old, a, b)
        for k, v in report.items():
            np.testing.assert_allclose(v, expected[k], rtol=1e-10, atol=1e-12,
                                       err_msg=f"update {u} pair {i} {k}")
        raw.append(g)
        reports.append(report)
        tapes.append([ah, bh])
        del jobs, a, b
    check(len(raw) == 2 and torch.equal(before, vector(old)), ("source mutated", u))
    flags = [bool(np.any(r["severe"])) for r in reports]
    check(any(flags) == (logged["peak"] > 10000), ("backlog mismatch", u))
    normed = [unit(g) for g in raw]
    direction = sum(normed) / 2
    current = vector(after[0])
    reconstructed = before - LR * direction
    error = float((current - reconstructed).abs().max())
    torch.testing.assert_close(current, reconstructed, rtol=0., atol=1e-12)
    np.testing.assert_allclose(
        [float(sum(raw).norm()), float(direction.norm()), float((before-current).norm())],
        [logged["raw_norm"], logged["direction_norm"], logged["delta"]],
        rtol=1e-10, atol=1e-12)

    # Each source pair keeps its original 1/2 coefficient. No re-normalization
    # after masking. A missing component is exactly the identity transformation.
    actors = dict(before=old, after=after[0])
    aliases = {}
    for severe, name in ((True, "severe_only"), (False, "normal_only")):
        selected = [g for g, flag in zip(normed, flags) if flag == severe]
        if len(selected) != 1:
            aliases[name] = "after" if selected else "before"
        else:
            actor = Actor().eval()
            torch.nn.utils.vector_to_parameters(before - LR * (selected[0] / 2),
                                                actor.parameters())
            actors[name] = actor
    np.savez_compressed(folder / f"directions_{u:03d}.npz", raw=torch.stack(raw).numpy(),
                        normalized=torch.stack(normed).numpy(), flags=flags,
                        actual_delta=(current-before).numpy())
    return actors, aliases, dict(
        update=u, severe_pairs=sum(flags), flags=flags, source_tapes=tapes,
        w_before=base[3], w_after=after[3], pairs=reports,
        raw_norm=logged["raw_norm"], actor_delta_norm=logged["delta"],
        parameter_max_error=error, unit_dot=float(normed[0] @ normed[1]),
        fit_requests=sum(r["requests"] for r in batch),
        fit_total_s=math.fsum(r["total"] for r in batch))


def new_index(u, i):
    return key("audit", SEED, ("h1_behavior_v1", u, i))


def audit_one(folder, u, i, base, actors, aliases):
    ix = new_index(u, i)
    s = provision(draw("audit", ix))
    external = s.exogenous(STEP)
    seed = key("audit", ix, "h1_behavior_actor")
    args = SimpleNamespace(steps=1, seed=seed, factor="renew")
    trials = {}
    for label, actor in actors.items():
        # Same draw key, arrival, capacity, forecast, response, and S stream.
        e = rollout(s, external, actor, base[1], base[2], None, 0, args)
        path = folder / f"audit_{u:03d}_{i}_{label}.npz"
        np.savez_compressed(path, **e.tape)
        e.row["tape"] = path.name
        e.row["tape_sha256"] = fingerprint(path)
        trials[label] = e
    for name, alias in aliases.items():
        trials[name] = trials[alias]
    ref = trials["before"]
    for e in trials.values():
        check(e.row["requests"] == ref.row["requests"] > 0 and e.row["hash"] == ref.row["hash"],
              ("mismatched external requests", u, ix))
        for k in ("history", "rates"):
            check(np.array_equal(e.tape[k], ref.tape[k]), ("inputs", k, u, ix))
        check(math.isclose(e.tape["exposure"].sum(), e.row["total"], rel_tol=1e-8)
              and e.tape["hist"].sum() == e.row["requests"], ("natural drain", u, ix))
    matrix = {k: e.tape["x"][0].astype(int) for k, e in trials.items()}

    def contrast(left, right):
        x, y = trials[left], trials[right]
        diff = matrix[left] - matrix[right]
        hamming = np.count_nonzero(diff)
        if not hamming:
            check(x.row["total"] == y.row["total"] and x.row["backlog"] == y.row["backlog"],
                  ("same deployment gave different costs", u, ix))
        return dict(changed=int(hamming > 0), hamming=int(hamming),
                    path_changed=int(not np.array_equal(x.tape["paths"], y.tape["paths"])),
                    count_l1=int(np.abs(diff.sum(1)).sum()),
                    total_diff=x.row["total"] - y.row["total"],
                    severe_diff=int(x.row["backlog"] > 10000) - int(y.row["backlog"] > 10000))

    effects = {k: contrast(k, "before") for k in MODES[1:]}
    effects["severe_given_normal"] = contrast("after", "normal_only")
    effects["normal_given_severe"] = contrast("after", "severe_only")
    joint = matrix["after"] - matrix["normal_only"] - matrix["severe_only"] + matrix["before"]
    nonadditive = effects["severe_given_normal"]["total_diff"] - effects["severe_only"]["total_diff"]
    return dict(index=ix, requests=ref.row["requests"], aliases=aliases,
                outcomes={k: v.row for k, v in trials.items() if k not in aliases},
                effects=effects, interaction_total_s=nonadditive,
                interaction_cells=int(np.count_nonzero(joint)))


def aggregate(records):
    n = len(records)
    if not n:
        return dict(updates=0, status="no observations")
    cases = [a for r in records for a in r["audit"]]
    check(len(cases) == 2*n, "incomplete audit block")
    rng = np.random.default_rng(key("audit", SEED, "h1_behavior_bootstrap_v1"))
    draw = np.vstack((np.arange(n), rng.integers(n, size=(DRAWS, n))))

    def sums(values):
        return np.asarray(values).reshape(n, 2).sum(1)[draw].sum(1)

    counts = sums([r["requests"] for r in cases])

    def interval(sample):
        return dict(value=float(sample[0]), paired95=(
            np.quantile(sample[1:], [.025, .975]).tolist() if n > 1 else None))

    levels = {}
    for k in MODES:
        rows = [r["outcomes"][r["aliases"].get(k, k)] for r in cases]
        levels[k] = dict(delay_s=math.fsum(r["total"] for r in rows) / int(counts[0]),
                         severe=sum(r["backlog"] > 10000 for r in rows),
                         max_backlog=max(r["backlog"] for r in rows),
                         max_request_s=max(r["maximum"] for r in rows))
    effects = {}
    for k in cases[0]["effects"]:
        arm = [r["effects"][k] for r in cases]

        def vals(field):
            return [a[field] for a in arm]

        diff = np.array(vals("total_diff"))
        severe = vals("severe_diff")
        changes = vals("changed")
        worst = int(np.abs(diff).argmax())
        effects[k] = dict(
            changed=sum(changes), changed_paths=sum(vals("path_changed")),
            change_rate=interval(sums(changes) / (2*n)),
            changed_cells=sum(vals("hamming")), stage_count_l1=sum(vals("count_l1")),
            wins=int((diff < 0).sum()), losses=int((diff > 0).sum()),
            ties=int((diff == 0).sum()), worse_severe=sum(v > 0 for v in severe),
            better_severe=sum(v < 0 for v in severe),
            severe_risk_diff=interval(sums(severe) / (2*n)),
            weighted_delta_s=interval(sums(diff) / counts),
            largest_abs_contributor=(dict(index=cases[worst]["index"],
                update=records[worst//2]["update"], signed_s=diff[worst]/counts[0])
                if diff[worst] != 0 else None))
    inter = [r["interaction_total_s"] for r in cases]
    return dict(updates=n, systems=len(cases), requests=int(counts[0]),
                update_ids=[r["update"] for r in records], outcomes=levels, effects=effects,
                nonadditive_matrices=sum(r["interaction_cells"] > 0 for r in cases),
                nonadditive_costs=sum(v != 0 for v in inter),
                interaction_delta_s=interval(sums(inter) / counts),
                absolute_interaction_s=interval(sums(np.abs(inter)) / counts),
                mean_pair_dot=float(np.mean([r["unit_dot"] for r in records])),
                negative_pair_dot=sum(r["unit_dot"] < 0 for r in records))


def summary(records):
    check([r["update"] for r in records] == list(UPDATES), "incomplete update range")
    selectors = {"all": (0, 1, 2), "no_severe": (0,), "any_severe": (1, 2),
                 "mixed": (1,), "both_severe": (2,)}
    groups = {k: aggregate([r for r in records if r["severe_pairs"] in values])
              for k, values in selectors.items()}
    return dict(groups=groups,
                actor_parameter_max_error=max(r["parameter_max_error"] for r in records),
                selected_logp_max_error=max(p["max_error"] for r in records for p in r["pairs"]),
                replay_episodes=4*len(records),
                replay_requests=sum(r["fit_requests"] for r in records),
                replay_steps=48*len(records),
                audit_episodes=sum(len(c["outcomes"]) for r in records for c in r["audit"]),
                audit_simulated_requests=sum(len(c["outcomes"])*c["requests"]
                                             for r in records for c in r["audit"]),
                notes=[
                    "Post minus pre. Negative delays improve. All delays weight all requests.",
                    "Each update bootstrap draw keeps both audit systems and all conditions together.",
                    "Percentiles describe one adaptive path. A zero-width interval cannot rule out rare effects.",
                    "Training severity is any frame-end >10000 in either arm of a source pair.",
                    "Normal means no such event. It does not guarantee stable operation.",
                    "Severe pairs include normal periods. This mask cannot identify failed periods alone.",
                    "Mixed is the only stratum with two nonzero source categories. The original divisor is 2.",
                    "Interaction is after - severe_only - normal_only + before in residence area per request.",
                    "Exogenous conditions and deployed actions differ across updates. Severity is not randomized.",
                    "Unseen 2h cold starts cannot establish long-run retention, warm behavior or convergence."])


def run(args):
    start_wall = time.perf_counter()
    start_cpu = time.process_time()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    original = json.loads((SOURCE / "run.json").read_bytes())
    check(original["revision"] == "5ea49ca87c9ecc0dd53427de1abd2f21d3f0d59e", "unexpected H1")
    data = ledger()
    indices = [new_index(u, i) for u in UPDATES for i in range(2)]
    check(len(set(indices)) == 128, "duplicate audit key")
    folder = start(args)
    meta = json.loads((folder / "run.json").read_bytes())
    for name, digest in original["hashes"].items():
        if name.endswith((".cpp", ".hpp")) or name in (
                "catalog192.py", "forecast192.py", "management192.py", "world192.py"):
            check(meta["hashes"][name] == digest, ("physical or forecast source changed", name))
    check(meta["dll"] == original["dll"], "native fingerprint differs")
    write(folder / "protocol.json", dict(
        h1=original, script_sha256=fingerprint(Path(__file__)), pid=os.getpid(),
        updates=list(UPDATES), audit_indices=indices, workers=args.workers, bootstrap_draws=DRAWS,
        source="Original H1 two-system paired policy scores, frozen w(u-1), no optimizer.",
        contrast="w(u) actor vs w(u-1) actor, both with w(u-1) response and forecast.",
        masks="Subtract 0.04/2 times the sum of the selected unit pair gradients.",
        audit="Two new cold 2h systems per update, 100 Mbps management, common draws, natural drain.",
        endpoint="Full request residence, action changes, backlog >10000, grouped by source severity."))
    records = []
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            previous = frozen(64)
            for u in UPDATES:
                t0 = time.perf_counter()
                new = frozen(u)
                actors, aliases, rec = reconstruct(pool, folder, u, data[u], previous, new)
                t1 = time.perf_counter()
                jobs = [pool.submit(audit_one, folder, u, i, previous, actors, aliases)
                        for i in range(2)]
                rec["audit"] = [job.result() for job in jobs]
                rec.update(replay_s=t1-t0, audit_s=time.perf_counter()-t1,
                           wall_s=time.perf_counter()-start_wall, cpu_s=time.process_time()-start_cpu)
                write(folder / f"update_{u:03d}.json", rec)
                records.append(rec)
                previous = new
                print(u, "pairs above 10000", rec["severe_pairs"], "wall", round(rec["wall_s"], 2),
                      "max error", rec["parameter_max_error"], flush=True)
        report = summary(records)
        write(folder / "summary.json", report)
    except BaseException:
        write(folder / "failure.json", dict(completed=len(records), error=traceback.format_exc()))
        raise
    finally:
        write(folder / "cost.json", dict(
            completed=len(records), cpu_s=time.process_time()-start_cpu,
            wall_s=time.perf_counter()-start_wall,
            replay_s=sum(x["replay_s"] for x in records), audit_s=sum(x["audit_s"] for x in records),
            bytes_before_cost=sum(x.stat().st_size for x in folder.iterdir())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    options = parser.parse_args()
    check(options.run.startswith("h1_behavior_") and options.run.isidentifier(), "new audit run name")
    run(options)
