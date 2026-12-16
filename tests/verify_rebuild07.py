"""Offline checks on the REBUILD07 two-period cohorts. No gradient or engine steps."""
import argparse
import json

import numpy as np
import torch

from agents.deployment.inference import Deployer, load_weights
from agents.deployment.model import AgentD
from agents.deployment.observation import encode
from agents.deployment.policy import Decision, feedback_probabilities
from training.environment import load_library, read_catalog
from training.rollout import CENTER_ROOT, FEEDBACK_ROOT, digest


def capacity_cut(layout, rates, catalog):
    """Maximum work shortfall. Capacities in 0.01 Gcycle per 7200-second period."""
    counts = np.rint(rates[:2048].reshape(8, 32, 8) * 900).sum((0, 1))
    service = catalog.stages[:, 0].astype(int)
    demand = np.rint(counts[service] * catalog.stages[:, 3] * 100).astype(int)
    cpu = np.rint(catalog.nodes[:, 0] * 720000).astype(int)
    k, n = layout.shape
    source, sink = k + n, k + n + 1
    residual = [{} for _ in range(sink + 1)]

    def link(i, j, amount):
        residual[i][j] = int(amount)
        residual[j][i] = 0

    for i, amount in enumerate(demand):
        link(source, i, amount)
    for i, j in zip(*np.where(layout)):
        link(int(i), k + int(j), demand.sum() + 1)
    for j, amount in enumerate(cpu):
        link(k + j, sink, amount)

    unmet = int(demand.sum())
    while True:
        queue = [source]
        parent = {source: None}
        for i in queue:
            for j, amount in residual[i].items():
                if amount and j not in parent:
                    parent[j] = i
                    queue.append(j)
            if sink in parent:
                break
        if sink not in parent:
            break
        j, flow = sink, unmet
        while j != source:
            i = parent[j]
            flow = min(flow, residual[i][j])
            j = i
        j = sink
        while j != source:
            i = parent[j]
            residual[i][j] -= flow
            residual[j][i] += flow
            j = i
        unmet -= flow
    stages = [i for i in range(k) if i in parent]
    hosts = [j for j in range(n) if j + k in parent]
    assert unmet == demand[stages].sum() - cpu[hosts].sum()
    return int(counts.sum()), unmet / 720000, [i + 1 for i in stages]


def trusted(path):
    return torch.load(path, weights_only=False, map_location="cpu")


def cold_sensitivity(folder, catalog, versions):
    """Compare actual shared-parameter directions for the same empty state."""
    batch = trusted(min(folder.glob("actions-*.pt")))
    obs = encode(*next(iter(batch.values()))[0]["observation"])
    fits = torch.from_numpy((catalog.stages[:, None, -2:] <= catalog.nodes[:, 1:]).all(-1))
    result = {}
    for version in versions:
        model = AgentD(catalog, feedback=True, center=folder.parent == CENTER_ROOT)
        load_weights(model, folder / f"policy-{version:03}.pt")
        z = model(obs)[0]
        params = [p for name, p in model.named_parameters() if not name.startswith("critic")]
        rows = []
        for row, mask in zip(z, fits):
            grad = torch.autograd.grad(row[mask].mean(), params, retain_graph=True)
            rows.append(torch.cat([part.flatten() for part in grad]))
        directions = torch.nn.functional.normalize(torch.stack(rows).double(), dim=1)
        cosine = (directions @ directions.T).numpy()
        scores = z.detach()[fits]
        if version == 0:
            initial = scores
        change = scores - initial
        common = change.mean().square() / change.square().mean() if change.any() else None
        result[version] = dict(mean_score=scores.mean().item(),
                               stage16_median_cosine=float(np.median(np.delete(cosine[15], 15))),
                               common_fraction=None if common is None else common.item(),
                               mean_base_probability=scores.double().sigmoid().mean().item(),
                               stage_offsets=model.stage_bias.detach().tolist())
    return result


@torch.no_grad()
def audit(folder, catalog):
    state = trusted(folder / "checkpoint.pt")
    cfg = state["manifest"]["config"]
    assert cfg["feedback"] and cfg["steps_per_env"] == cfg["window_periods"] == 2
    training = state["manifest"]["weights_sha256"] is None
    files = sorted(folder.glob("actions-*.pt"))
    segments = [trusted(path) for path in files if int(path.stem.split("-")[1]) <= state["tick"]]
    boundaries = {lane.seed: lane.boundary for lane in state["lanes"]}
    if state["lanes"]:
        segments.append({lane.seed: lane.steps for lane in state["lanes"]})
    model = AgentD(catalog, feedback=True, center=folder.parent == CENTER_ROOT)
    cpu = catalog.nodes[:, 0]
    saturated = total = decisions = regular = 0
    regular_free = regular_skips = all_taken = replicas = 0
    path_masses = []
    largest = 0.
    deficits = []
    for i, batch in enumerate(segments):
        weights = folder / f"policy-{i if training else 0:03}.pt"
        load_weights(model, weights)
        for seed, steps in batch.items():
            if not training:
                policy_seed = cfg["eval_policy_start"] + seed - cfg["eval_demand_start"]
                deployer = Deployer(catalog, weights, policy_seed)
            for t, record in enumerate(steps):
                obs = record["observation"]
                d = Decision(**record["decision"])
                if not training:
                    np.testing.assert_array_equal(deployer.act(obs), d.layout)
                scores = model(encode(*obs))[0]
                q, _ = feedback_probabilities(scores, d, model.feedback_cpu)
                total += q.numel()
                saturated += int(((q == 0) | (q == 1)).sum())
                decisions += 1
                delta = (scores.double().sigmoid().numpy() - d.layout) * d.free * cpu
                largest = max(largest, float(np.abs(delta[:, d.nodes].cumsum(1)).max()))
                assert largest <= cpu.max() + 1e-12
                if record["tail"]:
                    continue
                regular += 1
                skipped = int((d.free & (d.layout == 0)).sum())
                if skipped == 0:
                    path_masses.append(float(np.exp(record["log_prob"])))
                regular_skips += skipped
                regular_free += int(d.free.sum())
                all_taken += int(skipped == 0)
                replicas += int(d.layout.sum())
                after = steps[t + 1]["observation"] if t + 1 < len(steps) else boundaries[seed]
                if after is None:
                    raise ValueError("settled at boundary without observations for CPU audit")
                count, gap, stages = capacity_cut(d.layout, after[0], catalog)
                before = steps[t - 1]["report"]["arrived"] if t else 0
                assert count == record["report"]["arrived"] - before
                if gap:
                    deficits.append(dict(seed=seed, period=t+1, stages=stages, gap=gap))
    return dict(decisions=decisions, regular=regular, free=total, saturated=saturated,
                regular_free=regular_free, regular_skips=regular_skips,
                all_free_taken=all_taken, replicas=replicas,
                minimum_all_taken_probability=min(path_masses, default=None),
                maximum_discrepancy=largest, deficits=deficits)


def cohort(rows):
    reports = [row["report"] for row in rows]
    count = sum(r["arrived"] for r in reports)
    done = all(r["done"] for r in reports)
    return dict(requests=count, settled=sum(r["done"] for r in reports),
                peak=max(r["peak_pending"] for r in rows),
                mean_ms=1000 * sum(r["delay"] for r in reports) / count if done else None)


def paired(before, after):
    assert len(before) == len(after) == 24
    for a, b in zip(before, after):
        assert (a["seed"], a["policy_seed"], a["report"]["arrived"]) == (
            b["seed"], b["policy_seed"], b["report"]["arrived"])
    groups = {}
    for label, s in [("previous", slice(16)), ("new", slice(16, 24)), ("all", slice(None))]:
        a, b = before[s], after[s]
        row = dict(initial=cohort(a), trained=cohort(b))
        if all(r["report"]["done"] for r in a + b):
            changes = [y["mean_ms"] - x["mean_ms"] for x, y in zip(a, b)]
            row.update(improved=sum(d < 0 for d in changes), median_delta_ms=float(np.median(changes)))
        groups[label] = row
    return groups


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--center", action="store_true", help="audit REBUILD08")
    ROOT = CENTER_ROOT if parser.parse_args().center else FEEDBACK_ROOT
    torch.set_num_threads(1)
    catalog = read_catalog(load_library(ROOT / "engine.dll"))
    folders = [ROOT / name for name in ("train-r1", "eval-init", "eval-last")]
    report = {f.name: audit(f, catalog) for f in folders}
    train, first, last = [json.loads((f / "results.json").read_text("utf-8")) for f in folders]
    n = len(train["updates"])
    report["cold_sensitivity"] = cold_sensitivity(folders[0], catalog, [0, n // 2, n])
    for f, version in zip(folders[1:], (0, len(train["updates"]))):
        info = json.loads((f / "manifest.json").read_text("utf-8"))
        assert info["weights_sha256"] == digest(folders[0] / f"policy-{version:03}.pt")
    report["paired"] = paired(first["trajectories"], last["trajectories"])
    print(json.dumps(report, indent=2, allow_nan=False))
