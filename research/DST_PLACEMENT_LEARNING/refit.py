"""Second location-head fit from its own measured placements and structured hinge supervision."""
import argparse
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from edge_joint.adaptive_storage import random_state, restore_random
from edge_joint.adaptive_training import matrix_hex
from research.DST_ARCHITECTURE_AUDIT.score_projection import placement_quotas, project_scores, unpack_matrix
from .experiment import (HOLD, file_hash, opening, read, register, setup, training_schedule,
                         verify_training_source, write_json)
from .model import FEATURE_NAMES, LocationHead, location_features


PROTOCOL = dict(updates=32, learning_rate=.035, adam_betas=[.9, .999], l2=.15,
                hinge_weight=1., margin_per_swap=.25, reward_tie_tolerance=1e-12)


@dataclass
class MeasuredOpening:
    features: np.ndarray
    native: np.ndarray
    sizes: np.ndarray
    capacities: np.ndarray
    arms: list


def checked_opening(record, emitted, learner, candidate, head):
    case, period = record["case"], record["period"]
    if (case["part"] != "DS" or case["split"] != "train" or case["id"] != emitted["case"]
            or period != emitted["period"] or record["hold"] != emitted["hold"] or emitted["hold"] != HOLD):
        raise ValueError("The measured layout and training opening differ")
    own = emitted["observed"]
    raw = record["arms"][0]
    if (any(raw[k] != own[k] for k in ("trace", "requests", "prefix"))
            or not np.allclose(raw["holding"], own["holding"], rtol=0, atol=1e-10)
            or len(own["rewards_by_period"]) != HOLD
            or not np.isclose(np.mean(own["rewards_by_period"]), own["reward"], rtol=0, atol=1e-12)
            or (period == 1 and not np.allclose(raw["switching"], own["switching"], rtol=0, atol=1e-10))):
        raise ValueError("Emitted policy and original measurements differ in traffic, history, cost or reward ledger")
    env, _, _, _, obs, _ = opening(learner, case, candidate, period)
    native = obs["candidate"]
    features = location_features(env, native)
    if matrix_hex(native) != raw["matrix"] or matrix_hex(head.layout(features, native, env.spec, env.capacity)) != own["matrix"]:
        raise ValueError("Source policy failed to reproduce its measured action")
    quotas = placement_quotas(native, env.capacity)
    unique = {}
    for row in [*record["arms"], own]:
        packed, reward = row["matrix"], float(row["reward"])
        if not np.isfinite(reward):
            raise ValueError("Nonfinite reward")
        if packed in unique:
            if abs(unique[packed][1] - reward) > PROTOCOL["reward_tie_tolerance"]:
                raise ValueError("Identical physical action has inconsistent reward")
            continue
        layout = unpack_matrix(packed, native.shape)
        if (not np.array_equal(placement_quotas(layout, env.capacity), quotas)
                or np.any(layout.T @ env.spec > env.capacity + 1e-8)):
            raise ValueError("Training layout violates its original resource constraints")
        unique[packed] = (layout, reward)
    return MeasuredOpening(features, native, env.spec, env.capacity, list(unique.values()))


def fit_structured(head, openings):
    costs, vectors, gaps, hinge_examples = [], [], [], []
    tol = PROTOCOL["reward_tie_tolerance"]
    for ctx in openings:
        for (left, reward_l), (right, reward_r) in combinations(ctx.arms, 2):
            gain = reward_l - reward_r
            difference = left.astype(float) - right.astype(float)
            moves = np.abs(difference).sum() / 2
            if moves and abs(gain) > tol:
                delta = difference * (np.sign(gain) / moves)
                costs.append(float((ctx.native * delta).sum()))
                vectors.append(np.einsum("kn,knf->f", delta, ctx.features))
                gaps.append(abs(gain))
        best = max(r for _, r in ctx.arms)
        targets = [m for m, r in ctx.arms if best - r <= tol]
        if len(ctx.arms) > 1 and len(targets) == 1:
            scale = max(1., max(np.count_nonzero(m ^ ctx.native) / 2 for m, _ in ctx.arms))
            hinge_examples.append((ctx, targets[0], scale, placement_quotas(ctx.native, ctx.capacities)))
    report = dict(informative_pairs=len(gaps), hinge_openings=len(hinge_examples), updates=0,
                  initial_coefficients=head.weight.detach().tolist())
    if not gaps:
        report["final_coefficients"] = report["initial_coefficients"].copy()
        return report

    def tensor(vals):
        return torch.as_tensor(np.asarray(vals), dtype=head.weight.dtype, device=head.weight.device)

    base, design, importance = map(tensor, (costs, vectors, gaps))
    importance = importance / importance.mean()

    def losses():
        pair = (importance * F.softplus(-(base + design @ head.weight))).mean()
        structured = []
        for ctx, target, scale, quotas in hinge_examples:
            scores = head(ctx.features, ctx.native)
            # Target and competitor have equal replica counts. Subtracting the
            # margin on target cells adds a constant times the number of swaps.
            augmented = scores.detach().cpu().numpy() - PROTOCOL["margin_per_swap"] * target
            competitor = project_scores(augmented, quotas, ctx.sizes, ctx.capacities).layout
            delta = competitor.astype(float) - target.astype(float)
            margin = PROTOCOL["margin_per_swap"] * np.count_nonzero(delta) / 2
            structured.append(((scores * tensor(delta)).sum() + margin) / scale)
        hinge = torch.stack(structured).mean() if structured else pair.new_zeros(())
        total = pair + PROTOCOL["hinge_weight"] * hinge + PROTOCOL["l2"] * head.weight.square().sum() / 2
        return total, pair, hinge

    def report_losses(values):
        return dict(zip(("total", "pairwise", "structured"), [float(x.detach()) for x in values], strict=True))

    optimizer = torch.optim.Adam([head.weight], lr=PROTOCOL["learning_rate"], betas=tuple(PROTOCOL["adam_betas"]))
    for i in range(PROTOCOL["updates"]):
        optimizer.zero_grad()
        values = losses()
        if i == 0:
            report["before"] = report_losses(values)
        values[0].backward()
        optimizer.step()
    with torch.no_grad():
        report["after"] = report_losses(losses())
    report.update(updates=PROTOCOL["updates"], final_coefficients=head.weight.detach().tolist())
    return report


def run(args):
    training, emitted = [path.resolve(strict=True) for path in (args.training, args.emitted)]
    output = args.output.resolve()
    if any(a == b or a in b.parents or b in a.parents for a, b in combinations((training, emitted, output), 2)):
        raise ValueError("Use three separate input and output directories")
    root, learner, ident, sha, candidate = setup(args)
    original = read(training / "registration.json")
    reg = read(emitted / "registration.json")
    result = read(emitted / "complete.json")
    schedule = [dict(case=c, period=p) for c, p in training_schedule()]
    if (original["model"] != ident or original["checkpoint_sha256"] != sha
            or original["schedule"] != schedule or original["hold"] != HOLD
            or original.get("permute_within_opening", False)):
        raise ValueError("Expected the original real-label training run")
    hashes = verify_training_source(training, root, original)
    parent_hash = file_hash(training / "head.pt")
    if (reg["context_sha256"] != hashes or reg["new_rewards_used_for_training"]
            or reg["head_sha256"] != parent_hash or reg["checkpoint_sha256"] != sha or reg["seed"] != ident["seed"]
            or result["seed"] != ident["seed"] or result["training_gs"] != ident["training_gs"]
            or result["head_sha256"] != parent_hash or result["checkpoint_sha256"] != sha
            or len(result["records"]) != len(schedule) or result["real_periods"] != HOLD * len(schedule)):
        raise ValueError("The head measurements differ from the registered checkpoint, head or physical openings")
    payload = torch.load(training / "head.pt", map_location="cpu", weights_only=True)
    if payload["training_registration_sha256"] != file_hash(training / "registration.json"):
        raise ValueError("The initial fitted head is not bound to its registration")
    head = LocationHead()
    head.load_state_dict(payload["state_dict"])
    registration = dict(version=2, seed=ident["seed"], training_gs=ident["training_gs"], checkpoint_sha256=sha,
                        original_hashes=ident["hashes"], parent_head_sha256=parent_hash, context_sha256=hashes,
                        measured_policy_sha256=file_hash(emitted / "complete.json"), optimizer=PROTOCOL,
                        features=FEATURE_NAMES, schedule=schedule)
    # Ensure JSON-native equality on retries.
    registration["features"] = list(FEATURE_NAMES)
    register(root / "registration.json", registration)
    actions, rng = learner.s.actions, random_state()
    try:
        contexts = [checked_opening(read(training / f"context_{i:02d}.json"), record, learner, candidate, head)
                    for i, record in enumerate(result["records"])]
        report = fit_structured(head, contexts)
    finally:
        learner.s.actions = actions
        restore_random(rng)
    if learner.hashes() != ident["hashes"] or file_hash(training / "head.pt") != parent_hash:
        raise RuntimeError("A mature policy component or the first-round head changed")
    # Version denotes the unchanged score-head file format read by experiment.evaluate.
    artifact = dict(version=1, fit_round=2, checkpoint_sha256=sha, model_seed=ident["seed"],
                    training_gs=ident["training_gs"], parent_head_sha256=parent_hash,
                    state_dict=head.state_dict(), training_registration_sha256=file_hash(root / "registration.json"))
    temporary = root / "head.tmp"
    torch.save(artifact, temporary)
    temporary.replace(root / "head.pt")
    write_json(root / "complete.json", dict(seed=ident["seed"], training_gs=ident["training_gs"], contexts=len(contexts),
               checkpoint_sha256=sha, parent_head_sha256=parent_hash, head_sha256=file_hash(root / "head.pt"),
               fit=report, physical_labels=sum(len(ctx.arms) for ctx in contexts)))
    print(ident["seed"], "structured refit complete", report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("checkpoint", "training", "emitted", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--expected-seed", type=int, required=True)
    parser.add_argument("--expected-gs", type=int, required=True)
    run(parser.parse_args())
