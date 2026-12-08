"""Fit deployment scores with paired system returns along random raw-observation directions."""

import numpy as np
import torch

from edge_d.world import stable_seed
from edge_joint.adaptive_storage import append, random_state, restore_random
from edge_joint.adaptive_training import matrix_hex
from research.D_LEARNED.credit import MAX_SCORE_RMS, PERTURBATION, POPULATION, REWARD_SCALE, STEP
from research.D_LEARNED.policy import decode_scores
from research.DST_PLACEMENT_LEARNING.experiment import opening
from research.DST_PLACEMENT_LEARNING.settlement import settle_layout
from scripts.exp115_train import make_case


DIRECTIONS = 7


def random_basis(seed, cycle, period, dimensions):
    """Draw signed orthonormal coefficient directions independently of measured returns."""
    if dimensions < DIRECTIONS:
        raise ValueError("Insufficient score dimensions for the registered basis")
    seed = stable_seed("return-only-deployment-directions-v1", seed, cycle, period)
    draw = np.random.default_rng(seed).normal(size=(dimensions, DIRECTIONS))
    basis, triangular = np.linalg.qr(draw, mode="reduced")
    return basis * np.where(np.diag(triangular) < 0., -1., 1.)


def coefficient_step(features, centers, scales, basis, differences):
    """Map a standardized score increment to native weights and the trainable finish threshold."""
    mean_difference = np.mean(differences, axis=0)
    coefficients = basis @ (STEP * np.tanh(mean_difference / REWARD_SCALE))
    slope = coefficients[:-1] / scales
    finish = float(centers @ slope - coefficients[-1])
    score_change = features @ slope - finish
    rms = float(np.sqrt(np.mean(score_change ** 2)))
    if not np.isfinite(slope).all() or not np.isfinite(finish) or not np.isfinite(rms):
        raise ValueError("Nonfinite deployment-score increment")
    fraction = min(1., MAX_SCORE_RMS / max(rms, 1e-12))
    return fraction * slope, fraction * finish, fraction * rms


@torch.no_grad()
def online_update(learner, candidate, worker, cycle, period, *, perturbation=PERTURBATION, diagnostic_perturbation=None):
    """Measure both signed layouts. Passing a diagnostic amplitude leaves all policy weights fixed."""
    if diagnostic_perturbation is not None and perturbation != PERTURBATION:
        raise ValueError("Supply either a training or a diagnostic perturbation")
    amplitude = perturbation if diagnostic_perturbation is None else diagnostic_perturbation
    if not np.isfinite(amplitude) or amplitude <= 0:
        raise ValueError("Probe amplitude must be positive and finite")
    actor = learner.d
    if actor.specification()["kind"] != "prior-free-matrix" or actor.feature_dim != 11:
        raise ValueError("Return-only deployment update requires the 11-raw-input actor")
    sampling = random_state()
    actions = learner.s.actions
    try:
        return _measure_and_update(learner, candidate, worker, cycle, period, amplitude, diagnostic_perturbation is None)
    finally:
        restore_random(sampling)
        learner.s.actions = actions


def _measure_and_update(learner, candidate, worker, cycle, period, amplitude, update_policy):
    actor = learner.d
    before = learner.hashes()
    contexts = []
    call_index = (cycle + 1) * 200 + period
    for sample in range(2):
        case = make_case(POPULATION, "DS", 10000 + 2 * call_index + sample, h=8)
        p = sample + 1
        env, _, _, _, observed, _ = opening(learner, case, candidate, p)
        x = actor.features(env)
        scores = actor.mean_from_features(x).numpy().reshape(env.K, env.N)
        proposal = matrix_hex(decode_scores(env, scores).matrix)
        if proposal != matrix_hex(observed["candidate"]):
            raise ValueError("Native proposal replay mismatch")
        contexts.append((case, p, env, x.numpy().astype(np.float64), scores, proposal))

    features = np.concatenate([x.reshape(-1, actor.feature_dim) for _, _, _, x, _, _ in contexts])
    centers = features.mean(0)
    scales = np.maximum(features.std(0), .05)
    basis = random_basis(learner.seed, cycle, period, actor.feature_dim + 1)
    all_differences = []
    records = []
    physical_windows = sum(p - 1 for _, p, *_ in contexts)
    for case, p, env, x, scores, proposal in contexts:
        measured = {}
        differences = []
        normalized = (x - centers) / scales
        for index, direction in enumerate(basis.T):
            shift = normalized @ direction[:-1] + direction[-1]
            arms = []
            for sign in (1, -1):
                layout = decode_scores(env, scores + sign * amplitude * shift).matrix
                key = matrix_hex(layout)
                if key not in measured:
                    measured[key] = settle_layout(learner, case, candidate, p, layout, proposal, include_health=True)
                    physical_windows += p - 1 + 2
                arms.append(measured[key])
            plus, minus = arms
            if any(plus[k] != minus[k] for k in ("trace", "requests", "prefix")):
                raise ValueError("Training perturbations have unmatched histories or arrivals")
            delta = plus["reward"] - minus["reward"]
            differences.append(delta)
            records.append(dict(cycle=cycle, period=period, case=case["id"], opening=p,
                                direction=index, reward_delta=delta, plus=plus, minus=minus))
        all_differences.append(differences)

    slope, finish, rms = coefficient_step(features, centers, scales, basis, all_differences)
    if update_policy:
        actor.skip.weight.add_(torch.as_tensor(slope, dtype=actor.skip.weight.dtype).reshape_as(actor.skip.weight))
        actor.finish.add_(finish)
    after = learner.hashes()
    if not update_policy and after != before:
        raise AssertionError("A diagnostic branch changed a frozen policy")
    if any(after[k] != value for k, value in before.items() if k != "D"):
        raise AssertionError("Return-only deployment update changed another network")
    append(worker / "return_deployment_pairs.jsonl", records)
    return dict(method="random-raw-affine-v1", perturbation=amplitude, model_updated=update_policy, cases=[c[0]["id"] for c in contexts],
                basis=basis.tolist(), feature_centers=centers.tolist(), feature_scales=scales.tolist(),
                raw_reward_delta=all_differences, slope_step=slope.tolist(), finish_step=finish,
                score_change_rms=rms, auxiliary_physical_windows=physical_windows,
                D_before=before["D"], D_after=after["D"])
