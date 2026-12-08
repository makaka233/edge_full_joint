"""Measure deployment-score perturbations on training traffic and update the actor."""

import numpy as np
import torch

from edge_joint.adaptive_storage import append, random_state, restore_random
from edge_joint.adaptive_training import matrix_hex
from research.DST_PLACEMENT_LEARNING.experiment import opening, settle_arm
from scripts.exp115_train import make_case
from .policy import decode_scores


# Perturbations cover the propensity to install and different physical measurements.
# Both directions are measured in the simulator. None is assigned a preferred sign.
COLUMNS = (0, 5, 6, 8, 9, 11)
PERTURBATION = .60
STEP = .25
REWARD_SCALE = .35
MAX_SCORE_RMS = .45
POPULATION = 20270827


@torch.no_grad()
def online_update(learner, candidate, worker, cycle, period):
    """Symmetric finite differences of the native two-window system return.

    Reuse existing matched opening/settlement; scoring includes storage, switching,
    late requests and delay. The previous deployment and all future arrivals are
    identical before either intervention. All branches used here are training-only.
    """
    before, sampling = learner.hashes(), random_state()
    actions = learner.s.actions
    try:
        return _fit(learner, candidate, worker, cycle, period, before)
    finally:
        restore_random(sampling)
        learner.s.actions = actions


def _fit(learner, candidate, worker, cycle, period, before):
    actor = learner.d
    contexts = []
    call_index = (cycle + 1) * 200 + period
    for sample in range(2):
        case = make_case(POPULATION, 'DS', 10000 + 2*call_index + sample, h=8)
        opening_period = sample + 1
        env, _, _, _, observation, _ = opening(learner, case, candidate, opening_period)
        x = actor.features(env)
        mean = actor.mean_from_features(x).detach().numpy().reshape(env.K, env.N)
        matrix = matrix_hex(decode_scores(env, mean).matrix)
        if matrix != matrix_hex(observation['candidate']):
            raise AssertionError('Factual deployment differs from the proposal under training')
        contexts.append((case, opening_period, env, x.numpy(), mean, matrix))

    all_x = np.concatenate([x.reshape(-1, x.shape[-1]) for _, _, _, x, _, _ in contexts])
    centers = all_x.mean(0)
    scales = np.maximum(all_x.std(0), .05)
    differences = []
    physical_windows = sum(p-1 for _, p, _, _, _, _ in contexts)
    for case, opening_period, env, x, mean, initial in contexts:
        measured = {}
        local_differences = []
        for col in (None, *COLUMNS):
            direction = np.ones_like(mean) if col is None else (x[..., col]-centers[col])/scales[col]
            pair = []
            for sign in (1, -1):
                layout = decode_scores(env, mean + sign*PERTURBATION*direction).matrix
                key = matrix_hex(layout)
                if key not in measured:
                    measured[key] = settle_arm(learner, case, candidate, opening_period, layout, initial)
                    physical_windows += opening_period-1+2
                pair.append(measured[key])
            plus, minus = pair
            for field in ('trace', 'requests', 'prefix'):
                if plus[field] != minus[field]:
                    raise AssertionError(f'Physical interventions differ in {field}')
            diff = plus['reward'] - minus['reward']
            local_differences.append(diff)
            append(worker/'direct_deployment_pairs.jsonl', [dict(cycle=cycle, period=period,
                   case=case['id'], opening=opening_period, feature=col, reward_delta=diff,
                   plus=plus, minus=minus)])
        differences.append(local_differences)
    # Bounded coordinate ascent. Re-center each shared slope using the trainable
    # stop threshold, so its requested score perturbation matches the measured one.
    delta = STEP * np.tanh(np.mean(differences, axis=0) / REWARD_SCALE)
    weight_change = np.zeros(actor.skip.in_features, dtype=np.float32)
    weight_change[list(COLUMNS)] = delta[1:] / scales[list(COLUMNS)]
    finish_change = float(centers @ weight_change - delta[0])
    actual_rms = np.sqrt(np.mean((all_x @ weight_change - finish_change)**2))
    fraction = min(1., MAX_SCORE_RMS / max(float(actual_rms), 1e-8))
    if not np.isfinite(weight_change).all() or not np.isfinite(finish_change):
        raise ValueError('Nonfinite physical deployment update')
    actor.skip.weight.add_(torch.from_numpy(fraction*weight_change).reshape_as(actor.skip.weight))
    actor.finish.add_(fraction*finish_change)
    after = learner.hashes()
    if any(after[k] != value for k,value in before.items() if k != 'D'):
        raise AssertionError('Deployment update modified another policy')
    return dict(cases=[c[0]['id'] for c in contexts], raw_reward_delta=np.asarray(differences).tolist(),
                directions=['all', *COLUMNS], slope_step=(fraction*weight_change).tolist(),
                finish_step=fraction*finish_change, score_change_rms=fraction*float(actual_rms),
                auxiliary_physical_windows=physical_windows, D_before=before['D'], D_after=after['D'])
