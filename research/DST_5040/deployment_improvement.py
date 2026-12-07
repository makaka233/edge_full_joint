"""Learn deployment outputs from paired raw system returns with a frozen scheduler."""
import argparse
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch

from edge_joint import matched_service as native
from edge_joint.adaptive_storage import random_state, restore_random
from edge_joint.adaptive_training import matrix_hex
from edge_joint.joint_branches import _branch
from edge_joint.paired_runner import DEMAND_SEED
from scripts import exp088_run as timing
from scripts.exp027_cases import fork
from scripts.exp115_train import make_case
from scripts.joint_compare_frozen import file_hash, load_policy
from scripts.prepare_joint_inputs import prepare
from scripts.train_paired_joint import configure


class FixedLatent:
    """Feed a single training draw through the original physical deployment decoder."""

    def __init__(self, policy, latent):
        self.plan_feature_dim = policy.plan_feature_dim
        self.latent = latent

    def __call__(self, env):
        return self.latent


def exploration_directions(stages, rng):
    """Disjoint control groups keep the shared redundancy gradient identifiable."""
    dimensions = 8 + 3 * stages
    groups = {
        'global_redundancy': [4],
        'global_node_and_load': [0, 1, 2, 3, 5, 6, 7],
        'stage_redundancy': list(range(10, dimensions, 3)),
        'stage_node': [i for i in range(8, dimensions) if (i - 8) % 3 != 2],
    }
    for name, indices in groups.items():
        direction = torch.zeros(dimensions)
        if name == 'global_redundancy':
            direction[indices] = 1.
        else:
            direction[indices] = torch.as_tensor(rng.choice([-1., 1.], size=len(indices)), dtype=direction.dtype)
        yield name, direction


def layout_change(plus, minus, stages, nodes):
    """Separate stage-count changes from replacements across nodes within a stage."""
    def unpack(hex_matrix):
        bits = np.unpackbits(np.frombuffer(bytes.fromhex(hex_matrix), dtype=np.uint8))
        return bits[:stages*nodes].reshape(stages, nodes).astype(bool)
    a, b = unpack(plus['matrix']), unpack(minus['matrix'])
    added = (a & ~b).sum(1)
    removed = (b & ~a).sum(1)
    return {'replica_difference_by_stage': (added - removed).tolist(),
            'replacements_within_stage': int(np.minimum(added, removed).sum())}


@torch.no_grad()
def collect(learner, case, specification, opening_period, iteration, sample, log):
    if case['split'] != 'train' or case['part'] != 'DS':
        raise ValueError('Only registered native training demand can update D')
    model = (replace(learner.cfg, freeze_ds=True), learner.d, learner.s, learner.gate)
    env = native._world(case, specification)
    sim, context = None, timing.context()
    prefix, last_cohort = [], None
    # Use the deterministic actor and existing T to generate the factual prefix.
    for period in range(1, opening_period):
        prepared = timing.observation(env, sim, context, period, case, model)
        action = 1 if period == 1 else learner.t.act([*prepared['x'], (169-period)/167], 0.)[0]
        sim, row, arriving = timing.step(env, sim, context, period, case, model, prepared, action)
        if prefix:
            timing.settle(env, prefix[-1], last_cohort)
        prefix.append(row)
        last_cohort = arriving

    prepared = timing.observation(env, sim, context, opening_period, case, model)
    features = learner.d.features(env).detach().clone()
    mean = learner.d.mean_from_features(features).detach()
    sigma = float(learner.cfg.sigma)
    rng = np.random.default_rng(native.key(learner.seed, 'deployment_pairs_v1', iteration, sample))
    old = matrix_hex(sim.deployment)

    def measure(latent, action):
        branch_env, branch_sim = fork(env, sim)
        branch_sim.dispatch_tags = None
        branch_context = deepcopy(context)
        preceding = [r for r in branch_sim.requests
                     if (opening_period-2)*24 <= r.arrival.time < (opening_period-1)*24]
        proposal = prepared if latent is None else timing.observation(
            branch_env, branch_sim, branch_context, opening_period, case,
            (model[0], FixedLatent(learner.d, latent), model[2], model[3]))
        result = _branch(branch_env, branch_sim, branch_context, model, case, opening_period,
                         2, proposal, action)
        if not action:
            timing.settle(env, prefix[-1], preceding)
            if not np.isclose(sum(prefix[-1]['penalized_delays']), result['first_released_p']):
                raise RuntimeError('The final prefix cohort did not settle at its registered deadline')
        return {'matrix': matrix_hex(proposal['candidate'] if action else sim.deployment),
                'replicas': int((proposal['candidate'] if action else sim.deployment).sum()),
                'rows': result['rows'], 'reward': result['reward_sum'] / 2,
                'terminal_backlog': result['terminal_backlog'],
                'opening_released_delay_sum': result['first_released_p']}

    keep = measure(None, 0)
    arrivals = [(r['trace_sha256'], r['requests']) for r in keep['rows']]
    if len(arrivals) != 2 or old != keep['matrix']:
        raise RuntimeError('Invalid physical reference')
    prefix_fields = ('period', 'active_matrix', 'action', 'requests', 'trace_sha256', 'reward_raw',
                     'e2e_penalized', 'p99', 'holding_cost', 'switch_cost', 'censored', 'drops', 'backlog_out')
    record = {'update': iteration, 'sample': sample, 'case': case, 'period': opening_period,
              'factual_prefix': [{k:r[k] for k in prefix_fields} for r in prefix],
              'prefix_last_cohort_settled_under': 'KEEP',
              'old_matrix': old, 'policy': learner.hashes()['D'], 'mean': mean.tolist(),
              'sigma': sigma, 'keep': keep, 'pairs': {}}
    gradient = torch.zeros_like(mean)
    for label, direction in exploration_directions(env.K, rng):
        plus = measure(mean + sigma * direction, 1)
        minus = measure(mean - sigma * direction, 1)
        for arm in (plus, minus):
            if [(r['trace_sha256'], r['requests']) for r in arm['rows']] != arrivals:
                raise RuntimeError('Paired action changed the external requests')
            if any(r['active_matrix'] != arm['matrix'] for r in arm['rows']):
                raise RuntimeError('A training arm changed the installed matrix')
        # The two arms share the KEEP return. Its subtraction cancels in the
        # directional derivative independently of the behavior gate probability.
        derivative = (plus['reward'] - minus['reward']) / (2 * sigma)
        gradient += derivative * direction
        record['pairs'][label] = {'direction': direction.tolist(), 'plus': plus, 'minus': minus,
                                  'plus_minus_keep': plus['reward'] - keep['reward'],
                                  'minus_minus_keep': minus['reward'] - keep['reward'],
                                  'directional_derivative': derivative,
                                  **layout_change(plus, minus, env.K, env.N)}
    print(json.dumps(record, allow_nan=False), file=log, flush=True)
    return features, gradient


def apply(learner, path):
    """Apply only the learned D tensors to the same starting D and S."""
    artifact = torch.load(Path(path), weights_only=True, map_location='cpu')
    hashes = learner.hashes()
    if (artifact['kind'] != 'paired_deployment_heads_v1' or artifact['seed'] != learner.seed
            or artifact['base_d'] != hashes['D'] or artifact['base_s'] != hashes['S_online']):
        raise ValueError('Deployment update requires its original seed and D/S weights')
    learner.d.load_state_dict(artifact['d'])
    if learner.hashes()['D'] != artifact['new_d']:
        raise RuntimeError('Deployment update artifact failed its weight identity check')


def head_optimizer(learner):
    parameters = [*learner.d.net[-1].parameters(), *learner.d.stage['head'].parameters()]
    return torch.optim.Adam(parameters, lr=.02)


def update_heads(learner, specification, contexts, iteration, raw, optimizer):
    """Fit only the D output layers. Preserve the factual sampling clocks and gradients."""
    rng, action_count = random_state(), learner.s.actions
    try:
        observations = [collect(learner, case, specification, opening, iteration, sample, raw)
                        for sample, case, opening in contexts]
    finally:
        learner.s.actions = action_count
        restore_random(rng)

    heads = optimizer.param_groups[0]['params']
    before = [learner.d.mean_from_features(f).detach() for f, _ in observations]
    old_weights = [p.detach().clone() for p in heads]
    loss = -torch.stack([learner.d.mean_from_features(f).dot(g) for f, g in observations]).mean()
    gradients = torch.autograd.grad(loss, heads)
    native_gradients = [weight.grad for weight in heads]
    try:
        for weight, gradient in zip(heads, gradients, strict=True):
            weight.grad = gradient
        norm = float(torch.nn.utils.clip_grad_norm_(heads, 5., error_if_nonfinite=True))
        optimizer.step()
    finally:
        for weight, gradient in zip(heads, native_gradients, strict=True):
            weight.grad = gradient
    with torch.no_grad():
        change = max((learner.d.mean_from_features(f) - initial).abs().max().item()
                     for (f, _), initial in zip(observations, before, strict=True))
        # The two heads are affine on frozen hidden features. This bounds an
        # output update and leaves replica counts under control of the policy.
        fraction = min(1., .30 / max(change, 1e-12))
        for weight, initial in zip(heads, old_weights, strict=True):
            weight.copy_(initial + fraction * (weight - initial))
    return dict(update=iteration, head_gradient_norm=norm, step_fraction=fraction,
                max_latent_change=change*fraction,
                global_redundancy_gradient=[float(g[4]) for _, g in observations],
                policy=learner.hashes()['D'])


ONLINE_PERIODS = (56, 136)


def deployment_optimizer_state(learner):
    if not hasattr(learner, 'paired_d_optimizer'):
        return None
    return dict(updates=learner.paired_d_updates, adam=learner.paired_d_optimizer.state_dict(),
                first_cycle=getattr(learner, 'paired_d_first_cycle', 0))


def restore_deployment_optimizer(learner, saved):
    if saved is None:
        if hasattr(learner, 'paired_d_optimizer'):
            del learner.paired_d_optimizer, learner.paired_d_updates
            if hasattr(learner, 'paired_d_first_cycle'):
                del learner.paired_d_first_cycle
        return
    optimizer = head_optimizer(learner)
    optimizer.load_state_dict(saved['adam'])
    count = saved['updates']
    if not isinstance(count, int) or count < 0 or any(
            int(entry['step']) != count for entry in optimizer.state.values()):
        raise ValueError('Checkpoint D pair-update count disagrees with its Adam moments')
    if count and len(optimizer.state) != len(optimizer.param_groups[0]['params']):
        raise ValueError('Incomplete D output-head optimizer state')
    first = saved.get('first_cycle', 0)
    if not isinstance(first, int) or first < 0:
        raise ValueError('Invalid deployment optimizer starting cycle')
    learner.paired_d_optimizer, learner.paired_d_updates, learner.paired_d_first_cycle = optimizer, count, first


def online_deployment_update(learner, candidate, worker, cycle, period):
    """Two fresh, registered training openings at each scheduled factual update block."""
    if period not in ONLINE_PERIODS or cycle < 0:
        raise ValueError('Unscheduled deployment update')
    iteration = len(ONLINE_PERIODS) * cycle + ONLINE_PERIODS.index(period)
    local_iteration = iteration - len(ONLINE_PERIODS)*getattr(learner, 'paired_d_first_cycle', 0)
    if getattr(learner, 'paired_d_updates', 0) != local_iteration:
        raise ValueError('Scheduled deployment update is missing its predecessor or is duplicated')
    if not hasattr(learner, 'paired_d_optimizer'):
        learner.paired_d_optimizer, learner.paired_d_updates = head_optimizer(learner), 0
    contexts = [(sample, make_case(DEMAND_SEED, 'DS', 20_000 + 2*iteration + sample, 8), opening)
                for sample, opening in enumerate((2, 6))]
    before, counts = learner.hashes(), learner.counts()
    folder = Path(worker) / 'deployment_pairs'
    folder.mkdir(exist_ok=True)
    evidence = folder / f'cycle_{cycle}_period_{period}.jsonl'
    with evidence.open('x', encoding='utf-8') as raw:
        info = update_heads(learner, candidate, contexts, iteration, raw, learner.paired_d_optimizer)
    after = learner.hashes()
    if any(before[k] != after[k] for k in before if k != 'D') or counts != learner.counts():
        raise RuntimeError('Auxiliary deployment learning changed another learner or its factual counts')
    learner.paired_d_updates += 1
    return dict(**info, cycle=cycle, period=period, completed_updates=learner.paired_d_updates,
                factual_gs=learner.steps+168*cycle+period, original_D=before['D'],
                frozen_S=before['S_online'], frozen_T=before['T'], prefix_windows=6,
                physical_branch_windows=36, cases=[c['id'] for _, c, _ in contexts],
                measurement=str(evidence.relative_to(worker)))


def train(checkpoint, output, updates=8, samples=2, diagnostic=False):
    prepare()
    output.mkdir(parents=True, exist_ok=False)
    configure(output)
    digest = file_hash(checkpoint)
    learner, identity = load_policy({'kind': 'checkpoint', 'path': str(checkpoint), 'sha256': digest})
    if identity['training_gs'] != 1712 and not diagnostic:
        raise ValueError('The four-arm study requires a 1,712 GS starting policy')
    if updates < 1 or samples < 1:
        raise ValueError('Expected a positive number of updates and training contexts')
    spec = native.read('runs/results/EXP112/protocol.json')['candidate']
    start, counts = learner.hashes(), learner.counts()
    optimizer = head_optimizer(learner)
    schedule = [(i, j, make_case(DEMAND_SEED, 'DS', 10_000 + i * samples + j, 8),
                 2 if (i * samples + j) % 2 == 0 else 6)
                for i in range(updates) for j in range(samples)]
    settings = {'seed': learner.seed, 'training_gs': identity['training_gs'], 'checkpoint': digest,
                'updates': updates, 'contexts_per_update': samples, 'hold': 2,
                'learning_rate': .02, 'max_latent_change_per_update': .30, 'sigma': learner.cfg.sigma,
                'cases': [c for _, _, c, _ in schedule],
                'case_openings': [p for _, _, _, p in schedule], 'diagnostic': diagnostic}
    (output/'registration.json').write_text(json.dumps(settings, indent=2)+'\n')
    logs = []
    with (output/'raw_physical_pairs.jsonl').open('x') as raw:
        for i in range(updates):
            contexts = [(j, c, p) for k, j, c, p in schedule if k == i]
            logs.append(update_heads(learner, spec, contexts, i, raw, optimizer))
            print(f'{i+1}/{updates} D updates', flush=True)
    end = learner.hashes()
    if any(start[k] != end[k] for k in start if k != 'D') or start['D'] == end['D']:
        raise RuntimeError('Invalid module change in D-only experiment')
    if file_hash(checkpoint) != digest or learner.counts() != counts:
        raise RuntimeError('Formal training state or other learner weights changed')
    artifact = dict(kind='paired_deployment_heads_v1', seed=learner.seed, base_d=start['D'],
                    base_s=start['S_online'], new_d=end['D'], d=learner.d.state_dict())
    temporary = output/'deployment.pt.tmp'
    torch.save(artifact, temporary)
    temporary.replace(output/'deployment.pt')
    receipt = dict(**settings, gradients=logs, before=start, after=end,
                   factual_prefix_windows=sum(p-1 for _, _, _, p in schedule),
                   counterfactual_windows=18*len(schedule), raw_reward_kept=True)
    (output/'complete.json').write_text(json.dumps(receipt, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--updates', type=int, default=8)
    parser.add_argument('--samples', type=int, default=2)
    parser.add_argument('--diagnostic', action='store_true', help='Allow a non-1712 diagnostic checkpoint')
    args = parser.parse_args()
    train(args.checkpoint, args.output, args.updates, args.samples, args.diagnostic)
