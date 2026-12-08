"""Run a scheduling intervention on original EXP115 demand and physical settlement."""
import argparse
from contextlib import ExitStack, nullcontext
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from edge_joint import matched_service as native
from research.DST_ARCHITECTURE_AUDIT import mectf
from research.DST_ARCHITECTURE_AUDIT.placement_control import release_training_replay
from research.DST_ARCHITECTURE_AUDIT.scheduler_control import (
    fixed_decisions, period_rows, read, run_episode, scheduler_override,
)
from research.S_LATENCY.dispatch import DispatchWeights, policy_context
from scripts import exp115_parallel, exp115_train
from scripts.joint_compare_frozen import file_hash, load_policy, save
from scripts.prepare_joint_inputs import prepare


# EXP116 comparison/exp116_frozen/deterministic.py at 03cbc7e.
P3_SHA256 = '546e9fde76fd653a36b56357dad805a81d2d2bcf97ed56d764204daeb694a7d2'
PAIRED_FIELDS = ('period', 'requests', 'action', 'active_matrix', 'candidate_matrix',
                 'holding_cost', 'switch_cost')


def attach_location_head(learner, checkpoint, identity, checkpoint_sha=None):
    """Attach a snapshot's learned D positions when its verified sidecar is present."""
    from research.DST_ARCHITECTURE_AUDIT.score_projection import placement_quotas
    from research.DST_PLACEMENT_LEARNING.model import LocationHead, location_features

    path = Path(checkpoint)
    head_path, meta_path = path.with_suffix('.head.pt'), path.with_suffix('.json')
    meta = read(meta_path) if meta_path.is_file() else {}
    if not head_path.is_file():
        if meta.get('arm') == 'location' or meta.get('head_sha256') is not None:
            raise ValueError(f'Registered learned deployment requires its companion {head_path}')
        return None
    sha = checkpoint_sha or file_hash(path)
    head_sha = file_hash(head_path)
    if meta and (meta.get('checkpoint_sha256') != sha or meta.get('hashes') != identity['hashes']
                 or meta.get('head_sha256') != head_sha):
        raise ValueError('Deployment snapshot does not match its recorded tensors and head')
    payload = torch.load(head_path, map_location='cpu', weights_only=True)
    if (payload['version'], payload['checkpoint_sha256'], payload['model_seed'], payload['training_gs']) != (
            1, sha, identity['seed'], identity['training_gs']):
        raise ValueError('Deployment position head and base checkpoint are not a matched pair')
    head = LocationHead()
    head.load_state_dict(payload['state_dict'])
    head.eval()

    def place(env, raw):
        result = head.layout(location_features(env, raw), raw, env.spec, env.capacity)
        if (not np.array_equal(placement_quotas(result, env.capacity), placement_quotas(raw, env.capacity))
                or np.any(result.T @ env.spec > env.capacity + 1e-8)):
            raise ValueError('Position head changed a quota or exceeded physical capacity')
        return result

    learner.cfg = replace(learner.cfg, location_transform=place)
    return head_sha


def run_case(output: Path, *, seed, part='test', index=0, periods=8, policy='p3',
             weights=None, checkpoint=None, reference=None, layout=None, s_checkpoint=None,
             dispatch_context=None):
    """With a reference, replay D/T while S and physical queues evolve causally."""
    if part not in ('DS', 'test') or not 1 <= periods <= (8 if part == 'DS' else 168):
        raise ValueError('Use 1..8 DS periods for fitting or 1..168 test periods for evaluation')
    if policy not in ('p3', 'native', 'candidate', 'neural', 'neural-initial', 'external') or (policy == 'native' and checkpoint is None):
        raise ValueError('Native S requires its frozen checkpoint')
    if policy == 'external' and dispatch_context is None:
        raise ValueError('External scheduling requires an explicit dispatch context')
    if (s_checkpoint is not None) != (policy == 'neural'):
        raise ValueError('A neural S checkpoint must accompany exactly the neural policy')
    if policy in ('neural', 'neural-initial') and checkpoint is None and reference is None:
        raise ValueError('The neural S needs a reference checkpoint identity')
    if layout is not None and reference is not None:
        raise ValueError('Choose reference D/T or a single fixed layout')
    if checkpoint is None and layout is None and reference is None:
        raise ValueError('Supply a checkpoint, fixed deployment, or reference D/T sequence')
    if policy == 'p3':
        source = Path(mectf.__file__).read_bytes().replace(b'\r\n', b'\n')
        if sha256(source).hexdigest() != P3_SHA256:
            raise ValueError('Registered deterministic P3 implementation differs')
    if policy != 'candidate' and weights is not None:
        raise ValueError('Only the candidate S accepts adjusted coefficients')
    prepare()
    torch.set_num_threads(1)
    case = exp115_train.make_case(seed, part, index, h=8 if part == 'DS' else 168)
    candidate = native.read('runs/results/EXP112/protocol.json')['candidate']
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    native.ROOT = output / 'private'
    native.install('multi')
    spec = None
    head_sha = None
    registered = None
    if reference is not None:
        reference = Path(reference).resolve()
        registered = read(reference / 'registration.json')
        if registered['case'] != case or registered['periods'] != periods:
            raise ValueError('Reference case or physical horizon differs')
    if checkpoint is not None:
        path = Path(checkpoint).resolve(strict=True)
        spec = dict(kind='checkpoint', path=str(path), sha256=file_hash(path))
        learner, identity = load_policy(spec)
        release_training_replay(learner, identity)
        head_sha = attach_location_head(learner, path, identity, spec['sha256'])
    else:
        # All D/T choices and the original S are bypassed in this arm.
        # Only the five registered network seeds have native optimizer settings.
        reference_seed = None
        if registered is not None:
            reference_seed = registered.get('seed') or (registered.get('identity') or {}).get('seed')
        learner = native.Learners(reference_seed or 20261113)
        identity = None
    if reference is not None:
        if spec and head_sha != registered.get('head_sha256'):
            raise ValueError('Different learned D positions supplied for replay')
        head_sha = registered.get('head_sha256')
        if spec and registered['checkpoint']['sha256'] != spec['sha256']:
            raise ValueError('Different checkpoint supplied for replay')
        rows = period_rows(reference)
        if len(rows) != periods:
            raise ValueError('Incomplete D/T reference')
    elif layout is not None:
        if len(bytes.fromhex(layout)) != 112:
            raise ValueError('Expected a 28 x 32 deployment in bit-packed hex')
        rows = [dict(candidate_matrix=layout, action='BOOTSTRAP' if i == 0 else 'KEEP')
                for i in range(periods)]
    else:
        rows = None
    neural_receipt = None
    if policy == 'neural-initial':
        from research.S_LATENCY.neural import enable_neural
        if reference is not None:
            base_seed = registered.get('seed') or (registered.get('identity') or {}).get('seed')
            if base_seed is None or base_seed != learner.seed:
                raise ValueError('Initial neural S needs the registered D/T checkpoint seed')
        enable_neural(learner, reset_scheduler=True)
        if learner.s.updates:
            raise ValueError('Initial neural S already has DDQN updates')
        neural_receipt = dict(updates=0, seed=learner.seed, hashes={
            k: v for k, v in learner.hashes().items() if k.startswith('S_')})
    if policy == 'neural':
        from research.S_LATENCY.neural import enable_neural
        path = Path(s_checkpoint).resolve(strict=True)
        state = torch.load(path, map_location='cpu', weights_only=True)
        if reference is not None:
            source_sha = registered['checkpoint']['sha256']
            seed_id = registered['seed'] if 'seed' in registered else registered['identity']['seed']
        else:
            source_sha, seed_id = spec['sha256'], identity['seed']
        if state.get('head_sha256') != head_sha:
            raise ValueError('Neural S and deployment position head did not share a training configuration')
        if state['source_sha256'] != source_sha or state['seed'] != seed_id:
            raise ValueError('Neural S parent checkpoint differs from the registered native policy')
        if state['updates'] < 1 or state['s']['updates'] != state['updates']:
            raise ValueError('Invalid measured DDQN update count')
        trained_weights = DispatchWeights(**state['s']['causal_dispatch']['weights'])
        enable_neural(learner, weights=trained_weights, reset_scheduler=True)
        learner.s.load_state_dict(state['s'])
        neural_receipt = dict(sha256=file_hash(path), updates=state['updates'], source_sha256=source_sha,
                              seed=seed_id, hashes={k: v for k, v in learner.hashes().items() if k.startswith('S_')})
    with ExitStack() as stack:
        # Every job has a private plan directory, including on Windows.
        stack.enter_context(patch.object(exp115_parallel, 'plan_guard', lambda _: nullcontext()))
        if rows is not None:
            stack.enter_context(fixed_decisions(rows, learner))
            stack.enter_context(patch.object(learner.d, 'forward', lambda env: torch.zeros(8 + 3*env.K)))
        if policy == 'candidate':
            if weights is None:
                weights = DispatchWeights()
            if isinstance(weights, dict):
                weights = DispatchWeights(**weights)
            stack.enter_context(policy_context(learner, weights))
        if policy == 'p3':
            stack.enter_context(scheduler_override(learner, 'mectf'))
        if dispatch_context is not None:
            stack.enter_context(dispatch_context(learner))
        run_episode(output, learner, case, candidate, periods, allow_training_demand=part == 'DS')
    flows = read(output / 'flows.json')
    if reference is not None:
        if flows != read(reference / 'flows.json'):
            raise ValueError('Request identities or per-window external arrivals differ')
        for expected, actual in zip(rows, period_rows(output), strict=True):
            for field in PAIRED_FIELDS:
                if expected[field] != actual[field]:
                    raise ValueError(f'D/T or physical inputs differ on {field} at period {actual["period"]}')
    save(output / 'registration.json', dict(case=case, policy=policy, weights=asdict(weights) if weights else None,
         layout=layout, reference=str(reference) if reference else None, checkpoint=spec, identity=identity,
         s_checkpoint=neural_receipt, head_sha256=head_sha,
         periods=periods, matched_fields=PAIRED_FIELDS if reference else [], request_sha256=flows['request_identity_sha256']))
    return read(output / 'metrics.json')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--seed', type=int, required=True)
    cli.add_argument('--index', type=int, default=0)
    cli.add_argument('--periods', type=int, default=168)
    cli.add_argument('--part', choices=('test','DS'), default='test')
    cli.add_argument('--policy', choices=('native','p3','candidate','neural','neural-initial'), required=True)
    cli.add_argument('--checkpoint', type=Path)
    cli.add_argument('--s-checkpoint', type=Path)
    cli.add_argument('--reference', type=Path)
    cli.add_argument('--layout')
    cli.add_argument('--weights', type=float, nargs=3, metavar=('CHAIN','EXTERNALITY','INBOUND'))
    args = vars(cli.parse_args())
    if args['weights'] is not None:
        args['weights'] = DispatchWeights(*args['weights'])
    result = run_case(**args)
    print({key: result[key] for key in ('requests','task_penalized','p99','reward','total')}, flush=True)
