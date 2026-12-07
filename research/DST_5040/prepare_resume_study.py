"""Create the single audited D/T-improved checkpoint shared by the two S training arms."""
import argparse
import json
from pathlib import Path

import torch

from edge_joint import matched_service as native
from edge_joint.adaptive_storage import publish, random_state, restore_random
from research.DST_5040 import deployment_improvement, timing_calibration
from scripts.joint_compare_frozen import file_hash
from scripts.prepare_joint_inputs import prepare
from scripts.train_paired_joint import configure


def prepare_seed(study, inputs, output, seed):
    frozen = study / 'evaluation' / str(seed) / 'A' / 'DT' / 'registration.json'
    registered = json.loads(frozen.read_bytes())
    checkpoint = study / 'recovery' / 'workers' / 'paired' / str(seed) / 'last.pt'
    d_path = study / 'D' / str(seed) / 'deployment.pt'
    t_path = study / 'T' / str(seed) / 'calibration.json'
    sha = file_hash(checkpoint)
    artifacts = {'D': file_hash(d_path), 'T': file_hash(t_path)}
    if (registered['arm'] != 'DT' or registered['checkpoint']['sha256'] != sha
            or registered['artifact_sha256'] != artifacts or registered['seed'] != seed):
        raise ValueError('Source or adaptation artifacts differ from the published D/T evaluation')
    destination = output / f'{seed}.pt'
    receipt = output / f'{seed}.json'
    if destination.exists() or receipt.exists():
        raise FileExistsError(f'A study start already exists for {seed}')
    original = torch.load(checkpoint, map_location='cpu', weights_only=False, mmap=True)
    if (original['seed'] != seed or original['checkpoint_gs'] != 1712 or original['cycle'] != 4
            or original['stopped'] or 'online_deployment' in original['state']):
        raise ValueError('Expected the full original paused checkpoint before cycle five')
    learner = native.Learners(seed, scales=original['scales'])
    learner.restore(original['state'])
    counts = learner.counts()
    if learner.hashes() != registered['original_hashes']:
        raise ValueError('Unexpected original weights')
    rng = random_state()
    try:
        timing_calibration.apply(learner, t_path)
        timing_history = timing_calibration.initialize_history_for_continuation(learner.t, inputs, seed)
        deployment_improvement.apply(learner, d_path)
    finally:
        restore_random(rng)
    actual = learner.hashes()
    if actual != registered['active_hashes'] or counts != learner.counts():
        raise RuntimeError('Adapted weights or factual counts failed the shared-start audit')

    # D adapted just these two output heads. The native Adam has valid moments
    # for all other parameters, while these four tensors now start a new history.
    heads = [*learner.d.net[-1].parameters(), *learner.d.stage['head'].parameters()]
    head_ids = {id(p) for p in heads}
    cleared = []
    for name, parameter in learner.d.named_parameters():
        if id(parameter) in head_ids:
            if learner.dopt.state.pop(parameter, None) is None:
                raise RuntimeError(f'Missing original Adam state for {name}')
            cleared.append(name)
        elif not torch.equal(parameter, original['state']['d'][name]):
            raise RuntimeError(f'D adaptation changed a parameter outside its output heads: {name}')
    if len(cleared) != 4:
        raise RuntimeError('Expected both weight and bias of two deployment output heads')

    # The previous physical ablation retained adapted weights only. The new auxiliary
    # Adam starts empty at cycle 5, with training-case keys tied to absolute cycles.
    learner.paired_d_optimizer = deployment_improvement.head_optimizer(learner)
    learner.paired_d_updates, learner.paired_d_first_cycle = 0, original['cycle'] + 1
    adapted = learner.state()
    untouched = ('s', 's_actions', 'sreplay', 'gate', 'gopt', 'rng', 'drng', 'srng', 'offset',
                 'steps', 'episodes', 'd_updates', 'value_updates')
    for key in untouched:
        if native.digest(adapted[key]) != native.digest(original['state'][key]):
            raise RuntimeError(f'Unexpected change to shared checkpoint component {key}')
    if adapted['online_deployment']['adam']['state']:
        raise RuntimeError('D auxiliary optimizer must start with empty moments')
    metadata = dict(seed=seed, source_sha256=sha, artifacts=artifacts, counts=counts,
                    hashes=actual, original_hashes=registered['original_hashes'], training_gs=1712,
                    native_d_adam_cleared=cleared, auxiliary_d_first_cycle=learner.paired_d_first_cycle,
                    auxiliary_d_updates=0, timing_history=timing_history)
    publish(destination, {**original, 'state': adapted, 'online_improvements': True,
                          'kind': 'adapted_full_cycle', 'resume_study': metadata})
    metadata['prepared_sha256'] = file_hash(destination)
    receipt.write_text(json.dumps(metadata, indent=2) + '\n')
    return metadata


def main(args):
    prepare()
    args.output.mkdir(exist_ok=True, parents=True)
    configure(args.output)
    for seed in args.seeds:
        result = prepare_seed(args.study, args.inputs, args.output, seed)
        print(seed, result['prepared_sha256'], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study', type=Path, required=True, help='Original four-arm experiment root')
    p.add_argument('--inputs', type=Path, required=True, help='Per-seed cycle 2–4 training-pair logs')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seeds', type=int, nargs='+', default=list(range(20261113, 20261118)))
    main(p.parse_args())
