"""Run the native 32-GS D/S warm-up with a random outcome-trained scheduler."""
import argparse
import json
from pathlib import Path

import torch

from edge_joint import matched_service as native
from edge_joint.paired_native import episode
from research.S_LEARNED.joint import enable_outcome
from research.S_LEARNED.ranker import FEATURE_NAMES
from scripts.exp115_train import make_case
from scripts.prepare_joint_inputs import prepare
from scripts.train_paired_joint import configure, DEMAND_SEED


def run(seed, windows, folder, *, cold_start=False, cold_sampling="resident-count"):
    folder.mkdir(parents=True, exist_ok=False)
    prepare()
    configure(folder)
    candidate = native.read("runs/results/EXP112/protocol.json")["candidate"]
    learner = native.Learners(seed)
    enable_outcome(learner, cold_start=cold_start, cold_sampling=cold_sampling)
    initial = learner.hashes()
    rows = []
    for index in range(windows // 8):
        case = make_case(DEMAND_SEED, 'DS', index, 8)
        result = episode(learner, case, candidate)
        for row in result['rows']:
            rows.append(dict(global_step=len(rows) + 1, case=case['id'], interventions=row['s_interventions'],
                             scheduler_update=row['s_boundary']))
        metrics = result['metrics']
        print(json.dumps(dict(gs=learner.steps, mean_ms=1000*metrics['task_penalized'],
                              censored=metrics['censored'], counts=learner.counts())), flush=True)
    saved = learner.state()
    # Exercise the actual serialization and automatic architectural restoration.
    torch.save(saved, folder / 'resume.pt')
    restored = native.Learners(seed)
    restored.restore(torch.load(folder / 'resume.pt', weights_only=False, map_location='cpu'))
    if restored.hashes() != learner.hashes() or restored.counts() != learner.counts():
        raise RuntimeError('Native resume changed policy weights or optimizer counters')
    if len(restored.s.history) != len(learner.s.history):
        raise RuntimeError('Native resume lost measured intervention groups')
    network = dict(kind='learned_dispatch_v1', seed=seed, features=list(FEATURE_NAMES),
                   state_dict=learner.s.online.state_dict())
    if cold_start:
        network['cold_temperature'] = learner.s.online.cold_temperature
        network['cold_sampling'] = learner.s.cold_sampling
    torch.save(network, folder / 'ranker.pt')
    record = dict(seed=seed, windows=windows, initial_hashes=initial, final_hashes=learner.hashes(),
                  restored=True, counts=learner.counts(), groups_in_memory=len(learner.s.history), rows=rows)
    if cold_start:
        record.update(cold_start=learner.s.specification(), final_temperature=learner.s.online.cold_temperature)
    (folder / 'result.json').write_text(json.dumps(record, indent=2, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--seed', type=int, required=True)
    cli.add_argument('--windows', type=int, choices=(8, 16, 24, 32), default=32)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--cold-start', action='store_true')
    cli.add_argument('--cold-sampling', choices=("uniform","resident-count"), default="resident-count")
    args = cli.parse_args()
    run(args.seed, args.windows, args.output.resolve(), cold_start=args.cold_start, cold_sampling=args.cold_sampling)
