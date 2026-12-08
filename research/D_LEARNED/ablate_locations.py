"""Compare host preferences at the same observed stage/price-class replica counts."""
import argparse
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from edge_joint import matched_service as native
from research.DST_ARCHITECTURE_AUDIT.scheduler_control import period_rows, read, run_episode
from research.DST_ARCHITECTURE_AUDIT.score_projection import placement_quotas, project_scores, unpack_matrix
from scripts import exp088_run as physics, exp115_parallel
from scripts.joint_compare_frozen import save
from scripts.prepare_joint_inputs import prepare
from .evaluate import restored


def evaluate(reference, warm, cold, target):
    prepare()
    torch.set_num_threads(1)
    native.ROOT = target.resolve() / 'private'
    native.install('multi')
    trained, endpoint = restored(warm)
    scorer, source = restored(cold) if cold is not None else (trained, endpoint)
    record = read(reference / 'registration.json')
    if (record['timing'] != '2h' or record['base']['hashes'] != trained.hashes()
            or source['seed'] != endpoint['seed'] or source['d_actor'] != 'direct-matrix'
            or cold is not None and source['training_gs'] != 0):
        raise ValueError('Expected a fixed-clock replay with the same S/T and same-seed direct node scores')
    rows = period_rows(reference)
    matrices = iter(unpack_matrix(row['active_matrix'], (28, 32)) for row in rows)
    swaps = []

    @torch.no_grad()
    def choose(cfg, env, scores, key):
        ref = next(matrices)
        ranks = scorer.d(env).numpy().reshape(ref.shape)
        quotas = placement_quotas(ref, env.capacity)
        layout = project_scores(ranks, quotas, env.spec, env.capacity).layout
        swaps.append(int(np.count_nonzero(layout != ref))//2)
        return SimpleNamespace(matrix=layout)

    case = record['case']
    spec = native.read('runs/results/EXP112/protocol.json')['candidate']
    with patch.object(exp115_parallel, 'plan_guard', lambda _: nullcontext()), \
            patch.object(physics, 'decode_placement', choose), patch.object(trained.t, 'act', return_value=(1,)):
        run_episode(target, trained, case, spec, len(rows))
    actual = period_rows(target)
    if next(matrices, None) is not None or read(target/'flows.json') != read(reference/'flows.json'):
        raise AssertionError('External traffic or evaluation horizon changed')
    for base, ablated in zip(rows, actual, strict=True):
        if (base['requests'] != ablated['requests'] or base['action'] != ablated['action']
                or not np.isclose(base['holding_cost'], ablated['holding_cost'], atol=1e-10, rtol=0)):
            raise AssertionError('The matched counts, clock or holding fees differ')
    m = read(target/'metrics.json')
    save(target/'comparison.json', dict(endpoint=endpoint['training_gs'], seed=endpoint['seed'], case=case['id'], scorer_gs=source['training_gs'],
         reference=str(reference), swapped_copies_per_window=swaps, count_and_class_matched=True,
         request_sha256=record['request_sha256'], mean_ms=1000*m['task_penalized'], reward=m['reward'],
         switch_cost=m['switch'], holding_cost=m['holding'], reference_hashes=record['hashes']))
    print(case['id'], np.mean(swaps), 1000*m['task_penalized'], m['reward'], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--initial', type=Path, help='Use initial direct D scores. Omit to use the trained direct D.')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    evaluate(a.reference, a.checkpoint, a.initial, a.output)
