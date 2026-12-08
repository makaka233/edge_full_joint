"""Measure the value of replica locations with identical per-stage provision and tariffs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, nullcontext
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from edge_joint import matched_service as native
from edge_joint.adaptive_physics import capacity_ok, footprint
from edge_joint.adaptive_training import matrix_hex
from edge_joint.joint_report import physical_evaluation
from research.DST_ARCHITECTURE_AUDIT.matrix_search import optimize_matrix
from research.DST_ZERO_FRONTIER.attainable import make_layouts
from research.S_LATENCY.dispatch import DispatchWeights, policy_context
from scripts import exp115_parallel, exp115_train
from scripts.prepare_joint_inputs import prepare
from .evaluate import CASES
from .opportunity import csv_rows, write_json
from .rule_factorial import original

CASES_TO_RUN = ('923', '924')
DESIGNS = ('cap6', 'cap10.5')
POLICIES = ('reference', 'shuffle_4103', 'shuffle_4109', 'local_search')


def choose_layout(env, matrix, arm):
    if arm == 'reference':
        return matrix, {}
    if arm == 'local_search':
        return optimize_matrix(env, matrix)
    rng = np.random.default_rng(int(arm.removeprefix('shuffle_')))
    result = matrix.copy()
    for capacity in np.unique(env.capacity, axis=0):
        nodes = np.flatnonzero((env.capacity == capacity).all(axis=1))
        result[:, nodes] = matrix[:, rng.permutation(nodes)]
    return result, {}


def run_case(task):
    case_id, designs, root, out = task
    torch.set_num_threads(1)
    native.install('multi')
    seed, index, periods = CASES[case_id]
    case = exp115_train.make_case(seed, 'test', index, h=periods)
    candidate = native.read('runs/results/EXP112/protocol.json')['candidate']
    baseline, fixed_label, keys = original(root/'frozen'/f'cap10.5_20261113_0_{case_id}')
    with TemporaryDirectory(dir=out) as tmp, patch.object(exp115_parallel,'plan_guard',lambda _:nullcontext()):
        native.ROOT = Path(tmp)
        env = native.world(case, candidate)
        env.w.t = 0
        layouts = make_layouts(env, caps=(6., 10.5, 13.5), scenarios=12, temperature=.015)
        assert matrix_hex(layouts['cap10.5'][0]) == fixed_label
        for design in designs:
            reference = layouts[design][0]
            for arm in POLICIES:
                folder = out/case_id/design/arm
                folder.mkdir(parents=True,exist_ok=True)
                path = folder/'summary.json'
                if path.exists():
                    continue
                matrix, diagnostic = choose_layout(env, reference, arm)
                for capacity in np.unique(env.capacity, axis=0):
                    same = (capacity == env.capacity).all(axis=1)
                    np.testing.assert_array_equal(matrix[:,same].sum(axis=1), reference[:,same].sum(axis=1))
                assert capacity_ok(matrix,env.spec,env.capacity) and matrix.any(axis=1).all()
                np.testing.assert_allclose(footprint(env,reference),footprint(env,matrix),rtol=0,atol=1e-10)
                encoded = matrix_hex(matrix)
                counts = {'changed_positions':int((matrix!=reference).sum()),'replicas':int(matrix.sum())}
                if design == 'cap10.5' and arm == 'reference':
                    summary = {k:baseline[k] for k in ('reward','mean_ms','p99_ms','fee','severe','censored','dropped','terminal','requests')}
                    summary['source_sha256'] = baseline['windows_sha256']
                else:
                    learner = native.Learners(20261113)
                    with ExitStack() as stack:
                        stack.enter_context(patch.object(learner.s,'observe_dispatch',None,create=True))
                        stack.enter_context(policy_context(learner,DispatchWeights()))
                        result = physical_evaluation(learner,case,candidate,periods=periods,policy='keep',
                                                     placement_transform=lambda e,c,p:matrix)
                    rows = result['rows']
                    seen = [(ext,r['trace_sha256'],r['requests']) for ext,r in zip(result['external_step_hashes'],rows,strict=True)]
                    assert seen == keys and result['trace_hash'] == baseline['trace']
                    assert all(r['active_matrix']==encoded for r in rows) and all(r['action']=='KEEP' for r in rows[1:])
                    m = result['metrics']
                    summary = dict(reward=m['reward'],mean_ms=1000*m['task_penalized'],p99_ms=1000*m['p99'],fee=m['total'],
                                   severe=m['severe'],censored=m['censored'],dropped=m['dropped'],terminal=m['terminal'],requests=m['requests'])
                    csv_rows(folder/'windows.csv',[dict(period=r['period'],requests=r['requests'],raw_reward=r['reward_raw'],
                            e2e_penalized=r['e2e_penalized'],fee=r['holding_cost']+r['switch_cost'],
                            trace=r['trace_sha256'],external=k[0]) for r,k in zip(rows,keys,strict=True)])
                    summary['source_sha256'] = hashlib.sha256((folder/'windows.csv').read_bytes()).hexdigest()
                if diagnostic:
                    write_json(folder/'search.json',diagnostic)
                write_json(path,dict(case=case_id,design=design,arm=arm,layout=encoded,trace=baseline['trace'],
                                     **counts,**summary))
                print(case_id,design,arm,counts['changed_positions'],round(summary['mean_ms'],3),flush=True)


def run(root,output,workers):
    prepare()
    output.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(run_case,[(case,(design,),root,output) for case in CASES_TO_RUN for design in DESIGNS]))
    rows = []
    for case in CASES_TO_RUN:
        for design in DESIGNS:
            group=[json.loads((output/case/design/arm/'summary.json').read_bytes()) for arm in POLICIES]
            ref=group[0]
            for row in group:
                assert abs(row['fee']-ref['fee'])<1e-8 and row['requests']==ref['requests'] and row['trace']==ref['trace']
                for k in ('reward','mean_ms','p99_ms','fee'):
                    row['minus_reference_'+k]=row[k]-ref[k]
            rows.extend(group)
    csv_rows(output/'matched_locations.csv',rows)
    write_json(output/'verification.json',dict(cases=CASES_TO_RUN,designs=DESIGNS,arms=POLICIES,periods_per_arm=168,
               cells=len(rows),equal_per_stage_per_capacity_class=True,matched_demand=True,identical_episode_fees=True))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    run(args.root.resolve(),args.output.resolve(),args.workers)
