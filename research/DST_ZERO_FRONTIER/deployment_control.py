"""Replace D alone with a constant, legal comparator layout while the native S and T act."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path

import numpy as np
import torch

from edge_joint import matched_service as native
from edge_joint.adaptive_physics import footprint, switch_cost
from edge_joint.adaptive_training import matrix_hex
from edge_joint.joint_report import physical_evaluation
from research.DST_ARCHITECTURE_AUDIT.placement_control import release_training_replay
from research.DST_ARCHITECTURE_AUDIT.score_projection import unpack_matrix
from research.DST_PLACEMENT_LEARNING.experiment import compact, full_case
from scripts import exp115_parallel
from scripts.joint_compare_frozen import load_policy, file_hash, save
from scripts.prepare_joint_inputs import prepare


def run(args):
    prepare()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    root=args.output.resolve()
    root.mkdir(parents=True,exist_ok=False)
    native.ROOT=root/'private'
    native.install('multi')
    exp115_parallel.plan_guard=lambda _:nullcontext()
    case=full_case(args.case)
    data=json.loads(args.design.read_bytes())
    ref=json.loads((args.reference/'registration.json').read_bytes())
    digest=file_hash(args.checkpoint)
    if (data['case']!=case or ref['case']!=case or ref['checkpoint']['sha256']!=digest
            or ref['training'] or ref['policy']!='joint'):
        raise ValueError('Design, frozen policy or external reference mismatch')
    learner,ident=load_policy(dict(kind='checkpoint',path=str(args.checkpoint.resolve()),sha256=digest))
    release_training_replay(learner,ident)
    if learner.hashes()!=ref['active_hashes']:
        raise ValueError('Frozen policy components differ from native comparison')
    candidate=native.read('runs/results/EXP112/protocol.json')['candidate']
    env=native.world(case,candidate)
    packed=data['matrices']['cap13.5']['hex']
    layout=unpack_matrix(packed,(env.K,env.N))
    fee=168*env.cost['holding_weight']*footprint(env,layout)+switch_cost(env,np.zeros_like(layout),layout)
    if np.any(layout.T@env.spec>env.capacity+1e-8) or not layout.any(1).all() or fee>13.5+1e-7:
        raise ValueError('Static deployment exceeds the registered resources or price')
    traj=physical_evaluation(learner,case,candidate,include_ledger=True,
                             placement_transform=lambda _env,_base,_period:layout)
    metrics, rows, flows=compact(traj,root/'requests.npz')
    if (flows!=json.loads((args.reference/'flows.json').read_bytes()) or len(rows)!=168
            or any(row['candidate_matrix']!=packed or row['active_matrix']!=packed for row in rows)
            or abs(metrics['total']-fee)>1e-7 or learner.hashes()!=ident['hashes']):
        raise AssertionError('Physical deployment, fees, cohort identities or weights changed')
    with (root/'periods.jsonl').open('w',encoding='utf-8') as stream:
        for r in rows:
            stream.write(json.dumps(r)+'\n')
    save(root/'flows.json',flows)
    save(root/'complete.json',dict(seed=ident['seed'],gs=ident['training_gs'],case=args.case,
         checkpoint_sha256=digest,design_sha256=file_hash(args.design),layout=matrix_hex(layout),
         native=json.loads((args.reference/'metrics.json').read_bytes()),fixed_d=metrics))
    print(args.case,ident['seed'],metrics['task_penalized']*1000,metrics['p99']*1000,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case',choices=('A','B'),required=True)
    for name in ('checkpoint','design','reference','output'):
        p.add_argument('--'+name,required=True,type=Path)
    run(p.parse_args())
