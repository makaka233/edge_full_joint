"""Independent whole-system comparison using a fixed historical provision and causal planning."""
import argparse
from contextlib import ExitStack, nullcontext
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch

from edge_joint import matched_service as native
from edge_joint.adaptive_physics import switch_cost
from research.DST_ARCHITECTURE_AUDIT.matrix_search import optimize_matrix
from research.DST_ARCHITECTURE_AUDIT.physical_floor import GA_MATRIX, decode_matrix
from research.DST_ARCHITECTURE_AUDIT.scheduler_control import AUDIT_CASES, run_episode, scheduler_override
from scripts import exp088_run as physics, exp115_parallel, exp115_train
from scripts.joint_compare_frozen import save
from scripts.prepare_joint_inputs import prepare


def run(args):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    prepare()
    args.output.mkdir(parents=True, exist_ok=False)
    native.ROOT = args.output/'private'
    native.install('multi')
    exp115_parallel.plan_guard = lambda seed: nullcontext()
    # The native evaluator expects a Learners container; no weights are loaded.
    learner = native.Learners(20261113)
    case = exp115_train.make_case(AUDIT_CASES[args.case][0], 'test', AUDIT_CASES[args.case][1], h=168)
    candidate = native.read('runs/results/EXP112/protocol.json')['candidate']
    ga = decode_matrix(GA_MATRIX, (28,32))
    save(args.output/'design.json',dict(case=case,case_name=args.case,periods=168,replicas=int(ga.sum()),
         original_provision='historical GA seed 20261113', learned_decision_networks=0,
         policy='static GA + MECTF; online price-class-preserving chain placement + one-window net-benefit gate + MECTF'))
    def forbidden(*args,**kwargs):
        raise AssertionError('Unexpected learned network inference')
    shared_flows=None
    for mode in ('static','planner'):
        decisions=[]
        def propose(cfg,env,latent,key):
            first=not decisions
            old=ga if first else env.old
            if mode=='planner':
                new,geometry=optimize_matrix(env,old)
                gain=(geometry['proxy_initial_seconds']-geometry['proxy_final_seconds'])*env.cost['delay_weight']
                fee=switch_cost(env,old,new) if not first else 0.
                steps=len(geometry['moves'])
            else:
                new,gain,fee,steps=ga,0.,0.,0
            accept=first or gain>fee+1e-12
            decisions.append(dict(period=len(decisions)+1,raw_delay_value=gain,fee=fee,changes_considered=steps,
                                  accept=bool(accept)))
            return SimpleNamespace(matrix=new)
        with ExitStack() as stack:
            stack.enter_context(patch.object(physics,'decode_placement',propose))
            stack.enter_context(patch.object(learner.d,'forward',lambda env:torch.zeros(8+3*env.K)))
            stack.enter_context(patch.object(learner.t,'act',lambda *_:(int(decisions[-1]['accept']),)))
            stack.enter_context(patch.object(learner.s.online,'forward',forbidden))
            stack.enter_context(patch.object(learner.t.online,'forward',forbidden))
            stack.enter_context(scheduler_override(learner,'mectf'))
            run_episode(args.output/mode,learner,case,candidate,168)
        path=args.output/mode
        flows=json.loads((path/'flows.json').read_bytes())
        rows=[json.loads(line) for line in (path/'periods.jsonl').read_bytes().splitlines()]
        if len(decisions)!=168 or len(rows)!=168 or any(sum(r['active_replicas'])!=int(ga.sum()) for r in rows):
            raise ValueError('Unregistered horizon or provision')
        if any((d['accept']!=(r['action'] in ('BOOTSTRAP','REDEPLOY'))) for d,r in zip(decisions,rows,strict=True)):
            raise ValueError('Physical actions differ from registered control')
        if shared_flows is not None and flows!=shared_flows:
            raise ValueError('External arrivals differ')
        shared_flows=flows
        save(path/'decisions.json',decisions)
    a=json.loads((args.output/'static/metrics.json').read_bytes())
    b=json.loads((args.output/'planner/metrics.json').read_bytes())
    if not all(np.isclose(a[k],b[k],rtol=0,atol=1e-10) for k in ('initial','holding')):
        raise ValueError('Static and adaptive provision prices differ')
    save(args.output/'checks.json',dict(requests=a['requests'],request_sha256=shared_flows['request_identity_sha256'],
         matched_initial_and_holding=True,matched_all_168_flows=True,decision_weight_loads=0))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--case',choices=AUDIT_CASES,required=True)
    cli.add_argument('--output',type=Path,required=True)
    run(cli.parse_args())
