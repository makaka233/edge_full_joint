"""Add a same-count, same-price matrix-search candidate to earlier held-out menu openings."""
import argparse
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from edge_joint import matched_service as native
from edge_joint.adaptive_physics import solo_delay_bounds
from edge_joint.adaptive_training import matrix_hex
from edge_joint.joint_branches import _branch
from edge_joint.paired_layout_timing import terms
from research.DST_5040.evaluate_policy_ablation import CASES
from research.DST_ARCHITECTURE_AUDIT.matrix_search import optimize_matrix
from research.DST_ARCHITECTURE_AUDIT.decoder_certificate import geometry as decoder_geometry, support_lower_bound
from scripts import exp088_run as physical, exp115_parallel, exp115_train
from scripts.exp027_cases import fork
from scripts.joint_compare_frozen import file_hash, load_policy
from scripts.prepare_joint_inputs import prepare


def measure(learner, env, sim, ctx, model, prep, case, period, prior):
    assert prior["old_matrix"] == matrix_hex(sim.deployment)
    initial = prep["candidate"]
    native_arm = prior["actions"][1]
    assert native_arm["matrix"] == matrix_hex(initial)
    e,s = fork(env,sim)
    s.dispatch_tags = None
    proposed, audit = optimize_matrix(e,initial)
    geometry = decoder_geometry(e,case["decoder"])
    native_cert = support_lower_bound(initial,geometry)
    proposed_cert = support_lower_bound(proposed,geometry)
    if native_cert["excludes_native_decoder"]:
        raise AssertionError("A sufficient exclusion certificate rejected a real native output")
    context = deepcopy(ctx)
    with patch.object(physical,"decode_placement", return_value=SimpleNamespace(matrix=proposed)):
        observed = physical.observation(e,s,context,period,case,model)
    x = torch.tensor([*observed["x"],(169-period)/167],dtype=torch.float32)
    t_score = (learner.t.online.action_gap(x)*learner.t.online.reward_scale).item()
    both = _branch(e,s,context,model,case,period,2,observed,1)
    rows = both["rows"]
    assert [r["trace_sha256"] for r in rows] == prior["trace_by_window"]
    assert [r["requests"] for r in rows] == prior["requests_per_window"]
    assert all(r["active_matrix"] == matrix_hex(proposed) for r in rows)
    assert np.array_equal(proposed.sum(1),initial.sum(1))
    fee = sum(r["holding_cost"] + r["switch_cost"] for r in rows)/2
    dg = prior["actions"][0]["fee"]-fee
    observed_delta_fee = (torch.expm1(x[8:11])*x.new_tensor([-.5,1.,-1.])).sum().item()
    assert abs(dg-observed_delta_fee)<1e-6
    assert abs(rows[0]["holding_cost"]-torch.expm1(x[10]).item())<1e-6
    assert bool(np.isclose(float(torch.expm1(x[10]).item()), float(torch.expm1(
        torch.tensor(prep["x"][10])).item()), atol=1e-7,rtol=1e-6))
    demand=prep["demand"]
    chain = np.sum(demand*(solo_delay_bounds(env.w,sim.deployment)-solo_delay_bounds(env.w,proposed))) / demand.sum()
    n = sum(prior["requests_per_window"])
    return dict(arm="matrix_search",matrix=matrix_hex(proposed),replicas=int(proposed.sum()),t_score=t_score,
        chain_score=float(e.cost["delay_weight"]*chain+dg),observed_fee_gain=dg,nine=terms(x).tolist(),
        reward=float(both["reward_sum"]/2),ms=float(sum(r["e2e_penalized"]*r["requests"] for r in rows)/n*1000),
        fee=fee,severe=sum(r["reward_raw"]<=-20 for r in rows),censored=sum(r["censored"] for r in rows),
        dropped=sum(r["drops"] for r in rows),terminal=both["terminal_backlog"],audit=audit, native_certificate=native_cert, certificate=proposed_cert)


def run(args):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    prepare()
    root=args.menus.resolve()
    native.ROOT=root/f"{args.case}_{args.seed}_p2"/"private"
    native.install("multi")
    exp115_parallel.plan_guard=lambda _: nullcontext()
    path=args.checkpoint.resolve(strict=True)
    learner,identity=load_policy(dict(kind="checkpoint",path=str(path),sha256=file_hash(path)))
    assert identity["training_gs"]==args.expected_gs and identity["seed"]==args.seed
    learner.sreplay.data.clear()
    learner.sreplay.rebuild_successors()
    model=(replace(learner.cfg,freeze_ds=True),learner.d,learner.s,learner.gate)
    spec=native.read("runs/results/EXP112/protocol.json")["candidate"]
    dseed,index=CASES[args.case]
    case=exp115_train.make_case(dseed,"test",index,h=168)
    env,sim,ctx=native._world(case,spec),None,physical.context()
    with torch.no_grad():
        for p in range(1,27):
            prep=physical.observation(env,sim,ctx,p,case,model)
            if p in (2,26):
                home=root/f"{args.case}_{args.seed}_p{p}"
                prior=json.loads((home/"menu.json").read_bytes())
                assert identity["hashes"]==prior["original_policy_hashes"]
                assert prior.get("checkpoint_gs", 2048)==args.expected_gs
                if not (home/"matrix_search.json").is_file():
                    arm=measure(learner,env,sim,ctx,model,prep,case,p,prior)
                    tmp=home/"matrix_search.tmp"
                    tmp.write_text(json.dumps(arm,allow_nan=False,separators=(",",":")))
                    tmp.replace(home/"matrix_search.json")
            if p<26:
                pick=1 if p==1 else learner.t.act([*prep["x"], (169-p)/167],0.)[0]
                sim,_,_=physical.step(env,sim,ctx,p,case,model,prep,pick)
    assert learner.hashes()==identity["hashes"]


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",required=True,type=Path)
    p.add_argument("--menus",required=True,type=Path)
    p.add_argument("--seed",required=True,type=int)
    p.add_argument("--expected-gs",type=int,default=2048)
    p.add_argument("--case",required=True,choices=["A","B","Z"])
    run(p.parse_args())
