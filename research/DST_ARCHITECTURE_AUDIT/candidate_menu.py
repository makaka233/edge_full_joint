"""Measure native two-way gating and a wider held-out menu from the same physical opening.

No counterfactual measurement enters a later policy decision. Each action is
installed once and held for two ordinary windows, with the native scoring tail.
"""
import argparse
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch

from edge_joint import matched_service as native
from edge_joint.adaptive_physics import solo_delay_bounds
from edge_joint.adaptive_training import matrix_hex
from edge_joint.joint_branches import _branch
from edge_joint.paired_layout_timing import terms
from research.DST_5040.deployment_improvement import FixedLatent, exploration_directions
from research.DST_5040.evaluate_policy_ablation import CASES
from scripts import exp088_run as physical
from scripts import exp115_parallel, exp115_train
from scripts.exp027_cases import fork
from scripts.joint_compare_frozen import file_hash, load_policy
from scripts.prepare_joint_inputs import prepare


def opening_menu(learner, env, sim, ctx, period, case, model, prepared):
    old = sim.deployment.copy()
    demand = prepared["demand"]
    base_floor = solo_delay_bounds(env.w, old)
    mean = learner.d.mean_from_features(learner.d.features(env)).detach()
    rng = np.random.default_rng(native.key(learner.seed, "structural_menu_v1", case["id"], period))
    choices = [("keep", None), ("native", None)]
    for label, direction in exploration_directions(env.K, rng):
        for sign, direction_sign in (("plus", 1), ("minus", -1)):
            latent = mean + direction_sign * learner.cfg.sigma * direction
            choices.append((f"{label}_{sign}", latent))
    facts = []
    expected = None
    native_decision = learner.t.act([*prepared["x"], (169-period)/167], 0.)[0]
    responses = {}
    for key, latent in choices:
        with torch.no_grad():
            e, s = fork(env, sim)
            s.dispatch_tags = None
            context = deepcopy(ctx)
            branch_model = model if latent is None else (model[0], FixedLatent(learner.d, latent), *model[2:])
            obs = physical.observation(e, s, context, period, case, branch_model)
            layout = old if key == "keep" else obs["candidate"]
            x = torch.tensor([*obs["x"], (169-period)/167], dtype=torch.float32)
            if key == "native":
                assert np.array_equal(layout, prepared["candidate"]) and np.array_equal(obs["x"], prepared["x"])
            keep = key == "keep"
            fee = 0. if keep else sum(torch.expm1(x[8:11]) * x.new_tensor([-.5, 1., -1.])).item()
            ts = 0. if keep else (learner.t.online.action_gap(x) * learner.t.online.reward_scale).item()
            d_floor = 0. if keep else float(np.sum(demand * (base_floor - solo_delay_bounds(e.w, layout))) / demand.sum())
            full_chain_score = e.cost["delay_weight"] * d_floor + fee
            tag = matrix_hex(layout)
            if tag not in responses:
                result = _branch(e, s, context, model, case, period, 2, obs, int(not keep))
                rows = result["rows"]
                identity = [(r["requests"], r["trace_sha256"]) for r in rows]
                if expected is None:
                    expected = identity
                assert identity == expected and all(r["active_matrix"] == tag for r in rows)
                total = sum(r["requests"] for r in rows)
                responses[tag] = dict(reward=float(result["reward_sum"]/2),
                    ms=1000 * sum(r["requests"] * r["e2e_penalized"] for r in rows)/total,
                    fee=sum(r["holding_cost"] + r["switch_cost"] for r in rows)/2,
                    severe=sum(r["reward_raw"] <= -20 for r in rows),
                    censored=sum(r["censored"] for r in rows), dropped=sum(r["drops"] for r in rows),
                    terminal=result["terminal_backlog"])
            facts.append(dict(arm=key, matrix=tag, replicas=int(layout.sum()), t_score=ts, chain_score=full_chain_score,
                              observed_fee_gain=fee, nine=([0.]*9 if keep else terms(x).tolist()), **responses[tag]))
    for r in facts:
        assert abs((facts[0]["fee"]-r["fee"]) - r["observed_fee_gain"]) < 1e-6
    assert (facts[1]["t_score"] > 0) == bool(native_decision)
    assert np.array_equal(old, sim.deployment)
    return dict(seed=learner.seed, case=case["id"], period=period, old_matrix=matrix_hex(old),
                native_redeploy=bool(native_decision), requests_per_window=[x[0] for x in expected],
                trace_by_window=[x[1] for x in expected], distinct=len(responses), actions=facts)


def run(args):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    prepare()
    native.ROOT = args.output / "private"
    native.install("multi")
    exp115_parallel.plan_guard = lambda _: nullcontext()
    path = args.checkpoint.resolve(strict=True)
    learner, identity = load_policy(dict(kind="checkpoint", path=str(path), sha256=file_hash(path)))
    if identity["training_gs"] != args.expected_gs or identity["seed"] != args.seed:
        raise ValueError("Unregistered checkpoint")
    learner.sreplay.data.clear()
    learner.sreplay.rebuild_successors()
    model = (replace(learner.cfg, freeze_ds=True), learner.d, learner.s, learner.gate)
    spec = native.read("runs/results/EXP112/protocol.json")["candidate"]
    dseed, index = CASES[args.case]
    case = exp115_train.make_case(dseed, "test", index, h=168)
    env, sim, ctx = native._world(case, spec), None, physical.context()
    args.output.mkdir(exist_ok=True, parents=True)
    actions = learner.s.actions
    with torch.no_grad():
        for period in range(1, args.period+1):
            prep = physical.observation(env, sim, ctx, period, case, model)
            if period == args.period:
                rows = opening_menu(learner, env, sim, ctx, period, case, model, prep)
                break
            pick = 1 if period == 1 else learner.t.act([*prep["x"], (169-period)/167], 0.)[0]
            sim, _, _ = physical.step(env, sim, ctx, period, case, model, prep, pick)
    learner.s.actions = actions
    if learner.hashes() != identity["hashes"]:
        raise RuntimeError("Physical evaluation changed a policy weight")
    rows["checkpoint_gs"] = identity["training_gs"]
    rows["original_policy_hashes"] = identity["hashes"]
    rows["case_name"] = args.case
    dest = args.output / "menu.json"
    temp = dest.with_suffix(".tmp")
    temp.write_text(json.dumps(rows, allow_nan=False, separators=(",", ":")))
    temp.replace(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--expected-gs", type=int, default=2048)
    parser.add_argument("--case", choices=["A","B","Z"], required=True)
    parser.add_argument("--period", type=int, choices=[2,26], required=True)
    run(parser.parse_args())
