"""P7 exact 28-stage two-macro native-DDQN integration smoke.

Uses a SPARSE declared synthetic arrival tape for correctness only. No claims
about steady-state 2500-4500 users, 20 requests/s, or D/T learning.
"""
from __future__ import annotations
from pathlib import Path
import argparse
import json
from types import SimpleNamespace

import numpy as np
import torch

from edge_d.world import make_world
from edge_d._engine.edge_rl.model import Arrival
from edge_s.agent import SchedulingAgent
from edge_joint.physical_rebuild.macro_reference import arrival_tape_digest
from edge_joint.physical_rebuild.p6_joint import build_p4_joint_rollout
from research.PHYSICAL_REBUILD_P0.smoke import make_legal_layout


class FixedD:
    """Reproduce one legal full matrix, NOT a learned deployment policy."""
    def __init__(self, matrix):
        self.scores = torch.as_tensor(np.where(matrix, 2., -2.),dtype=torch.float32).flatten()

    def __call__(self, env):
        return self.scores


class FixedT:
    """Keep baseline for the physical stage replay contract only."""
    def act(self, obs, epsilon):
        return 0, [0., 0.], False


def run(output: Path, seed=20261210):
    env=make_world(seed,0,"holdout")
    base=make_legal_layout(env)
    native_s=SchedulingAgent(seed=seed+23,resource_q_prior=False)
    learners=SimpleNamespace(seed=seed, d=FixedD(base), s=native_s, t=FixedT(),
                             cfg=SimpleNamespace(d_actor="direct-matrix"))
    learners.hashes=lambda: {"D":"fixed-legal","S_online":f"real-DDQN-v{native_s.version}","T":"fixed-KEEP"}
    rollout=build_p4_joint_rollout(learners,env,archive_root=output/"archive",
                                   timeout_seconds=1.5,collect_stage_samples=True,
                                   stage_capacity=1024)
    rollout.t_observation=lambda *_args,**_kwargs: np.zeros(74,dtype=np.float32)
    rollout.enable_native_s_training(seed=seed+31,capacity=4096,
                                    samples_per_update=8,min_experience=8,
                                    updates_per_macro=1)
    # End-of-cycle arrival is deliberately carried to the next real macro;
    # there are NO fake 8-period resets or undisclosed traffic.
    a0=[Arrival(.2+i*.05,1000+i,i%env.N,i%10) for i in range(32)]
    a0.append(Arrival(7199.95,200001,0,0))
    a1=[Arrival(7200.1+i*.07,3000+i,(i+1)%env.N,i%10) for i in range(32)]
    before=rollout.runner.sim
    reports=[]
    for tape in (a0,a1):
        reports.append(rollout.run_period(tape,
                        expected_tape_sha256=arrival_tape_digest(tape)))
        if rollout.runner.sim is not before:
            raise RuntimeError("P7 substituted a new simulator at the macro boundary")
    if [r["physical"]["physical_end"] for r in reports]!=[7200.,14400.]:
        raise RuntimeError("Not two genuine 7200-second consecutive intervals")
    if not any(r["s_learning"]["S_optimizer_steps"] for r in reports):
        raise RuntimeError("No real DDQN gradient update from completed stages")
    if rollout.runner.sim.assert_stage_openings()<0:
        raise RuntimeError("Invalid cross-period pending-stage mapping")
    if any(r["physical"]["training_updates"]<0 for r in reports):
        raise RuntimeError("Invalid update counters")
    summaries=[]
    for r in reports:
        summaries.append(dict(physical=r["physical"],stage_training=r["s_learning"],
                              settled_credits=r["settled_credits"]))
    out=dict(kind="P7_SPARSE_TWO_MACRO_REAL_EVENT_INTEGRATION",
             original_baseline="46676aa13c1702d09ba8d23ab5a6f89f88ebd87c",
             exact_physical=True,real_native_S_gradients=True,
             D_learning_updates=0,T_learning_updates=0,
             macro_periods=2,arrivals=len(a0)+len(a1),
             S_gradient_steps=rollout.training_updates,
             total_real_stage_completions=rollout.runner.sim.total_stages_observed,
             pending_stage_decisions=rollout.runner.sim.assert_stage_openings(),
             physical_work_conservation=rollout.runner.sim.verify(),
             reports=summaries)
    output.mkdir(parents=True,exist_ok=True)
    (output/"P7_SPARSE_SMOKE.json").write_text(json.dumps(out,indent=2,ensure_ascii=False)+"\n",
                                               encoding="utf-8")
    return out


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--seed",type=int,default=20261210)
    args=parser.parse_args()
    result=run(args.output,args.seed)
    print(json.dumps({k:result[k] for k in ("arrivals","S_gradient_steps",
          "total_real_stage_completions","D_learning_updates","T_learning_updates")},
          ensure_ascii=False))
