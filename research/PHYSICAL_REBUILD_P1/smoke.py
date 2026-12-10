"""P1 production-engine smoke: 2 real 7200s macros, delayed rewards, resume.

CAUTION: The arrival tape is SPARSE synthetic evidence for physical correctness.
It is NOT an estimate of 7200s at the original 20 requests/s population.
No RL optimizer or 24s FAST sampling is used.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import json
import numpy as np
from edge_d.world import make_world
from edge_d._engine.edge_rl.model import Arrival
from edge_joint.physical_rebuild.cancellable import CancellablePeriodSimulator
from edge_joint.physical_rebuild.macro_reference import FullPhysicalMacroRunner, arrival_tape_digest
from research.PHYSICAL_REBUILD_P0.smoke import pick, make_legal_layout


def make_input_tapes(seed, env):
    rng0=np.random.default_rng(seed+100)
    rng1=np.random.default_rng(seed+101)
    # The two 24-s bursts and one boundary arrival are EXACTLY the external
    # demand supplied to this synthetic full-reference test, not a substitute
    # for real full 2h traffic.
    a0=env.w.arrivals(0.,24.,rng0)
    a1=env.w.arrivals(7200.,7224.,rng1)
    a0 += [Arrival(7199.99,900001,0,0)]
    return a0,a1


def physical_signature(sim):
    return [(q.arrival.time,q.arrival.user,q.arrival.access,q.arrival.service,
             q.lifecycle_status,q.finish,q.timed_out_at,q.index,
             q.discarded_work)
            for q in sim.requests]


def equivalent_physical_requests(*sims):
    series=[physical_signature(s) for s in sims]
    assert len(set(map(len,series)))==1
    maximum=0.0
    for entries in zip(*series):
        before=entries[0]
        for candidate in entries[1:]:
            assert before[:4]==candidate[:4]  # identical realized arrival identity
            assert before[4]==candidate[4] and before[7]==candidate[7]
            for j in (5,6,8):
                a,b=before[j],candidate[j]
                assert (a is None)==(b is None)
                if a is not None:
                    delta=abs(a-b)
                    maximum=max(maximum,delta)
                    assert delta < 1e-9
    return maximum


def run(seed):
    env=make_world(seed,0,'holdout')
    control_env=make_world(seed,0,'holdout')
    layout=make_legal_layout(env)
    target=make_legal_layout(env,first_host=1)
    ttl=.5
    sim=CancellablePeriodSimulator(env,layout,pick,1,0,False,request_timeout_seconds=ttl)
    control=CancellablePeriodSimulator(control_env,layout,pick,1,0,False,request_timeout_seconds=ttl)
    for e in (sim,control):
        e.add_background('persistent-cpu-work','cpu',0,work=1e5)
    runner=FullPhysicalMacroRunner(sim,scheduler_identity='fixed-P1-smoke-S',
                                    environment_identity=f'world-seed-{seed}')
    a0,a1=make_input_tapes(seed,env)
    first=runner.step_macro(a0,tape_complete=True,decision_identity='D0/T0-KEEP',
                            expected_tape_sha256=arrival_tape_digest(a0))
    control.add_arrivals(sorted(a0,key=lambda a:(a.time,a.user,a.access,a.service)))
    control.run_until(7200.)
    assert first['reward_pending_periods']==[0]
    assert first['released_rewards']==[]
    cp=runner.checkpoint(external_fingerprint=f'P1-synthetic-seed-{seed}')
    env_restored=make_world(seed,0,'holdout')
    resume=FullPhysicalMacroRunner.from_checkpoint(
        cp,env_restored,pick,external_fingerprint=f'P1-synthetic-seed-{seed}',
        scheduler_identity='fixed-P1-smoke-S',environment_identity=f'world-seed-{seed}')
    second=runner.step_macro(a1,tape_complete=True,action='REDEPLOY',candidate=target,
                             decision_identity='D1/T1-REDEPLOY')
    after_resume=resume.step_macro(a1,tape_complete=True,action='REDEPLOY',candidate=target,
                                   decision_identity='D1/T1-REDEPLOY')
    control_env.w.t=7200.
    control.redeploy(target)
    control.add_arrivals(sorted(a1,key=lambda a:(a.time,a.user,a.access,a.service)))
    control.run_until(14400.)
    maximum_deviation=equivalent_physical_requests(control,runner.sim,resume.sim)
    assert second['released_rewards']==after_resume['released_rewards']
    assert [x['period'] for x in second['released_rewards']]==[0,1]
    assert second['released_rewards'][0]['delayed_release']
    assert second['released_rewards'][1]['switch_cost']>0
    assert control.verify()[0]<1e-6
    assert runner.sim.verify()[0]<1e-6
    return dict(kind='REAL_28_STAGE_P1_TWO_MACRO_REFERENCE_SPARSE_TAPE',
                reference_source='46676aa13c1702d09ba8d23ab5a6f89f88ebd87c',
                seed=seed,topology=dict(nodes=env.N,links=len(env.c.links),stages=env.K,
                                        services=len(env.c.services)),
                physical_seconds=14400.,input_requests=len(a0)+len(a1),
                request_outcome_match_with_tolerance_1e_minus_9=True,
                maximum_request_numeric_deviation=maximum_deviation,
                checkpoint_resume_match_with_tolerance_1e_minus_9=True,
                macro0_pending_at_7200=first['reward_pending_periods'],
                macro0_macro1_rewards=second['released_rewards'],
                physical_conservation_error=runner.sim.verify()[0],
                resource_capacity_error=runner.sim.verify()[1],
                fast_sampling_used=False,training_gs=0)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seeds',nargs='+',type=int,default=[20261210,20261211])
    args=p.parse_args()
    result={'study':'P1_macro_time_delayed_reward','results':[run(seed) for seed in args.seeds]}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps({'seeds':args.seeds,'totals':sum(x['input_requests'] for x in result['results']),
                      'all_within_tolerance':all(x['checkpoint_resume_match_with_tolerance_1e_minus_9'] for x in result['results'])}))

if __name__=='__main__':main()
