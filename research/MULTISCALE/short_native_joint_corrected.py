"""Correct EXP112/114-backed original D/S optimizer smoke (T held frozen).

IMPORTANT: This does NOT implement a three-agent continuous 7200s trainer and
must never be substituted for the 74-feature T joint convergence experiment.
Run from *complete* historical checkout, after preparing frozen inputs.
"""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import numpy as np
import torch


def digest(parameters):
    h=hashlib.sha256()
    for p in parameters:h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def metrics(rows):
    p=[x for row in rows for x in row.get('penalized_delays',[])]
    c=[x for row in rows for x in row.get('completed_delays',[])]
    return dict(requests=len(p),completed=len(c),censored=len(p)-len(c),
                penalized_e2e_ms=(float(np.mean(p))*1000 if p else None),
                completed_e2e_ms=(float(np.mean(c))*1000 if c else None),
                penalized_p99_ms=(float(np.quantile(p,.99))*1000 if p else None),
                mean_raw_reward=float(np.mean([r['reward_raw'] for r in rows])))


def run(seed, candidate, *, episodes=2):
    from edge_joint import adaptive_training as at
    from edge_joint import matched_service as native
    from edge_joint.paired_native import episode as ds_episode
    from research.D_LEARNED.policy import install
    from research.S_LEARNED.joint import enable_outcome
    from scripts.exp115_train import make_case
    learner=native.Learners(seed)
    install(learner)
    enable_outcome(learner,cold_start=True,cold_sampling='resident-count')
    initial=learner.counts()
    d0=digest(learner.d.parameters())
    s0=digest(learner.s.online.parameters())
    t0=digest(learner.t.online.parameters())

    def freeze_eval(tag):
        case=make_case(seed,'validation',0,8)
        env=native.world(case,candidate)
        cfg=replace(learner.cfg,periods=8,freeze_ds=True)
        before=learner.s.actions
        try:
            with torch.no_grad():
                rows,_,_=at.episode(cfg,env,learner.d,learner.s,learner.gate,
                     case['scene'],case['split'],0,
                     control=at.RolloutControl(environment_seed=case['population'],
                          decoder_seed=case['decoder'],sample_d=False,epsilon=0.),
                     simulator_factory=native.c.r.ForkableMeasuredSimulator)
        finally:
            learner.s.actions=before
        return dict(tag=tag,**metrics(rows))

    frozen=[freeze_eval('initial')]
    episodes_result=[]
    for i in range(episodes):
        case=make_case(seed,'DS',i,8)
        r=ds_episode(learner,case,candidate)
        episodes_result.append(dict(physical_episode=i+1,metrics=r['metrics'],
                                    changes=r['changes'],rows=[dict(gs=8*i+j+1,
                                        reward_raw=row['reward_raw'],
                                        e2e_penalized=row['e2e_penalized'],
                                        censored=len(row['censored_requests']),
                                        action=row['action']) for j,row in enumerate(r['rows'])]))
    frozen.append(freeze_eval('last'))
    counts=learner.counts()
    assert counts['D'] > initial['D'] and counts['S'] > initial['S']
    assert counts['T'] == initial['T'] and digest(learner.t.online.parameters()) == t0
    return dict(seed=seed,actual_environment='EXP112 lifecycle + EXP114 resources',
                real_original_D_updates=counts['D']-initial['D'],
                real_original_S_updates=counts['S']-initial['S'],
                actual_T_updates=counts['T']-initial['T'],
                D_weights_changed=digest(learner.d.parameters()) != d0,
                S_weights_changed=digest(learner.s.online.parameters()) != s0,
                T_weights_changed=False,
                frozen=frozen,independent_eight_gs_episodes=episodes_result,
                accepted_as_three_agent_training=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seeds',type=int,nargs='+',default=[20261113,20261117])
    p.add_argument('--episodes',type=int,default=2)
    a=p.parse_args()
    if a.episodes<=0:p.error('Require positive number of episodes')
    from scripts.prepare_joint_inputs import prepare
    from scripts.train_paired_joint import configure
    from edge_joint import matched_service as native
    prepare()
    # Exactly once: train_paired_joint.configure changes a global native root
    # and Torch interop threading; seeds are sequential in this small smoke.
    configure(a.output.parent/'native_private')
    candidate=native.read('runs/results/EXP112/protocol.json')['candidate']
    result=dict(kind='D/S REAL original optimizer smoke; native 74-feature T frozen',
                seeds=[run(seed,candidate,episodes=a.episodes) for seed in a.seeds],
                original_7200_second_consecutive_training=False,
                joint_DST_accepted=False)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(json.dumps({z['seed']:dict(D=z['real_original_D_updates'],
                 S=z['real_original_S_updates'],T=z['actual_T_updates'],
                 frozen=z['frozen']) for z in result['seeds']},indent=2))

if __name__=='__main__':main()
