"""Cross the original, untrained D and S initializations on the first physical business window."""
import argparse
from contextlib import ExitStack
from dataclasses import replace
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from edge_joint import adaptive_training as training, matched_service as native
from research.D_LEARNED.policy import install
from research.S_LEARNED.joint import enable_outcome
from research.S_LEARNED.ranker import build_policy, FEATURE_NAMES
from scripts.exp088_run import ForkableMeasuredSimulator
from scripts.exp115_train import make_case
from scripts.prepare_joint_inputs import prepare
from scripts.train_paired_joint import configure, DEMAND_SEED


SEEDS = (20261113, 20261117)
QUEUE_COLUMNS = {'cpu-blind': (2, 3, 5), 'link-blind': (4, 6)}
BASE_COLUMNS = 24


def run_arm(dseed, sseed, mode, case, candidate, output):
    env = native.world(case, candidate)
    actor, scheduler = native.Learners(dseed), native.Learners(sseed)
    install(actor)
    enable_outcome(scheduler)
    s = scheduler.s
    s0 = {k: v.detach().clone() for k, v in s.online.state_dict().items()}
    trace, state, closing = [], {}, {}

    # The sampler and calendars are the native cold training ones. The deadline
    # accounting after 24 s is a common empty-arrival tail, not the next training window.
    cfg = replace(actor.cfg, periods=1, freeze_ds=True)
    epsilon = 1. if mode == "uniform" else .25
    def observe(sim, request, obs, mask):
        state.update(sim=sim, request=request)
        return type(s).observe_dispatch(sim, request, obs, mask)

    schedule = s.scheduler
    shadow = np.random.default_rng(0)
    def audit_scheduler(rng, epsilon):
        select = schedule(rng, epsilon)
        def dispatch(obs, mask):
            sim = state['sim']
            if sim.now >= 24.:
                value = obs
                if mode in QUEUE_COLUMNS:
                    value = obs.copy()
                    value[:, [BASE_COLUMNS + k for k in QUEUE_COLUMNS[mode]]] = 0.
                return select(value, mask)
            x = obs[:, BASE_COLUMNS:]
            legal = np.flatnonzero(mask)
            shadow.bit_generator.state = rng.bit_generator.state
            explores = bool(shadow.random() < epsilon)
            value = obs
            if mode in QUEUE_COLUMNS:
                value = obs.copy()
                value[:, [BASE_COLUMNS + k for k in QUEUE_COLUMNS[mode]]] = 0.
            chosen = select(value, mask)
            request = state['request']
            stage = sim.c.services[request.arrival.service][request.index]
            q = x[:, 2] / 10.
            trace.append((sim.now, stage, chosen, explores, q[chosen], np.median(q[legal]),
                          len(legal), int((q[legal] < q[chosen]-1e-6).sum())))
            return chosen
        return dispatch

    def boundary(e, sim, period, phase):
        if phase == 'end':
            for key, resources in [('cpu', sim.cpu), ('wired', sim.wired), ('wireless', sim.wireless)]:
                closing[key] = dict(pending=[float(v.outstanding()) for v in resources],
                                    capacity=[float(v.capacity) for v in resources],
                                    jobs=[len(v.jobs) for v in resources],
                                    received_work=[float(v.submitted) for v in resources])
            closing['inflight_work'] = sim.inflight_cpu.tolist()

    control = training.RolloutControl(environment_seed=case['population'], decoder_seed=case['decoder'],
                                      sample_d=True, epsilon=epsilon)
    with torch.no_grad(), ExitStack() as watched:
        watched.enter_context(patch.object(s, 'scheduler', audit_scheduler))
        watched.enter_context(patch.object(s, 'observe_dispatch', observe))
        rows, _, _ = training.episode(cfg, env, actor.d, s, actor.gate, case['scene'], case['split'], 1,
             control=control, boundary=boundary, simulator_factory=ForkableMeasuredSimulator)
    assert all(torch.equal(v, s.online.state_dict()[k]) for k,v in s0.items())
    assert s.updates == 0
    row = rows[0]
    dispatched = np.asarray(trace)
    hosts = dispatched[:,2].astype(int)
    counts = np.bincount(hosts, minlength=env.N)
    cpu_pending = np.asarray(closing['cpu']['pending'])/np.asarray(closing['cpu']['capacity'])
    p = counts/counts.sum()
    greedy = dispatched[dispatched[:,3] == 0]
    resource_rows = [(k, int(sum(r['jobs']))) for k, r in closing.items() if k != 'inflight_work']
    policy_records = dict(
        requests=row['requests'], completed=row['completed'], censored_common_tail=row['censored'],
        mean_penalized_ms_common_tail=1000*row['e2e_penalized'], p99_ms_common_tail=1000*row['p99'],
        reward_common_tail=row['reward_raw'], end_backlog=row['backlog_out'], **{k+'_jobs': v for k,v in resource_rows},
        max_cpu_pending_s=float(cpu_pending.max()), max_cpu_queue_host=int(cpu_pending.argmax()),
        max_cpu_queue_count=max(closing['cpu']['jobs']), legal_decisions=len(trace),
        top_host=int(counts.argmax()), top_host_share=float(p.max()), host_hhi=float(np.square(p).sum()),
        replica_count=int(sum(row['active_replicas'])), mean_legal=float(dispatched[:,6].mean()),
        chosen_cpu_pending_ms=float(1000*dispatched[:,4].mean()), alternative_median_cpu_pending_ms=float(1000*dispatched[:,5].mean()),
        # Zero ties have no strictly lower waiting host. Good queues remain physically meaningful.
        greedy_fraction_with_lower_queue_available=float((greedy[:,7]>0).mean()) if len(greedy) else None,
        greedy_mean_fraction_legal_with_lower_queue=float(np.mean(greedy[:,7]/(greedy[:,6]-1).clip(1))) if len(greedy) else None,
        total_dispatches_by_host=counts.tolist(), end_resources=closing)
    result=dict(dseed=dseed,sseed=sseed,mode=mode,epsilon=epsilon,case=case['id'],matrix=row['active_matrix'],
                exogenous_sha256=row['trace_sha256'], action=row['action'], **policy_records)
    name=f'D{dseed}_S{sseed}_{mode}'
    (output/(name+'.json')).write_text(json.dumps(result,indent=2))
    np.savez_compressed(output/(name+'.npz'), dispatches=dispatched,
        columns=['time','stage','host','explored','chosen_cpu_pending_s','median_legal_cpu_pending_s','legal','n_lower_queue'])
    return result


def score_components():
    records = []
    for seed in SEEDS:
        model = build_policy(seed)
        linear = model.linear.weight[0].detach().numpy()
        # tanh stays in [-1,+1], so two nodes' nonlinear scores differ by at most 2 ||output||_1.
        spread_bound = 2. * model.output.weight[0].detach().abs().sum().item()
        records.append(dict(seed=seed, linear_scores=dict(zip(FEATURE_NAMES, map(float, linear), strict=True)),
                            max_nonlinear_score_gap=spread_bound))
    return records


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    args=cli.parse_args()
    prepare()
    root=args.output.resolve()
    root.mkdir(parents=True,exist_ok=False)
    configure(root)
    candidate=native.read('runs/results/EXP112/protocol.json')['candidate']
    case=make_case(DEMAND_SEED,'DS',0,8)
    (root/'initial_score_coefficients.json').write_text(json.dumps(score_components(), indent=2))
    records=[]
    for d in SEEDS:
        for s in SEEDS:
            for mode in (('original','uniform','cpu-blind','link-blind') if s==SEEDS[0] else ('original',)):
                row=run_arm(d,s,mode,case,candidate,root)
                records.append(row)
                print(d,s,mode,row['requests'],row['end_backlog'],row['censored_common_tail'],
                      round(row['mean_penalized_ms_common_tail'],1),round(row['top_host_share'],3),
                      row['cpu_jobs'],row['wired_jobs'],flush=True)
    if (len({r['exogenous_sha256'] for r in records}) != 1 or
            any(len({r['matrix'] for r in records if r['dseed']==d}) != 1 for d in SEEDS)):
        raise RuntimeError('Matched traffic or deployment was not preserved')
    (root/'summary.json').write_text(json.dumps([{k:v for k,v in row.items() if k not in
            ('matrix','total_dispatches_by_host','end_resources')} for row in records],indent=2))


if __name__=='__main__':
    main()
