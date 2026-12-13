"""Joint training on a continuous physical trajectory.

S updates once per GS. T uses a 32-GS warmup and an eight-GS interval.
D credit starts after initial deployment. Updates never end a physical GS early.
"""
from __future__ import annotations

import argparse
import csv
from copy import deepcopy
import json
import os
from pathlib import Path
import random
import time

try:
    import resource
except ImportError:
    resource = None

import numpy as np
import torch

from agents.deployment.policy import decode_scores_original
from agents.scheduling.policy import StrictS, SWithoutPrior
from agents.timing.policy import StrictP8
from simulation.demand import H, create_demand
from simulation.environment import Runner, NATIVE_LIBRARY_PATH
from simulation.native.paths import RESULTS
from simulation.reward import legal, holding_cost, switch_cost, system_reward
from simulation.native.inputs import TRAINING
from simulation.topology import placement_features, timing_observation, STAGE_SERVICE, WORK

from .checkpoint import code_identity, save_cp, load_cp, write_run_identity

ENGINEERING_COLUMNS = (
    'gs', 'arrival_mode', 'advance_chunk_seconds', 'physical_s', 'arrivals',
    'active_users', 'pending_credits', 'active_requests', 'S_updates',
    'D_updates', 'T_updates', 'heap_size', 'ring_capacity',
    'queued_arrival_records', 'events', 'stale_events', 'rss_max_kib',
    'conservation_error', 'capacity_error',
)
REWARD_COLUMNS = (
    'gs', 'action', 'reward_raw', 'e2e_penalized_ms', 'arrived', 'completed',
    'timed_out', 'replicas', 'reward_source',
)


def settled_record(period, deployment, cohort):
    """Compute one factual arrival cohort using the original arithmetic order.

    ``deployment`` is the layout pair saved at that cohort's arrival period,
    not the latest layout when its last request finishes. Pending cohorts must
    remain in the caller's open-period map and must not reach this function.
    """
    score = system_reward(
        cohort['mean_penalized_s'],
        holding_cost(deployment['layout']),
        switch_cost(deployment['old'], deployment['layout']),
    )
    return dict(
        gs=period,
        reward_raw=score,
        e2e_penalized_ms=cohort['mean_penalized_s'] * 1000,
        arrived=cohort['arrived'],
        completed=cohort['completed'],
        timed_out=cohort['timed_out'],
        action=deployment['action'],
        replicas=int(deployment['layout'].sum()),
        reward_source='FULL_PHYSICAL_ARRIVAL_PERIOD',
    )


def settle_period(period, deployment, cohort, learner, history):
    """Admit factual credit before recording it, as in the original driver."""
    row = settled_record(period, deployment, cohort)
    learner.settle(period, deployment['action'], row['reward_raw'])
    history.append(row)


def write_engineering(folder, seed, history):
    """One physical chronology row per GS; never a Reward or agent input."""
    path = Path(folder) / f'seed{seed}_engineering.csv'
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, ENGINEERING_COLUMNS)
        writer.writeheader()
        writer.writerows(history)


def write_reward_history(folder, seed, history, steps):
    """Keep original chronological ordering and final exactly-once check."""
    history.sort(key=lambda row: row['gs'])
    if [row['gs'] for row in history] != list(range(steps)):
        raise RuntimeError('Missing/duplicate original GS credit')
    path = Path(folder) / f'seed{seed}_raw.csv'
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, REWARD_COLUMNS)
        writer.writeheader()
        writer.writerows(history)


def original_p6_s_epsilon(p):
    """Original P6/P7 S exploration schedule: 0.25 -> 0.05 in 5040 GS."""
    return max(.05, .25 - .20 * min(1., int(p) / 5040.))


def create_rows(demand, rng, p, cursor, arrival_mode=TRAINING['arrival_mode']):
    if arrival_mode == 'source-thinning':
        generated = demand.arrivals(p * H, (p + 1) * H, rng)
    elif arrival_mode == 'poisson-batched':
        generated = demand.arrivals_batched_exact_law(p * H, (p + 1) * H, rng)
    else:
        raise ValueError('Unknown registered arrival mode')
    return [
        dict(arrival=r.time, id=cursor + i, user=r.user, access=r.access, service=r.service)
        for i, r in enumerate(generated)
    ]


def training(
    seed, steps, out, mode=TRAINING['mode'], *, stop_after=None, resume=None, demand_seed=None,
    checkpoint_interval=TRAINING['checkpoint_every'], traffic_scale=TRAINING['traffic_scale'],
    arrival_mode=TRAINING['arrival_mode'], advance_chunk_seconds=TRAINING['advance_chunk_seconds'],
):
    torch.set_num_threads(1)
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    demand_seed = seed if demand_seed is None else demand_seed
    use_prior = mode != 'evolving' or TRAINING['evolving_resource_q_prior']
    if mode == 'evolving' and arrival_mode != 'source-thinning':
        raise ValueError('Constant-rate batching is invalid for evolving demand')
    if steps < 1 or (mode != 'evolving' and steps > 336):
        raise ValueError('Continuous engineering acceptance supports 1..336 GS')
    if stop_after is not None and not 0 < stop_after <= steps:
        raise ValueError('Bad stop-after GS')
    if (
        not isinstance(advance_chunk_seconds, int) or advance_chunk_seconds < 0
        or (advance_chunk_seconds and 7200 % advance_chunk_seconds)
    ):
        raise ValueError('Physical chunk must be zero or a positive integer divisor of 7200')
    start = time.perf_counter()

    if resume:
        st, r = load_cp(resume, seed, steps, mode, arrival_mode, advance_chunk_seconds)
        p0 = st['next_period']
        s = st['s']
        if isinstance(s,SWithoutPrior) != (not use_prior):
            raise ValueError('Changed scheduling prior on resume')
        d = st['d']
        dem = st['demand']
        if dem.plan.seed != demand_seed:
            raise ValueError('Changed demand seed on resume')
        rng = np.random.default_rng()
        rng.bit_generator.state = st['traffic_rng']
        if st['demand'].rate_scale != traffic_scale:
            raise RuntimeError('Changed diagnostic traffic scale on resume')
        if st['arrival_mode'] != arrival_mode:
            raise RuntimeError('Changed arrival law on resume')
        if st['advance_chunk_seconds'] != advance_chunk_seconds:
            raise RuntimeError('Changed exact advance partition on resume')
        required_horizon = max(182, steps + 14)
        if st['demand'].plan.horizon != required_horizon:
            raise RuntimeError('Changed continuous UserPlan horizon on resume')
        layout = st['layout']
        open_periods = st['open_periods']
        history = st['history']
        engine_history = st['engine_history']
        cursor = st['cursor']
        initial = st['initial']
        initial_s = st['initial_s']
        initial_d = st['initial_d']
        previous = st['previous']
        anchor = st['anchor']
        changed = st['changed']
        executed = st['executed']
    else:
        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed)
        dem = create_demand(demand_seed, mode, traffic_scale, steps)
        plan = dem.plan
        rng = np.random.default_rng(demand_seed + 9202)
        s = StrictS(seed) if use_prior else SWithoutPrior(seed)
        d = StrictP8(seed)
        with torch.no_grad():
            init_mean = d.d(placement_features(np.zeros((28, 32), bool), dem))
            initial = decode_scores_original(init_mean.numpy())
        initial_s = deepcopy(s.online.state_dict())
        initial_d = deepcopy(d.d.state_dict())
        assert legal(initial)
        r = Runner('A')
        r.set_layout(initial)
        r.set_native_s24(
            s.online, epsilon=original_p6_s_epsilon(0), seed=seed + 711,
            resource_q_prior=use_prior,
        )
        layout = initial.copy()
        open_periods = {}
        history = []
        engine_history = []
        cursor = 0
        p0 = 0
        previous = None
        anchor = None
        changed = executed = 1
        np.save(out / f'seed{seed}_initial_layout.npy', initial)
        (out / f'seed{seed}_userplan.json').write_text(
            json.dumps(dict(
                identity=plan.identity, seed=plan.seed, mode=plan.mode,
                first=None if mode == 'evolving' else plan.audit(1),
                preview=[] if mode == 'evolving' else [
                    plan.audit(i) for i in range(1, min(14, plan.horizon) + 1)],
            ), indent=2) + '\n'
        )

    write_run_identity(out, seed, steps, mode, traffic_scale, arrival_mode,
                       advance_chunk_seconds, checkpoint_interval, demand_seed=demand_seed)
    end = steps if stop_after is None else min(steps, stop_after)
    if p0 > end or (p0 == end and p0 != steps):
        raise ValueError('Resume/stop window empty')
    # A crash after the final physical-GS checkpoint but before the 1.5s
    # deadline tail must still permit safe, lossless finalization on resume.
    for p in range(p0, end):
        if dem.period != p + 1:
            raise RuntimeError('Demand/physical macro clocks diverged')
        node = dem.node_demand(p * H, (p + 1) * H)
        old = layout.copy()

        # Propose first, then let T decide which layout enters the real physics.
        if p == 0:
            candidate = layout.copy()
            action = 'BOOTSTRAP'
        else:
            candidate = d.propose(placement_features(layout, dem), p)
            obs = timing_observation(
                r, layout, candidate, dem, previous, anchor, changed, executed,
            )
            decision = d.decide(obs, p)
            action = 'REDEPLOY' if decision else 'KEEP'
            d.observe_decision(p, action, obs, candidate, layout)
            if action == 'REDEPLOY':
                executed = p + 1
                if not np.array_equal(candidate, layout):
                    layout = candidate.copy()
                    r.set_layout(layout)
                    changed = p + 1
                    anchor = node.copy()
        if p == 0:
            anchor = node.copy()
        previous = node.copy()
        open_periods[p] = dict(action=action, old=old, layout=layout.copy())
        r.set_stage_work_rates(node.sum(0)[STAGE_SERVICE] * WORK)
        r.set_training_clock(s.version, p)
        entries = create_rows(dem, rng, p, cursor, arrival_mode)
        active_count = dem.active_count if mode == 'evolving' else len(dem.plan.active[p])
        cursor += len(entries)
        r.arrivals(entries)

        # No representative window: this covers all 7200 seconds exactly.  A
        # segmented advance is physically associative, keeps the SAME C++
        # event queue, and enables bounded-duration progress/diagnostics.
        chunk = advance_chunk_seconds or 7200
        for part_end in range(chunk, 7201, chunk):
            at = p * H + part_end
            stamp = time.perf_counter()
            r.advance(at)
            if os.environ.get('PROFILE_NATIVE_CHUNKS') == '1':
                print(
                    'PHYSICAL_CHUNK', seed, p, part_end // chunk - 1,
                    'wall', round(time.perf_counter() - stamp, 4),
                    'active', r.active(), 'stats', r.statistics(), flush=True,
                )
        ver = r.verify()
        if ver['code'] != 0:
            raise RuntimeError(f'Physical conservation GS {p}: {ver}')

        s.advance_macro(r, p)
        r.set_native_s24(
            s.online, epsilon=original_p6_s_epsilon(p + 1), seed=0,
            resource_q_prior=use_prior,
        )
        # Only completed earlier arrival cohorts can supply factual credit.
        settled = []
        for j in sorted(open_periods):
            if j >= p:
                continue
            q = r.macro(j)
            if q is None or q['pending']:
                continue
            record = open_periods.pop(j)
            settle_period(j, record, q, d, history)
            settled.append(j)
        d.finish_period(p)

        # Engineering observability only. These receipts NEVER enter Reward or
        # any agent observation; they are collected after the real GS step.
        metrics = r.statistics()
        memory = r.memory_receipt()
        rss_max = (
            int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            if resource is not None else -1
        )
        engine_history.append(dict(
            gs=p, arrival_mode=arrival_mode, advance_chunk_seconds=advance_chunk_seconds,
            physical_s=r.time, arrivals=len(entries),
            active_users=active_count, pending_credits=len(open_periods),
            active_requests=r.active(), S_updates=s.updates, D_updates=d.d_updates,
            T_updates=d.t_updates, heap_size=memory['event_heap_size'],
            ring_capacity=memory['ring_capacity'],
            queued_arrival_records=memory['queued_arrival_records'],
            events=metrics['events'], stale_events=metrics['stale'], rss_max_kib=rss_max,
            conservation_error=ver['conservation_error'],
            capacity_error=ver['capacity_error'],
        ))
        if p + 1 < steps:
            dem.advance()
        if (p + 1) % checkpoint_interval == 0 or p + 1 == end:
            st = dict(
                s=s, d=d, demand=dem, arrival_mode=arrival_mode,
                advance_chunk_seconds=advance_chunk_seconds,
                traffic_rng=rng.bit_generator.state,
                layout=layout, initial=initial, initial_s=initial_s, initial_d=initial_d,
                open_periods=open_periods, history=history,
                engine_history=engine_history, cursor=cursor,
                previous=previous, anchor=anchor, changed=changed, executed=executed,
            )
            checkpoint = save_cp(out, seed, p + 1, steps, mode, st, r)
        print(
            'GS', seed, p, 'users', active_count, 'requests', len(entries),
            'settled', settled, 'S', s.updates, 'D', d.d_updates, 'T', d.t_updates,
            'KEEP', d.keep_count, 'REDEPLOY', d.redeploy_count,
            'pending', len(open_periods),
            'elapsed_s', round(time.perf_counter() - start, 2), flush=True,
        )

    write_engineering(out, seed, engine_history)
    if end < steps:
        result = dict(
            status='PAUSED', seed=seed, gs=end, checkpoint=str(checkpoint),
            physical_seconds=r.time, elapsed=time.perf_counter() - start,
        )
        (out / f'seed{seed}_status.json').write_text(json.dumps(result, indent=2) + '\n')
        r.close()
        return result

    # Add genuine next-period arrivals during last old-request deadline tail.
    dem.advance()
    # Evolving demand exposes only the just-completed cohort during the tail.
    next_demand = dem.node_demand(steps * H, (steps + 1) * H)
    r.set_stage_work_rates(next_demand.sum(0)[STAGE_SERVICE] * WORK)
    tail = (
        dem.arrivals(steps * H, steps * H + 1.50001, rng)
        if arrival_mode == 'source-thinning'
        else dem.arrivals_batched_exact_law(steps * H, steps * H + 1.50001, rng)
    )
    r.arrivals([
        dict(arrival=q.time, id=cursor + i, user=q.user, access=q.access, service=q.service)
        for i, q in enumerate(tail)
    ])
    r.advance(steps * H + 1.50001)
    for j, record in sorted(open_periods.items()):
        q = r.macro(j)
        if q is None or q['pending']:
            raise RuntimeError('Unsettled arrival-owned original Reward')
        settle_period(j, record, q, d, history)
    # This is not a GS update or fake T terminal: simply allow factual last
    # scores to be admitted. A true T horizon terminal exists only at 168 GS.
    d._admit_t(steps - 1)
    final_verify = r.verify()
    if final_verify['code'] != 0:
        raise RuntimeError(f'Final deadline-tail physics invalid: {final_verify}')
    final_physical_seconds = r.time
    r.close()

    write_reward_history(out, seed, history, steps)
    torch.save(dict(
        early_S=initial_s, late_S=deepcopy(s.online.state_dict()),
        early_D=initial_d, late_D=deepcopy(d.d.state_dict()),
        early_layout=initial, late_layout=layout,
        resource_q_prior=use_prior, demand_mode=mode,
    ), out / f'seed{seed}_evaluation.pt')
    np.save(out / f'seed{seed}_final_layout.npy', layout)
    result = dict(
        status='DONE', seed=seed, gs=steps, traffic_scale=traffic_scale,
        arrival_mode=arrival_mode, advance_chunk_seconds=advance_chunk_seconds,
        model='P7/P8_source_timing_native' if use_prior else 'S24_DDQN_without_resource_prior',
        demand_seed=demand_seed, demand_mode=mode, resource_q_prior=use_prior,
        userplan_identity=dem.plan.identity, plan_periods=dem.plan.horizon,
        requests=sum(x['arrived'] for x in history),
        timeouts=sum(x['timed_out'] for x in history),
        final_physical_seconds=final_physical_seconds, final_physics_verify=final_verify,
        peak_event_heap=max((x['heap_size'] for x in engine_history), default=0),
        peak_active_requests=max((x['active_requests'] for x in engine_history), default=0),
        peak_rss_kib=max((x['rss_max_kib'] for x in engine_history), default=-1),
        S_steps=s.updates, D_steps=d.d_updates, T_steps=d.t_updates,
        D_executions=d.redeploy_count, T_keep=d.keep_count,
        raw_rewards=[x['reward_raw'] for x in history],
        e2e_ms=[x['e2e_penalized_ms'] for x in history],
        runtime_s=time.perf_counter() - start,
        note='Engineering integration only; not convergence or optimized physics',
    )
    (out / f'seed{seed}_summary.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', nargs='+', type=int, default=TRAINING['seeds'])
    parser.add_argument('--demand-seed', type=int, help='Shared exogenous stream across model seeds')
    parser.add_argument('--steps', type=int, default=TRAINING['steps'])
    parser.add_argument(
        '--mode', choices=['evolving', 'variable', 'stable', 'grow', 'decline'], default=TRAINING['mode'],
    )
    parser.add_argument('--output', type=Path, default=RESULTS / 'NATIVE7200' / 'trial')
    parser.add_argument('--stop-after', type=int)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--checkpoint-every', type=int, default=TRAINING['checkpoint_every'])
    parser.add_argument(
        '--advance-chunk-seconds', type=int, default=TRAINING['advance_chunk_seconds'],
        help='Exact continuous 7200-second physical execution partition; 0 uses one native call',
    )
    parser.add_argument(
        '--arrival-mode', choices=['source-thinning', 'poisson-batched'],
        default=TRAINING['arrival_mode'],
        help='Source path or registered exactly-in-law constant-rate Poisson acceleration (not same RNG trace)',
    )
    parser.add_argument(
        '--traffic-scale', type=float, default=TRAINING['traffic_scale'],
        help='Engineering diagnostics only; 1.0 preserves configured source rates',
    )
    args = parser.parse_args()
    if args.resume and len(args.seeds) != 1:
        parser.error('--resume needs exactly one seed')
    result = []
    for seed in args.seeds:
        result.append(training(
            seed, args.steps, args.output, args.mode,
            stop_after=args.stop_after, resume=args.resume, demand_seed=args.demand_seed,
            checkpoint_interval=args.checkpoint_every, traffic_scale=args.traffic_scale,
            arrival_mode=args.arrival_mode, advance_chunk_seconds=args.advance_chunk_seconds,
        ))
    (args.output / 'run_summary.json').write_text(json.dumps(result, indent=2) + '\n')
    print('SUMMARY', json.dumps([
        {k: r.get(k) for k in ('seed', 'gs', 'status', 'S_steps', 'D_steps', 'T_steps', 'timeouts')}
        for r in result
    ]), flush=True)


if __name__ == '__main__':
    main()
