"""Check execution, factual reward accounting, support and memory on a frozen prefix.

Example (from project root):
  python -m research.FACTUAL_DST.check_s --checkpoint /path/to/64.pt --output /tmp/check-s
The optional --periods 168 tests the native terminal drain on a complete fixed-layout T case.
"""
import argparse
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from dataclasses import replace
import json
import math
import sys

import numpy as np
import torch

from edge_d.world import stable_seed
from edge_joint import matched_service as native
from edge_joint.paired_native import episode
from research.D_LEARNED.evaluate import restored
from research.FACTUAL_DST.scheduler import EventLedger, REPLAY_SIZE, install
from research.S_LEARNED.joint import BATCH
from research.S_LEARNED.ranker import FEATURE_NAMES
from scripts import exp088_run as timing
from scripts.exp115_train import make_case
from scripts.prepare_joint_inputs import prepare
from scripts.train_paired_joint import configure


def synthetic():
    env = SimpleNamespace(tail=8., failure_penalty=30., cost={'delay_weight': 2.})
    ledger, replay = EventLedger('hand-computed'), []
    inputs, rows = [], []
    state = np.array([[0.], [1.]], np.float32)
    mask = np.ones(2, bool)
    for period in range(1, 169):
        start = (period-1)*24.
        requests = []
        if period in (2, 7, 168):
            # Distinct requests A/B. B arrives before the closing boundary and
            # its penalty will mature at the original cohort's deadline.
            requests = [SimpleNamespace(arrival=SimpleNamespace(time=start+1), finish=start+4),
                        SimpleNamespace(arrival=SimpleNamespace(time=start+23), finish=None)]
            ledger.record(start+1., state, mask, 0)
            ledger.record(start+4., state, mask, 1)
        elif period in (3, 8):
            # An action at the precise preceding deadline cannot have caused the penalty.
            ledger.record(start+8., state, mask, 0)
        ledger.period = period
        raw = -1. if not requests else -1.-2.*(3.+(9.+30.))/2
        row = dict(period=period, requests=len(requests), start=start, end=start+24.,
                   score_deadline=start+32., switch_cost=.25, holding_cost=.75,
                   terminated=period == 168, reward_raw=raw)
        inputs.append((row, requests))
        if period >= 2:
            rows.append(ledger.settle(*inputs[period-2], env, replay))
        if period == 168:
            rows.append(ledger.settle(row, requests, env, replay))
    assert len(replay) == 8 and sum(t[-1] for t in replay) == 1 and replay[-1][-1]
    assert not ledger.events and rows[-1]['open_reward'] == 0
    # 2 initial fees + A's latency at exactly the second dispatch time.
    assert replay[0][3] == -5.
    # B's penalty fires at exactly the third dispatch time and belongs to its predecessor.
    assert replay[1][3] == -40.
    assert math.isclose(sum(t[3] for t in replay), sum(row['reward_raw'] for row, _ in inputs))
    return dict(windows=len(rows), dispatches=len(replay), terminal_count=1,
                native_raw=rows[-1]['cumulative_raw'], emitted_raw=rows[-1]['emitted_reward'])


class Coverage:
    """Compare the action actually executed to that same version's current greedy choice."""
    def __init__(self):
        self.total = self.choice = self.non_greedy = self.host_mask = 0
        self.rates = set()

    def instrument(self, scheduler, native_scheduler, rng, epsilon=0.):
        run = native_scheduler(rng, epsilon)
        self.rates.add(float(epsilon))
        def select(obs, mask):
            action = run(obs, mask)
            if not mask[action]:
                raise AssertionError('Illegal selected action')
            self.total += 1
            self.host_mask |= 1 << int(action)
            legal = np.flatnonzero(mask)
            if len(legal) > 1:
                self.choice += 1
                x = obs[legal, 24:24+len(FEATURE_NAMES)]
                noise = obs[legal, -1] if scheduler.online.cold_temperature else None
                greedy = legal[np.argmin(scheduler.online.sampled_costs(x, noise))]
                self.non_greedy += int(action != greedy)
            return action
        return select

    def report(self):
        return dict(dispatches=self.total, multi_host_dispatches=self.choice,
                    non_greedy=self.non_greedy, distinct_selected_hosts=self.host_mask.bit_count(),
                    min_epsilon=min(self.rates), max_epsilon=max(self.rates))


def ring_bytes(replay):
    arrays = {id(a): a for x,m,_,_,nx,nm,_ in replay for a in (x,m,nx,nm)}
    return dict(entries=len(replay), capacity=replay.maxlen, unique_array_bytes=sum(a.nbytes for a in arrays.values()),
                arrays_own_all_data=all(a.flags.owndata for a in arrays.values()),
                unique_arrays=len(arrays))


def sampling_coverage(path):
    """Replay the factual sampler's dedicated RNG from its logged optimizers and admission clock."""
    seed = int(path.parent.name)
    draws = np.random.default_rng(stable_seed('factual-dispatch-replay', seed))
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    sampled = set()
    previous = first_batch_clock = first_evicted = 0
    for row in rows:
        steps = row['s_td'] - previous
        previous = row['s_td']
        if not steps:
            continue
        size = min(REPLAY_SIZE, row['s_events'])
        oldest = row['s_events'] - size
        if not sampled:
            first_batch_clock, first_evicted = row['s_events'], oldest
        sampled.update((oldest + draws.integers(size, size=(steps, BATCH))).ravel().tolist())
    return dict(seed=seed, last_logged_gs=rows[-1]['gs'], registered_events=rows[-1]['s_events'],
                first_update_registered_events=first_batch_clock, evicted_before_first_update=first_evicted,
                td_steps=previous, optimizer_draws=previous*BATCH, unique_factual_loss_events=len(sampled),
                unique_fraction=len(sampled)/rows[-1]['s_events'] if rows[-1]['s_events'] else None)


def run(checkpoint, root, periods):
    prepare()
    configure(root)
    report = dict(synthetic=synthetic(), checked_checkpoint=str(checkpoint), physical_windows=periods)
    learner, _ = restored(checkpoint)
    native_ranker = learner.s.online
    scheduler = install(learner)
    case = make_case(20261113, 'T', 0, h=168)
    spec = native.read('runs/results/EXP112/protocol.json')['candidate']
    env = native.world(case, spec)
    model = (replace(learner.cfg, freeze_ds=True), learner.d, scheduler, learner.gate)
    ctx, sim, previous = timing.context(), None, None
    receipts = []
    backlog_max = 0
    coverage = Coverage()
    observe = partial(coverage.instrument, scheduler, scheduler.scheduler)
    with patch.object(scheduler, 'scheduler', observe):
        for p in range(1, periods+1):
            opening = timing.observation(env, sim, ctx, p, case, model)
            with scheduler.capture(case['id'], p):
                sim, row, cohort = timing.step(env, sim, ctx, p, case, model, opening, p==1, finalize=p==168)
            if previous:
                timing.settle(env, *previous)
                receipts.append(scheduler.settle(case['id'], *previous, env))
            previous = (row, cohort)
            if p == 168:
                receipts.append(scheduler.settle(case['id'], row, cohort, env))
            if scheduler.stream:
                backlog_max = max(backlog_max, len(scheduler.stream.events))
    assert coverage.total > 0 and coverage.choice > 0 and coverage.non_greedy == 0
    assert receipts and all(math.isclose(r['raw'], r['event_reward'], abs_tol=1e-8) for r in receipts)
    if periods == 168:
        assert scheduler.stream is None and receipts[-1]['open_reward'] == 0
        assert scheduler.fact_events == coverage.total
    assert len(scheduler.td_replay) <= REPLAY_SIZE
    report.update(real_T=coverage.report(), settled_windows=len(receipts), events=scheduler.fact_events,
                  final_open_reward=receipts[-1]['open_reward'],
                  max_per_window_error=max(abs(r['raw']-r['event_reward']) for r in receipts),
                  max_pending_dispatches_after_settlement=backlog_max,
                  replay=ring_bytes(scheduler.td_replay))
    if scheduler.stream:
        report['truncation'] = scheduler.discard_open_stream(case['id'])

    # Frozen rank order and bitwise costs agree at installation with the actual visited states.
    test = list(scheduler.td_replay)[::max(1,len(scheduler.td_replay)//64)]
    for x, m, *_ in test:
        assert np.array_equal(native_ranker.costs(x[m]), scheduler.online.costs(x[m]))
    before = [p.detach().clone() for p in scheduler.td_parameters]
    target_before = {k: p.clone() for k, p in scheduler.target.state_dict().items()}
    assert scheduler.updates % 8 == 0
    losses = [scheduler.update_from_interventions() for _ in range(5)]
    assert all(a['factual_td'] == 1 for a in losses)
    drift = sum((a-b).detach().square().sum() for a,b in zip(scheduler.td_parameters,before)).sqrt().item()
    assert drift > 0 and all(torch.equal(v, target_before[k]) for k,v in scheduler.target.state_dict().items())
    donor, _ = restored(checkpoint)
    new = install(donor)
    new.load_state_dict(scheduler.state_dict(include_history=False))
    assert learner.hashes() == donor.hashes()
    with torch.no_grad():
        for x,m,*_ in test:
            q = scheduler.online.q(torch.from_numpy(x[None]), torch.from_numpy(m[None]))[0].numpy()
            assert np.allclose(q[m]-q[m][0],
                               -float(scheduler.online.cost_to_reward)*(scheduler.online.costs(x[m])-scheduler.online.costs(x[m])[0]),
                               rtol=1e-4, atol=1e-6)
            assert np.array_equal(new.online.costs(x[m]), scheduler.online.costs(x[m]))
    report.update(warm_cost_equivalent_states=len(test), inference_restore_equal=True, td_steps=5, td_parameter_l2=drift)

    # A real separate native D/S training episode and its ordinary optimizer budget.
    # The prefix's frozen snapshot omits label history; collect_window refills it.
    ds = Coverage()
    base_facts, updates = scheduler.fact_events, scheduler.updates
    instrument_ds = partial(ds.instrument, scheduler, scheduler.scheduler)
    with patch.object(scheduler, 'scheduler', instrument_ds):
        ds_case = make_case(20261113, 'DS', learner.episodes, h=8)
        dr = episode(learner, ds_case, spec)
    assert scheduler.fact_events == base_facts and ds.non_greedy > 0 and min(ds.rates) > 0
    assert scheduler.updates - updates == learner.cfg.s_updates_per_gs*8
    report['independent_DS'] = dict(case=ds_case['id'], **ds.report(), added_factual_dispatches=scheduler.fact_events-base_facts,
                                    optimizer_steps=scheduler.updates-updates, periods=len(dr['rows']),
                                    td_steps=scheduler.td_steps-5, intervention_steps=scheduler.aux_steps,
                                    legacy_fifo_size=len(learner.sreplay), legacy_fifo_capacity=learner.sreplay.capacity)
    assert report['independent_DS']['td_steps'] == 48 and report['independent_DS']['intervention_steps'] == 16
    legacy = learner.sreplay
    legacy_arrays = {id(a): a for t in legacy.data for a in (t.obs,t.mask,t.next_obs,t.next_mask)}
    report['independent_DS']['legacy_unique_array_bytes'] = sum(a.nbytes for a in legacy_arrays.values())
    if sys.platform.startswith('linux'):
        import resource
        report['process_peak_rss_KiB'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    root.mkdir(parents=True, exist_ok=True)
    (root/'check_s.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--updates', type=Path, nargs='+', help='Per-seed updates.jsonl for replay coverage reconstruction')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--periods', type=int, default=4)
    args = parser.parse_args()
    if not 2 <= args.periods <= 168:
        parser.error('--periods must be in [2,168]')
    if args.checkpoint:
        print(json.dumps(run(args.checkpoint.resolve(), args.output.resolve(), args.periods), indent=2))
    if args.updates:
        coverage = [sampling_coverage(path.resolve()) for path in args.updates]
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output/'s_coverage.json').write_text(json.dumps(coverage, indent=2)+'\n')
        print(json.dumps(coverage, indent=2))
    if not (args.updates or args.checkpoint):
        parser.error('Provide at least one of --checkpoint or --updates')
