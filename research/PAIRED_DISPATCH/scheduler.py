"""Fitted action improvement from certified one-dispatch interventions in the live queues."""
from collections import Counter, deque
from contextlib import contextmanager
from copy import deepcopy
from hashlib import sha256
from types import CellType, FunctionType
from unittest.mock import patch

import numpy as np
import torch

from edge_d.world import stable_seed
from research.S_LEARNED.fit import pack, group_loss
from research.S_LEARNED.joint import BATCH, HISTORY_LIMIT, OutcomeScheduler
from research.S_LEARNED.ranker import FEATURE_NAMES

PROTOCOL = 'paired_live_dispatch_v1'
WINDOW = 24.
MIN_PAIRS = 8
MAX_PAIRED_BATCH = BATCH // 2
REFERENCE_COHORT_SIZE = 256


def clone_physics(sim):
    """Copy mutable physics once, sharing the fixed same-window scene and immutable completed requests."""
    memo = {id(v): v for v in (sim.env, sim.w, sim.c, sim.scheduler, sim.scheduler_observation)}
    memo.update((id(r), r) for r in sim.requests if r.finish is not None)
    # Completed historical native stage records are not an input to a dispatch.
    for name in ('transitions', 'local_transitions'):
        memo[id(getattr(sim, name))] = []
    branch = deepcopy(sim, memo)
    for old, new in zip(sim.resources, branch.resources, strict=True):
        for key, job in old.jobs.items():
            f = job.callback
            if not isinstance(f, FunctionType) or f.__closure__ is None:
                raise ValueError('Unknown live completion callback')
            cells = tuple(CellType(deepcopy(c.cell_contents, memo)) for c in f.__closure__)
            new.jobs[key].callback = FunctionType(f.__code__, f.__globals__, f.__name__, f.__defaults__, cells)
    branch.collect = False
    branch.dispatch_tags = None
    # The live main instance may have a caller-installed run wrapper.
    branch.__dict__.pop('run_until', None)
    return branch


def callback_key(sim, cb):
    args = []
    for label, cell in zip(cb.__code__.co_freevars, cb.__closure__, strict=True):
        value = cell.cell_contents
        if value is sim:
            token = 'sim'
        elif hasattr(value, 'arrival') and hasattr(value, 'id'):
            token = ('request', value.id)
        elif isinstance(value, (list, tuple, np.ndarray)):
            token = tuple(value)
        elif isinstance(value, (int, np.integer)):
            token = int(value)
        else:
            raise ValueError(f'Unsupported physical callback capture {label}: {type(value)}')
        args.append((label, token))
    return cb.__code__, tuple(args)


def live_key(sim, relevant):
    """Exact continuation state. Absolute bookkeeping counters and stale heap events have no physical effects."""
    resources = sim.resources
    indexes = {id(res): i for i, res in enumerate(resources)}
    work = []
    for i, res in enumerate(resources):
        if res.jobs:
            jobs = tuple((j.remaining, j.rate, j.stage_id, callback_key(sim, j.callback))
                         for j in res.jobs.values())
            work.append((i, res.last, jobs))
    events = []
    for when, _, kind, payload in sorted(sim.heap):
        if kind == 'arrival':
            events.append((when, kind, payload))
        elif kind == 'resource':
            res, generation = payload
            if generation == res.generation:
                events.append((when, kind, indexes[id(res)]))
        else:
            raise ValueError(f'Unrecognized future event {kind}')
    active = tuple((r.id, r.arrival, r.index, r.source, r.destination, r.ready,
                    r.first_ready, r.pending is not None)
                   for r in relevant if r.finish is None)
    if len(active) != sim.active_requests:
        raise ValueError('A live request is absent from the physical comparison')
    in_flight = tuple(getattr(sim, name).tobytes() for name in ('inflight_cpu','stage_inflight','inflight_forced')
                      if hasattr(sim, name))
    return (sim.now, sim.deployment.tobytes(), in_flight, active, work, events)


def due_cost(r, deadline, penalty):
    return (r.finish if r.finish <= deadline else deadline + penalty) - r.arrival.time


def raw_effect(main, branch, cohort_size, focal_id, env, start):
    """At certified recoupling, every common live request has an identical remaining future."""
    total = own = 0.
    affected = 0
    for a, b in zip(main, branch, strict=True):
        if (a.id, a.arrival) != (b.id, b.arrival):
            raise ValueError('Factual and alternative request identities differ')
        if (a.finish is None) != (b.finish is None):
            raise ValueError('Divergent unfinished request in certified pair')
        if a.finish == b.finish:
            continue
        cohort = int(a.arrival.time // WINDOW)
        deadline = (cohort + 1)*WINDOW + env.tail
        delta = (due_cost(b, deadline, env.failure_penalty)-due_cost(a, deadline, env.failure_penalty))
        value = env.cost['delay_weight'] * delta/cohort_size[cohort]
        total += value
        if delta != 0:
            affected += 1
        if a.id == focal_id:
            own = value
    return dict(alt_minus_reference_raw_reward=-total, focal_raw_reward_delta=-own,
                other_requests_raw_reward_delta=-(total-own), affected_requests=affected)


class PairedScheduler(OutcomeScheduler):
    def __init__(self, base):
        self.__dict__.update(base.__dict__)
        self.observe_dispatch = self.observe_cold_dispatch
        self.pairs = deque(maxlen=HISTORY_LIMIT)
        self.pair_rng = np.random.default_rng(stable_seed('paired-live-dispatch-fit', self.seed))
        self.pairs_measured = self.pair_updates = self.pair_draws = self.probes = 0
        self.used_pairs = set()

    @contextmanager
    def capture(self, sim, case_id, period):
        audit = dict(case=case_id, period=int(period), certified=False)
        if sim is None:
            if period != 1:
                raise ValueError('Missing continuing scheduler state')
            audit['reason'] = 'initial window without an existing simulator'
            yield audit
            return
        runner = sim.run_until
        attempted = False
        def during(end):
            nonlocal attempted
            if attempted:
                return runner(end)  # Native terminal drain.
            attempted = True
            self.probe(sim, runner, case_id, period, end, audit)
        with patch.object(sim, 'run_until', during):
            yield audit
        if not attempted:
            raise ValueError('Registered live window was never executed')

    def probe(self, sim, runner, case_id, period, end, audit):
        opening = sim.now
        if (not np.isclose(end-opening, WINDOW) or self.online.cold_temperature or
                getattr(sim, 'system_credit', False)):
            raise ValueError('Expected a full native window with the warmed deterministic scheduler')
        if getattr(sim,'structured_context',False) or getattr(sim,'reservation_context',False):
            raise ValueError('Unregistered dispatch observation schema')
        self.probes += 1
        rng = np.random.default_rng(stable_seed('paired-live-dispatch-opening', case_id, int(period)))
        probe_time = opening + float(rng.uniform(1.,9.))
        runner(probe_time)
        n_before = len(sim.requests)
        carry = [r.id for r in sim.requests if r.finish is None]
        alternative = clone_physics(sim)
        if (live_key(sim, [sim.requests[i] for i in carry]) !=
                live_key(alternative, [alternative.requests[i] for i in carry])):
            raise ValueError('Counterfactual opening differs from real queue')
        counts = Counter(int(r.arrival.time//WINDOW) for r in sim.requests)
        counts.update(int(event[3].time//WINDOW) for event in sim.heap if event[2]=='arrival')
        n_window = counts[int(opening//WINDOW)]
        observe, reference = sim.scheduler_observation, sim.scheduler
        focal = {}
        selected = {}
        seen = {'main':False, 'alt':False}

        def adapter(which):
            def observe_state(physical, request, obs, mask):
                selected[which] = (request.id, request.index, physical.now)
                return observe(physical, request, obs, mask)
            return observe_state

        def alt_action(obs, mask):
            legal = np.flatnonzero(mask)
            x = obs[:,24:24+len(FEATURE_NAMES)]
            cost = self.online.costs(x[legal])
            ordered = legal[np.argsort(cost, kind='stable')]
            best = int(ordered[0])
            if focal or len(legal)<2:
                return best
            # Both the runner-up and all non-greedy legal actions have positive collection probability.
            near = rng.random()<.5
            other = int(ordered[1] if near else rng.choice(ordered[1:]))
            focal.update(key=selected['alt'], base=best, alternative=other, kind='runner_up' if near else 'uniform',
                         x=x[[best,other]].copy(), digest=sha256(obs.tobytes()+mask.tobytes()).hexdigest(),
                         legal_count=len(legal), alternative_rank=int(np.flatnonzero(ordered==other)[0]+1))
            seen['alt'] = True
            return other

        def real_action(obs, mask):
            action = reference(obs, mask)
            if focal and selected['main']==focal['key']:
                if (seen['main'] or action!=focal['base'] or
                        sha256(obs.tobytes()+mask.tobytes()).hexdigest()!=focal['digest']):
                    raise ValueError('Intervention was not matched to the factual dispatch')
                seen['main'] = True
            return action

        alternative.scheduler, alternative.scheduler_observation = alt_action, adapter('alt')
        extra_actions = alternative.decisions
        with patch.object(sim,'scheduler',real_action), patch.object(sim,'scheduler_observation',adapter('main')):
            for cutoff in sorted({min(end, probe_time+h) for h in (2.,4.,8.,12.,24.)}):
                alternative.run_until(cutoff)
                runner(cutoff)
                if not focal:
                    continue
                if not seen['main']:
                    raise ValueError('Factual focal point not observed')
                m = [sim.requests[i] for i in carry] + sim.requests[n_before:]
                a = [alternative.requests[i] for i in carry] + alternative.requests[n_before:]
                if live_key(sim,m)==live_key(alternative,a):
                    effects = raw_effect(m,a,counts,focal['key'][0],sim.env,opening)
                    scale = REFERENCE_COHORT_SIZE/sim.env.cost['delay_weight']
                    # fit.pack multiplies seconds by ten, as it did during the common native prefix.
                    target_seconds = -effects['alt_minus_reference_raw_reward']*scale
                    if not np.isfinite(target_seconds):
                        raise ValueError('Invalid certified dispatch difference')
                    self.pairs_measured += 1
                    self.pairs.append((self.pairs_measured,(focal['x'],np.array([0.,target_seconds],np.float32))))
                    audit.update(certified=True, coupling='exact_live_state', both_empty=sim.active_requests==0,
                                 native_to_total_seconds=scale, pair_id=self.pairs_measured,
                                 observed_gap_seconds=target_seconds, **effects)
                    break
        if focal:
            audit.update(request=focal['key'][0], stage=focal['key'][1], event_time=focal['key'][2],
                         reference=focal['base'], alternative=focal['alternative'], choice=focal['kind'],
                         legal_actions=focal['legal_count'], alternative_rank=focal['alternative_rank'],
                         matched_features_sha256=focal['digest'])
        if not audit['certified']:
            audit['reason'] = 'no eligible dispatch' if not focal else 'no exact coupling by window end'
        audit.update(active_at_fork=len(carry), native_window_requests=n_window, physical_extra_seconds=cutoff-probe_time,
                     branch_dispatches=alternative.decisions-extra_actions, calibration='fixed_256_request_unit')
        if sim.now < end:
            runner(end)

    @torch.enable_grad()
    def update_from_interventions(self):
        if len(self.pairs)<MIN_PAIRS:
            return dict(**super().update_from_interventions(),paired_samples=0.,paired_registered=float(self.pairs_measured))
        size = min(MAX_PAIRED_BATCH,len(self.pairs)//2)
        chosen = [self.pairs[i] for i in self.pair_rng.integers(len(self.pairs),size=size)]
        labels = [self.history[i] for i in self.rng.integers(len(self.history),size=BATCH-size)]
        labels.extend(pair for _,pair in chosen)
        x,y,mask=pack(labels)
        loss=group_loss(self.online(x),y,mask)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(self.online.parameters(),5.,error_if_nonfinite=True)
        self.optimizer.step()
        self.online.freeze()
        self.target.load_state_dict(self.online.state_dict())
        self.updates+=1
        self.pair_updates+=1
        self.pair_draws+=size
        self.used_pairs.update(i for i,_ in chosen)
        self.update_temperature()
        return dict(s_loss=float(loss.detach()),s_grad_norm=float(grad),paired_samples=float(size),
                    paired_registered=float(self.pairs_measured))

    def state_dict(self, *, include_history=True):
        out=super().state_dict(include_history=include_history)
        out.update(paired_dispatch=PROTOCOL, pairs=list(self.pairs) if include_history else [],
                   pair_rng=deepcopy(self.pair_rng.bit_generator.state), used_pairs=sorted(self.used_pairs),
                   pairs_measured=self.pairs_measured,pair_updates=self.pair_updates,pair_draws=self.pair_draws,probes=self.probes)
        return out

    def load_state_dict(self,state):
        if state.get('paired_dispatch')!=PROTOCOL:
            raise ValueError('Unrecognized paired live scheduler')
        super().load_state_dict(state)
        self.pairs=deque(state['pairs'],maxlen=HISTORY_LIMIT)
        self.used_pairs=set(state['used_pairs'])
        self.pair_rng.bit_generator.state=deepcopy(state['pair_rng'])
        for name in ('pairs_measured','pair_updates','pair_draws','probes'):
            setattr(self,name,state[name])


def install(learner):
    if isinstance(learner.s,PairedScheduler):
        return learner.s
    if not isinstance(learner.s,OutcomeScheduler) or not learner.s.cold_start:
        raise ValueError('Requires the registered native cold-start prefix')
    learner.s=PairedScheduler(learner.s)
    return learner.s
