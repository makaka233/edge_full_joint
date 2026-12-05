"""Controlled BUILD-only experiments with independent final evaluation."""
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import time

import numpy as np
import torch
from torch import nn

from edge_d.physical import commit_warm
from edge_d.placement import Placement, PlacementPolicy, PeriodicPlacementPolicy, decode, paired_loss
from edge_d.training import _emit
from edge_d.world import CONFIG_DIR, LoadAwareHeuristic, cpu_lower_bound, make_world, stable_seed
from edge_s.agent import SchedulingAgent, SReplay


def settled_holding_credit(rows, gamma, delay_weight, tail):
    """Shift cohort delay to its physical release while preserving discounted Reward."""
    if not rows or not 0 < gamma <= 1:
        raise ValueError('A complete world and a positive discount are required')
    costs = []; delays = []
    for i, row in enumerate(rows):
        n = row['requests']
        penalties = row['penalized_delays']
        if (len(penalties) != n or len(row['completed_delays']) + row['censored'] != n
                or row['score_deadline'] != row['end'] + tail
                or (i and not row['start'] < rows[i-1]['score_deadline'] <= row['end'])):
            raise ValueError('Unsettled or inconsistent original request cohort')
        mean = float(np.mean(penalties)) if n else 0.
        if not np.isclose(mean, row['e2e_penalized'] or 0., rtol=0., atol=1e-10):
            raise ValueError('Original delay numerator and denominator do not reconcile')
        costs.append(row['holding_cost'] + row['switch_cost'])
        delays.append(delay_weight * mean)
        if not np.isclose(row['reward_raw'], -costs[-1]-delays[-1], rtol=0., atol=1e-10):
            raise ValueError('Original reward components do not reconcile')
    released = -np.asarray(costs, dtype=np.float64)
    released[1:] -= np.asarray(delays[:-1]) / gamma
    released[-1] -= delays[-1]
    discounts = gamma ** np.arange(len(rows))
    raw = np.asarray([r['reward_raw'] for r in rows])
    if not np.isfinite(released).all() or not np.isclose(raw @ discounts, released @ discounts, rtol=1e-12, atol=1e-9):
        raise ValueError('Physical credit must preserve the discounted original objective')
    returns = np.cumsum((released * discounts)[::-1])[::-1] / discounts
    return released, returns


class HoldingLearner:
    """EXP120: a random D and value baseline, with an immutable EXP115 S scheduler."""

    def __init__(self, seed, source_checkpoint, source_sha256):
        from edge_joint import adaptive_training as adaptive, runtime as core
        from edge_joint.lifecycle_learning import PlannedPlacementPolicy
        from edge_joint.matched_service import key

        self.seed = seed
        self.cfg = core.settings(seed)
        if core.sha(source_checkpoint) != source_sha256:
            raise ValueError('Frozen Agent-S source checkpoint SHA256 mismatch')
        source = torch.load(source_checkpoint, map_location='cpu', weights_only=False)
        saved = source['state']
        if source['seed'] != 20261113 or saved['arm'] != 'multi' or saved['s']['updates'] <= 0:
            raise ValueError('Expected mature multistage EXP115 seed20261113 Agent-S')
        self.source_sha256 = source_sha256
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(key(seed, 'D'))
            self.d = PlannedPlacementPolicy()
            self.s = SchedulingAgent(source['seed'], resource_q_prior=self.cfg.s_resource_q_prior)
            torch.manual_seed(stable_seed('EXP019', seed, 'macro-initial'))
            self.baseline = adaptive.Gate()
        self.s.load_state_dict(saved['s'])
        self.s.actions = int(saved['s_actions'])
        self.s.online.eval().requires_grad_(False)
        self.s.target.eval().requires_grad_(False)
        self.baseline.hidden.requires_grad_(False)
        self.baseline.policy.requires_grad_(False)
        self.dopt = torch.optim.Adam(self.d.parameters(), lr=self.cfg.d_lr)
        self.gopt = torch.optim.Adam(self.baseline.value.parameters(), lr=.001)
        self.offset = None
        self.training_gs = self.d_updates = self.d_samples = 0
        self._frozen_s = core.digest(self.s.state_dict())
        if any(self.hashes()[name] != saved['hashes'][name] for name in ('S_online', 'S_target')):
            raise ValueError('Agent-S tensors differ from the verified checkpoint')

    def hashes(self):
        from edge_joint import runtime as core
        return dict(**core.hashes(self.d, self.s), baseline=core.weights_digest(self.baseline.state_dict()))

    def counts(self):
        return dict(D=self.d_updates, S=0, T=0, baseline=self.d_updates,
                    training_gs=self.training_gs, d_samples=self.d_samples)

    def state(self):
        return dict(format='EXP120.D.v1', seed=self.seed, s_source_sha256=self.source_sha256,
                    d=self.d.state_dict(), baseline_state=self.baseline.state_dict(),
                    dopt=self.dopt.state_dict(), gopt=self.gopt.state_dict(), offset=self.offset,
                    hashes=self.hashes(), **self.counts())

    def restore(self, state):
        if (state['format'], state['seed'], state['s_source_sha256']) != ('EXP120.D.v1', self.seed, self.source_sha256):
            raise ValueError('Incompatible EXP120 learner checkpoint')
        self.d.load_state_dict(state['d'])
        self.baseline.load_state_dict(state['baseline_state'])
        self.dopt.load_state_dict(state['dopt'])
        self.gopt.load_state_dict(state['gopt'])
        self.offset = None if state['offset'] is None else state['offset'].clone()
        self.d_updates = state['D']
        self.training_gs = state['training_gs']
        self.d_samples = state['d_samples']
        if self.hashes() != state['hashes'] or state['S'] != 0 or state['T'] != 0:
            raise ValueError('EXP120 learner checkpoint failed integrity verification')

    def rollout(self, case, candidate, lengths, *, train=False, charge=None, stop_after=None):
        from edge_joint import adaptive_training as adaptive, runtime as core
        from edge_joint.timing_physics import ForkableMeasuredSimulator

        lengths = tuple(lengths)
        horizon = case['slots']
        starts = adaptive.holding_starts(lengths, horizon)
        if train and (case['split'] != 'train' or stop_after is not None):
            raise ValueError('D gradients require a fully settled training world')
        if stop_after is not None and not 1 < stop_after < horizon:
            raise ValueError('Evaluation prefix must settle at least one cohort without reaching the world end')
        periods = horizon if stop_after is None else stop_after
        terminal = stop_after is None
        cfg = replace(self.cfg, periods=periods, macro_mode='redeploy', freeze_s=True,
                      freeze_ds=not train, d_diagnostics=False)
        world = core.world(case, candidate)
        if not 0 < world.tail < cfg.period_seconds:
            raise ValueError('EXP120 expects the original within-next-window settlement deadline')
        expected_release = world.tail if terminal else 0
        started = time.perf_counter(); boundary_start = 0.; events_before = 0
        sim = None

        def boundary(env, current, period, phase):
            nonlocal sim, boundary_start, events_before
            terminal_window = terminal and period == periods
            if phase == 'start':
                boundary_start = time.perf_counter()
                events_before = current.events if current is not None else 0
                if charge is not None:
                    charge(period, True, expected_release if terminal_window else 0)
            else:
                sim = current
                if charge is not None and not terminal_window:
                    charge(period, False, 0, events=sim.events-events_before, seconds=time.perf_counter()-boundary_start)

        before = self.hashes(); s_actions = self.s.actions
        index = self.d_updates + 1
        control = adaptive.RolloutControl(environment_seed=case['population'], decoder_seed=case['decoder'],
                                           sample_d=train, epsilon=0., holding_lengths=lengths)
        try:
            with torch.set_grad_enabled(train):
                rows, credit, transitions = adaptive.episode(
                    cfg, world, self.d, self.s, self.baseline, case['scene'], case['split'], index,
                    control=control, simulator_factory=ForkableMeasuredSimulator, boundary=boundary,
                    profile=True, finalize=terminal)
            if sim is None or sim.now != periods*cfg.period_seconds + expected_release or transitions:
                raise AssertionError('Holding world reset, lost its final settlement, or collected S experience')
            if charge is not None and terminal:
                charge(periods, False, expected_release, events=sim.events-events_before, seconds=time.perf_counter()-boundary_start)
            work_error = core.verify_work(rows)
            self._record_segments(rows, credit, starts, train)
            physical_identity = core.fp([r['arriving_users'] for r in rows])
            scored = rows if terminal else rows[:-1]
            ledger = self._cohort_ledger(scored, sim, cfg.period_seconds)
            metrics = core.statistics(scored, ledger, sum(r['finish'] is None for r in ledger))
            if not np.isfinite(metrics['period_mean']):
                metrics['period_mean'] = None
            metrics['holding_intervals']['actual_changes_per_day'] = 12 * metrics['changes'] / len(scored)
            if not all(np.isfinite(r['reward_raw']) for r in scored):
                raise ValueError('Nonfinite physical result in EXP120')
            changes = self._update(cfg, scored, credit, starts, world, index) if train else {}
        finally:
            self.s.actions = s_actions
            if core.digest(self.s.state_dict()) != self._frozen_s:
                raise AssertionError('Frozen Agent-S network, target, optimizer, or version changed')
        after = self.hashes()
        if not train and after != before:
            raise AssertionError('Frozen evaluation modified model weights')
        return dict(case=case, rows=scored, ledger=ledger, metrics=metrics, changes=changes,
                    updates=dict(D=int(train), S=0, T=0), counts=self.counts(), train=train,
                    request_identity=core.fp([r['arriving_users'] for r in scored]), physical_request_identity=physical_identity,
                    before=before, after=after, s_source_sha256=self.source_sha256, holding_lengths=list(lengths),
                    physical_gs=periods, tail_seconds=expected_release, true_terminal=terminal,
                    max_work_conservation_error=work_error, seconds=time.perf_counter()-started)

    @staticmethod
    def _record_segments(rows, credit, starts, train):
        active_start = 1
        for row, (gate_logp, d_logp, _) in zip(rows, credit, strict=True):
            p = row['period']
            is_start = p in starts
            if is_start:
                active_start = p
                if row['action'] not in ('BOOTSTRAP', 'REDEPLOY') or row['proposed_matrix'] != row['active_matrix']:
                    raise AssertionError('Scheduled candidate was not installed')
            elif row['action'] != 'KEEP' or row['proposed_matrix'] is not None or row['switch_cost'] != 0. or row['active_matrix'] != row['old_matrix']:
                raise AssertionError('Holding window changed its deployment')
            if gate_logp is not None or (d_logp is not None) != (train and is_start):
                raise AssertionError('External holds must only log a D action at segment starts')
            row.update(holding_segment_start=active_start, holding_segment_length=starts[active_start],
                       d_sample=bool(d_logp is not None), timing_source='registered_hold_schedule')

    @staticmethod
    def _cohort_ledger(rows, sim, period_seconds):
        ledger = []
        for row in rows:
            row.update(penalized_delay_sum=float(sum(row['penalized_delays'])), true_completed=0, true_completed_sum=0.,
                       cpu_pending=sum(r['work_pending'] for r in row['cpu']),
                       wired_pending=sum(r['work_pending'] for r in row['wired']))
        for task in sim.requests:
            arrival = task.arrival
            period = int(arrival.time // period_seconds)
            if period >= len(rows):
                continue
            ledger.append(dict(id=task.id, user=int(arrival.user), service=int(arrival.service), access=int(arrival.access),
                               arrival=arrival.time, finish=task.finish))
            if task.finish is not None:
                rows[period]['true_completed'] += 1
                rows[period]['true_completed_sum'] += task.finish-arrival.time
        if len(ledger) != sum(r['requests'] for r in rows):
            raise AssertionError('Physical requests did not reconcile with their original cohorts')
        return ledger

    def _update(self, cfg, rows, credit, starts, world, index):
        from edge_joint import adaptive_training as adaptive

        released, returns = settled_holding_credit(rows, cfg.gamma, world.cost['delay_weight'], world.tail)
        targets = torch.tensor(returns, dtype=torch.float32)
        if self.offset is None:
            self.offset = torch.zeros_like(targets)
        residual = torch.tensor([float(value.detach()) for _, _, value in credit])
        for i, (row, reward) in enumerate(zip(rows, released, strict=True)):
            row['released_reward'] = float(reward)
            segment = starts.get(i+1)
            if segment is not None:
                local = float(released[i:i+segment] @ (cfg.gamma ** np.arange(segment)))
                row['d_credit'] = dict(held_discounted=local, continuation_discounted=float(returns[i]-local),
                                       full_return=float(returns[i]), value=float(residual[i]),
                                       discount_from_world_start=float(cfg.gamma ** i))
        result = adaptive.update(cfg, self.d, self.s, self.dopt, (), self.baseline, self.gopt,
                                 rows, credit, (), index, self.d_updates, d_credit_offset=self.offset,
                                 return_targets=targets)
        for row in rows:
            if not row['d_sample']:
                row.pop('d_credit', None)
        if result['d_samples'] != len(starts) or not np.isfinite(result['d_gradient']) or result['d_change'] <= 0.:
            raise AssertionError('D gradient or realized update did not reconcile with actual samples')
        result.update(baseline_mae=float((targets-residual).abs().mean()),
                      d_gradient_after_clip=float(torch.linalg.vector_norm(torch.cat([
                          p.grad.detach().reshape(-1) for p in self.d.parameters() if p.grad is not None]))))
        self.training_gs += len(rows)
        self.d_samples += result['d_samples']
        self.d_updates += 1
        return result


def segment_credit_target(released, gamma, next_value, terminal=False):
    """A causal semi-Markov target; its discount counts real physical windows."""
    rewards = np.asarray(released, dtype=np.float64)
    if (rewards.ndim != 1 or not len(rewards) or not np.isfinite(rewards).all()
            or not 0 < gamma <= 1 or not np.isfinite(next_value)):
        raise ValueError('Finite realized rewards and a valid physical discount are required')
    held = float(rewards @ (gamma ** np.arange(len(rewards))))
    continuation = 0. if terminal else float(gamma ** len(rewards) * next_value)
    return dict(held_discounted=held, bootstrap=continuation, target=held+continuation,
                duration=len(rewards), terminal=bool(terminal))


class SegmentHoldingLearner(HoldingLearner):
    """EXP121 matched MC / segment-TD D learning on the original continuous engine.

    Both arms use this same queue-aware critic and the same actor. A segment-TD
    update precedes the next sample, so no stored policy graph crosses an actor
    update. KEEP never generates an actor sample. The physical engine remains
    frozen; the caller samples the Gaussian and trains outside its no-grad step.
    """

    critic_inputs = 12 + 32 + 104 + 28*32 + 4

    def __init__(self, seed, source_checkpoint, source_sha256, mode='segment_td'):
        if mode not in ('mc', 'segment_td'):
            raise ValueError('EXP121 learning mode must be mc or segment_td')
        self.mode = mode
        super().__init__(seed, source_checkpoint, source_sha256)
        self.baseline.requires_grad_(False)  # Original engine compatibility only.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(stable_seed('EXP121', seed, 'holding-critic'))
            self.critic = nn.Sequential(nn.Linear(self.critic_inputs, 64), nn.Tanh(),
                                        nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))
        self.copt = torch.optim.Adam(self.critic.parameters(), lr=.001)
        self.critic_updates = self.worlds = 0

    def hashes(self):
        from edge_joint import runtime as core
        result = super().hashes()
        if hasattr(self, 'critic'):
            result['critic'] = core.weights_digest(self.critic.state_dict())
        return result

    def counts(self):
        return dict(D=self.d_updates, S=0, T=0, baseline=getattr(self, 'critic_updates', 0),
                    training_gs=self.training_gs, d_samples=self.d_samples)

    def state(self):
        return dict(format='EXP121.D.v1', seed=self.seed, mode=self.mode,
                    s_source_sha256=self.source_sha256, d=self.d.state_dict(),
                    baseline_state=self.baseline.state_dict(), critic=self.critic.state_dict(),
                    dopt=self.dopt.state_dict(), copt=self.copt.state_dict(), worlds=self.worlds,
                    hashes=self.hashes(), **self.counts())

    def restore(self, state):
        if (state['format'], state['seed'], state['s_source_sha256'], state['mode']) != (
                'EXP121.D.v1', self.seed, self.source_sha256, self.mode):
            raise ValueError('Incompatible EXP121 learner checkpoint')
        self.d.load_state_dict(state['d'])
        self.baseline.load_state_dict(state['baseline_state'])
        self.critic.load_state_dict(state['critic'])
        self.dopt.load_state_dict(state['dopt'])
        self.copt.load_state_dict(state['copt'])
        self.d_updates, self.critic_updates = state['D'], state['baseline']
        self.training_gs, self.d_samples, self.worlds = state['training_gs'], state['d_samples'], state['worlds']
        if self.hashes() != state['hashes'] or state['S'] != 0 or state['T'] != 0:
            raise ValueError('EXP121 learner checkpoint failed integrity verification')

    @staticmethod
    def critic_state(env, sim, demand, previous, period, horizon, unpaid):
        """Current observations only; completed delays are read at the boundary."""
        from edge_joint.adaptive_training import macro_state

        if sim is not None:
            if sim.now != period*24.:
                raise ValueError('A bootstrap observation must be at an ordinary physical boundary')
            env.old = sim.deployment.copy()
            cpu = np.asarray([r.outstanding()/r.capacity for r in sim.cpu])
            wired = np.asarray([r.outstanding()/r.capacity for r in sim.wired])
            complete = [r for r in unpaid if r.finish is not None and r.finish <= sim.now]
            unfinished = [r for r in unpaid if r.finish is None or r.finish > sim.now]
            pending = np.array([len(unpaid), len(unfinished),
                                sum(r.finish-r.arrival.time for r in complete),
                                sum(sim.now-r.arrival.time for r in unfinished)], dtype=float)
        else:
            if unpaid or period:
                raise ValueError('A missing simulator is only valid at the empty initial state')
            cpu, wired, pending = np.zeros(32), np.zeros(104), np.zeros(4)
        macro = macro_state(env, sim, demand, previous, period, horizon)
        x = torch.cat((macro, torch.as_tensor(np.log1p(cpu), dtype=torch.float32),
                       torch.as_tensor(np.log1p(wired), dtype=torch.float32),
                       torch.as_tensor(env.old.reshape(-1), dtype=torch.float32),
                       torch.as_tensor(np.log1p(pending), dtype=torch.float32)))
        if x.shape != (SegmentHoldingLearner.critic_inputs,) or not torch.isfinite(x).all() or np.any(pending < 0):
            raise ValueError('Nonfinite or malformed causal critic observation')
        return x, dict(total=int(pending[0]), unfinished=int(pending[1]),
                       completed_delay_sum=float(pending[2]), unfinished_age_sum=float(pending[3]))

    def _apply_update(self, samples, targets, horizon, gs):
        """Consume each sampled graph once, before any subsequent policy sample."""
        from edge_joint import runtime as core
        from edge_joint.inventory_joint import parameters

        targets = torch.as_tensor(targets, dtype=torch.float32).detach()
        if (not samples or targets.shape != (len(samples),) or not torch.isfinite(targets).all()
                or any(s.get('consumed', False) for s in samples)):
            raise ValueError('An update requires finite targets and unconsumed real D samples')
        values = torch.stack([s['value'] for s in samples])
        advantages = targets-values.detach()
        if not torch.isfinite(values).all():
            raise ValueError('Nonfinite critic value')
        # Same fixed-world denominator and absolute physical discount in both arms.
        # Adam nevertheless takes one step per segment in TD and one per world in MC.
        actor = torch.stack([-s['logp']*a*self.cfg.gamma**(s['start']-1)
                             for s,a in zip(samples,advantages,strict=True)]).sum()/horizon
        critic = torch.nn.functional.smooth_l1_loss(values, targets)
        if not torch.isfinite(actor) or not torch.isfinite(critic):
            raise ValueError('Nonfinite EXP121 loss')
        d_before, c_before = parameters(self.d), parameters(self.critic)
        before = self.hashes()
        self.dopt.zero_grad(set_to_none=True)
        self.copt.zero_grad(set_to_none=True)
        actor.backward()
        critic.backward()
        dg = float(nn.utils.clip_grad_norm_(self.d.parameters(), 5., error_if_nonfinite=True))
        cg = float(nn.utils.clip_grad_norm_(self.critic.parameters(), 5., error_if_nonfinite=True))
        norm = lambda net: float(torch.linalg.vector_norm(torch.cat([
            p.grad.detach().reshape(-1) for p in net.parameters() if p.grad is not None])))
        d_after_clip, c_after_clip = norm(self.d), norm(self.critic)
        self.dopt.step()
        self.copt.step()
        self.d_updates += 1
        self.critic_updates += 1
        after = self.hashes()
        if before['S_online'] != after['S_online'] or before['S_target'] != after['S_target']:
            raise AssertionError('A D/critic update changed frozen S')
        dc, cc = float((parameters(self.d)-d_before).norm()), float((parameters(self.critic)-c_before).norm())
        if not np.isfinite([dg,cg,dc,cc]).all():
            raise AssertionError('D or critic took a nonfinite gradient update')
        for sample,target,adv in zip(samples,targets,advantages,strict=True):
            sample['consumed'] = True
            sample['diagnostic'].update(target=float(target), value=float(sample['value'].detach()),
                                         advantage=float(adv), update=self.d_updates)
        return dict(gs=gs, update=self.d_updates, start_periods=[s['start'] for s in samples],
                    end_periods=[s['start']+s['diagnostic']['duration']-1 for s in samples],
                    d_samples=len(samples), d_gradient=dg, d_gradient_after_clip=d_after_clip,
                    d_change=dc, effective_update=bool(dc > 0), zero_gradient=bool(dg == 0),
                    critic_gradient=cg, critic_gradient_after_clip=c_after_clip, critic_change=cc,
                    baseline_mae=float(advantages.abs().mean()), critic_loss=float(critic.detach()),
                    actor_loss=float(actor.detach()), targets=targets.tolist(), values=values.detach().tolist(),
                    advantages=advantages.tolist(), before_D=before['D'], after_D=after['D'],
                    before_critic=before['critic'], after_critic=after['critic'],
                    world_denominator=horizon, counts=self.counts())

    def rollout(self, case, candidate, lengths, *, train=False, charge=None, stop_after=None, on_update=None):
        from edge_joint import adaptive_training as adaptive, runtime as core
        from edge_joint import timing_physics as physical

        lengths = tuple(lengths)
        horizon = case['slots']
        starts = adaptive.holding_starts(lengths, horizon)
        if train and (case['split'] != 'train' or stop_after is not None):
            raise ValueError('Training requires a complete registered physical world')
        if stop_after is not None and not 1 < stop_after < horizon:
            raise ValueError('A frozen prefix must settle a cohort and stop before the true terminal')
        periods = horizon if stop_after is None else stop_after
        terminal = stop_after is None
        cfg = replace(self.cfg, freeze_ds=True, freeze_s=True, macro_mode='redeploy', d_diagnostics=False)
        if cfg.gamma != physical.GAMMA or cfg.period_seconds != 24.:
            raise ValueError('The existing physical release contract requires gamma .99 and 24-second windows')
        env = core.world(case, candidate)
        if not 0 < env.tail < cfg.period_seconds:
            raise ValueError('The previous cohort must settle during the next ordinary window')
        env.w.t = 0.
        env.old = np.zeros((env.K, env.N), dtype=bool)
        sim, ctx = None, physical.context()
        rows, cohorts, samples, updates = [], [], [], []
        before = self.hashes()
        old_counts = self.counts()
        s_actions = self.s.actions
        began = time.perf_counter()
        base_gs = self.training_gs
        active = None
        matrix = None

        def record_update(result):
            updates.append(result)
            if on_update is not None:
                on_update(result)

        def finish_segment(next_x=None, terminal_segment=False):
            if active is None:
                return
            segment_rows = rows[active['start']-1:]
            with torch.no_grad():
                next_value = 0. if terminal_segment else float(self.critic(next_x).squeeze())
            credit = segment_credit_target([r['r_train'] for r in segment_rows], cfg.gamma,
                                           next_value, terminal_segment)
            if credit['duration'] != starts[active['start']]:
                raise AssertionError('A normal holding segment was cut short')
            active['diagnostic'].update(credit, next_value=next_value)
            if self.mode == 'segment_td':
                record_update(self._apply_update([active], [credit['target']], horizon,
                                                  base_gs+len(rows)))

        try:
            for period in range(1, periods+1):
                start = period in starts
                demand = env.w.node_demand()
                if sim is not None:
                    env.old = sim.deployment.copy()
                    sim.refresh_pressure()
                critic_x = pending = None
                if start:
                    critic_x, pending = self.critic_state(env, sim, demand, ctx['previous'], period-1,
                                                          horizon, cohorts[-1] if cohorts else [])
                    if train:
                        finish_segment(critic_x)
                    decode_began = time.perf_counter()
                    with torch.set_grad_enabled(train):
                        mean = self.d(env)
                        draw = mean.detach()
                        if train:
                            rng = np.random.default_rng(stable_seed('EXP019', case['population'],
                                                                     case['split'], case['scene'], period-1, 'policy'))
                            if period > 1:
                                rng.random()  # Match the established hold-schedule innovation.
                            draw = draw+cfg.sigma*torch.as_tensor(rng.normal(size=mean.shape), dtype=mean.dtype)
                            logp = torch.distributions.Normal(mean, cfg.sigma).log_prob(draw).sum()
                            value = self.critic(critic_x).squeeze()
                            diagnostic = dict(value=float(value.detach()), pending_cohort=pending)
                            active = dict(start=period, logp=logp, value=value, diagnostic=diagnostic,
                                          consumed=False, policy_version=self.d_updates)
                            samples.append(active)
                            self.d_samples += 1
                        else:
                            logp = None
                    decode_key = stable_seed('EXP019', case['decoder'], case['split'], case['scene'], period-1, 'decode')
                    if cfg.fixed_decoder_field:
                        decode_key = stable_seed('EXP086', case['decoder'], case['split'], case['scene'], 'decoder-field')
                    matrix = adaptive.decode_placement(cfg, env, draw.numpy(), decode_key).matrix
                    if (matrix.shape != (28,32) or not matrix.any(1).all()
                            or np.any(matrix.T@env.spec > env.capacity+1e-8)):
                        raise AssertionError('The original decoder returned an illegal deployment')
                    decode_seconds = time.perf_counter()-decode_began
                    d_hash = core.weights_digest(self.d.state_dict())
                else:
                    decode_seconds = 0.
                last = terminal and period == periods
                tick = time.perf_counter()
                old_events = sim.events if sim is not None else 0
                if charge is not None:
                    charge(period, True, env.tail if last else 0)
                prepared = dict(candidate=matrix, x=None, audit=None, demand=demand,
                                decode_seconds=decode_seconds)
                sim, row, cohort = physical.step(env, sim, ctx, period, case,
                    (cfg,self.d,self.s,self.baseline), prepared, start, finalize=last)
                if charge is not None:
                    charge(period, False, env.tail if last else 0, events=sim.events-old_events,
                           seconds=time.perf_counter()-tick)
                rows.append(row)
                cohorts.append(cohort)
                if len(rows) > 1:
                    physical.settle(env, rows[-2], cohorts[-2])
                if train:
                    self.training_gs += 1
                segment_start = max(p for p in starts if p <= period)
                row.update(gs=base_gs+period if train else None, episode=self.worlds+1,
                           holding_segment_start=segment_start, holding_segment_length=starts[segment_start],
                           d_sample=bool(train and start), timing_source='registered_hold_schedule',
                           d_policy_version=self.d_updates, released_reward=float(row['r_train']))
                if start:
                    row.update(d_latent=draw.tolist(), d_mean=mean.detach().tolist(),
                               d_logp=float(logp.detach()) if logp is not None else None,
                               proposed_matrix=adaptive.matrix_hex(matrix), D_before_sample=d_hash,
                               critic_observation=critic_x.tolist(), pending_cohort=pending, decoder_key=int(decode_key))
                    if train:
                        row['d_credit'] = active['diagnostic']
                if start and row['active_matrix'] != adaptive.matrix_hex(matrix):
                    raise AssertionError('A sampled deployment was not actually installed')
                if not start and (row['action'] != 'KEEP' or row['switch_cost'] != 0.
                                  or row['old_matrix'] != row['active_matrix']):
                    raise AssertionError('External KEEP changed the physical deployment')
                if last and train:
                    finish_segment(terminal_segment=True)
            if sim.now != periods*cfg.period_seconds+(env.tail if terminal else 0) or sim.transitions:
                raise AssertionError('The physical queue or immutable S collection contract changed')
            scored = rows if terminal else rows[:-1]
            if terminal:
                released, mc_returns = settled_holding_credit(scored,cfg.gamma,env.cost['delay_weight'],env.tail)
                if not np.allclose(released,[r['r_train'] for r in scored],rtol=0,atol=1e-9):
                    raise AssertionError('Causal online release differs from the settled original objective')
                if train and self.mode == 'mc':
                    for sample in samples:
                        sample['diagnostic'].update(bootstrap=None, target_kind='world_mc',
                            continuation_discounted=float(mc_returns[sample['start']-1]-sample['diagnostic']['held_discounted']))
                    record_update(self._apply_update(samples,[mc_returns[s['start']-1] for s in samples],
                                                      horizon,base_gs+periods))
                for sample in samples:
                    mc = float(mc_returns[sample['start']-1])
                    sample['diagnostic'].update(posthoc_mc_return=mc,
                        posthoc_mc_error=float(sample['diagnostic']['value']-mc),
                        target_minus_posthoc_mc=float(sample['diagnostic']['target']-mc))
            work_error = core.verify_work(rows)
            ledger = self._cohort_ledger(scored,sim,cfg.period_seconds)
            metrics = core.statistics(scored,ledger,sum(r['finish'] is None for r in ledger))
            if not np.isfinite(metrics['period_mean']):
                metrics['period_mean'] = None
            metrics['holding_intervals']['actual_changes_per_day'] = 12*metrics['changes']/len(scored)
            if not all(np.isfinite(r['reward_raw']) for r in scored):
                raise ValueError('Nonfinite original physical Reward')
            if train:
                if len(samples) != len(starts) or not all(s['consumed'] for s in samples):
                    raise AssertionError('Real samples and completed gradient updates do not reconcile')
                self.worlds += 1
        finally:
            self.s.actions = s_actions
            if core.digest(self.s.state_dict()) != self._frozen_s:
                raise AssertionError('Frozen S network, target, optimizer or version changed')
        after = self.hashes()
        if not train and (before != after or old_counts != self.counts()):
            raise AssertionError('Evaluation changed learner parameters or counters')
        changes = dict(updates=updates, d_samples=len(samples), d_updates=len(updates),
                       d_gradient=max((u['d_gradient'] for u in updates),default=0.),
                       baseline_mae=max((u['baseline_mae'] for u in updates),default=0.),
                       d_change=sum(u['d_change'] for u in updates),
                       d_gradient_after_clip=max((u['d_gradient_after_clip'] for u in updates),default=0.))
        return dict(case=case, rows=scored, ledger=ledger, metrics=metrics, changes=changes,
                    updates=dict(D=len(updates),S=0,T=0), counts=self.counts(), train=train, mode=self.mode,
                    request_identity=core.fp([r['arriving_users'] for r in scored]),
                    physical_request_identity=core.fp([r['arriving_users'] for r in rows]),
                    before=before,after=after,s_source_sha256=self.source_sha256,holding_lengths=list(lengths),
                    physical_gs=periods,tail_seconds=env.tail if terminal else 0,true_terminal=terminal,
                    max_work_conservation_error=work_error,seconds=time.perf_counter()-began,
                    credit_contract='causal original Reward release; gamma per physical GS; terminal bootstrap zero')


@dataclass
class PlacementConfig:
    seed: int = 20261113
    gs: int = 64
    eval_every: int = 8
    fixed_scenes: int = 4
    holdout_scenes: int = 8
    mode: str = 'd-only'
    sigma: float = .5
    learning_rate: float = .003
    build_gradient_scale: float = 2.
    warmup_seconds: float = 20.
    s_updates_per_pair: int = 4
    s_batch: int = 64
    periods: int = 1
    discount: float = .99


def _identity(config, split, purpose, index):
    return stable_seed('latent-placement-v1', config.seed, split, purpose, index)


def measure(env, placement, scheduler, warm, request_seed, gs, collect=False, epsilon=0.):
    matrix = placement.matrix
    rho = cpu_lower_bound(env, matrix)
    env.record_resource_telemetry = True
    env.current_s_version = scheduler.version
    _, reward, transitions, _, _ = commit_warm(env, matrix, scheduler, request_seed, gs, warm,
                                               eps=epsilon, collect=collect)
    if not np.array_equal(env.old, matrix):
        raise AssertionError('Submitted deployment changed')
    windows = reward['windows']
    return {**reward, 'requests': reward['n'], 'censored': reward['failed'],
            'penalized_e2e': reward['penalized_delay'], 'completed_e2e': reward['mean_completed'],
            'posthoc_changed_bits': 0, 'decisions': 1,
            's_decisions': sum(window['s_decisions'] for window in windows),
            's_transition_count': len(transitions),
            'simulated_seconds': sum(window['resources']['duration'] for window in windows),
            'cpu_rho_lower_bound': rho, 'coverage_fallback': placement.coverage_fallback,
            'global_cpu_lb': placement.global_cpu_lb,
            'transport_cpu_ceiling': placement.transport_cpu_ceiling,
            'replicas_by_stage': matrix.sum(1).tolist(), 'replicas_by_node': matrix.sum(0).tolist(),
            'matrix_packed_hex': np.packbits(matrix).tobytes().hex(),
            'matrix_sha256': hashlib.sha256(matrix.tobytes()).hexdigest()}, transitions


def _physical(config, policy, scheduler, env, split, index, gs, latent=None, epsilon=0., keep=False):
    tick = time.perf_counter()
    layout_seed = _identity(config, split, 'decoder', index)
    request_seed = _identity(config, split, 'request', index)
    with torch.no_grad():
        latent = policy(env).numpy() if latent is None else latent.detach().numpy()
    if keep:
        work = env.w.node_demand()[:, env.w.stage_service].sum(0) * env.w.stages[:, 0]
        placement = Placement(env.old.copy(), False, float(work.sum()/env.w.nodes[:, 0].sum()), None)
    else:
        placement = decode(env, latent[:PlacementPolicy.dimensions], layout_seed)
    row, transitions = measure(env, placement, scheduler,
                               config.warmup_seconds, request_seed, gs,
                               split == 'train' and config.mode != 'd-only', epsilon)
    return {**row, 'gs': gs, 'split': split, 'scene': index, 'layout_seed': layout_seed,
            'request_seed': request_seed, 'latent': latent.tolist(), 'macro_action': 'KEEP' if keep else 'BUILD',
            'wall_seconds': time.perf_counter()-tick}, transitions


def _summary(rows, split, gs, label):
    requests = sum(row['requests'] for row in rows)
    completed = sum(row['completed'] for row in rows)
    return {'split': split, 'update': gs, 'model': label, 'n': len(rows),
            'reward': float(np.mean([row['reward'] for row in rows])),
            'e2e': sum(row['penalized_e2e']*row['requests'] for row in rows)/max(1, requests),
            'completed_e2e': (sum(window['completed_delay_sum'] for row in rows
                                  for window in row['windows'])/completed if completed else None),
            'mean_window_pair_p95_completed': (float(np.mean([row['p95_completed'] for row in rows
                                                               if row['completed']])) if completed else None),
            'requests': requests, 'completed': completed, 'censored': requests-completed,
            'tail_fraction': sum(row['tail_count'] for row in rows)/max(1, requests),
            'nonviable': sum(row['cpu_rho_lower_bound'] >= 1 for row in rows),
            'keep': sum(row['macro_action'] == 'KEEP' for row in rows),
            's_decisions': sum(row['s_decisions'] for row in rows),
            'simulated_seconds': sum(row['simulated_seconds'] for row in rows)}


def _evaluate(config, policy, scheduler, split, gs, out, label):
    count = config.fixed_scenes if split == 'fixed' else config.holdout_scenes
    rows = []
    for episode in range(count):
        env = make_world(config.seed, episode, split)
        for period in range(config.periods):
            with torch.no_grad():
                latent = policy(env)
            keep = config.mode == 'periodic' and period > 0 and bool(latent[-1] < 0.)
            row, _ = _physical(config, policy, scheduler, env, split,
                               episode*config.periods+period, gs, latent, keep=keep)
            row.update(model=label, episode_index=episode, period_index=period)
            rows.append(row)
            _emit(out/'eval.jsonl', row)
    summary = _summary(rows, split, gs, label)
    _emit(out/'eval_summary.jsonl', summary)
    return summary


def _save(path, config, policy, scheduler, optimizer, gs):
    tmp = path.with_suffix('.tmp')
    torch.save({'config': asdict(config), 'gs': gs, 'd': policy.state_dict(),
                's': scheduler.state_dict() if config.mode != 'd-only' else None,
                'd_optimizer': optimizer.state_dict()}, tmp)
    tmp.replace(path)


def _periodic_pair(config, policy, scheduler, pair, first_gs, noise, epsilon, baseline, raw_log):
    rows, samples, terms, observed_returns = [], [], [], []
    for branch, sign in enumerate((1., -1.)):
        env = make_world(config.seed, pair)
        log_probs, episode_rewards = [], []
        for period in range(config.periods):
            mean = policy(env)
            latent = mean.detach()+sign*config.sigma*noise[period]
            keep = period > 0 and bool(latent[-1] < 0.)
            commit = first_gs+branch*config.periods+period
            row, transitions = _physical(config, policy, scheduler, env, 'train',
                                         pair*config.periods+period, commit, latent, epsilon, keep)
            component_log_prob = -(latent-mean).square()/(2*config.sigma**2)
            log_prob = component_log_prob[-1] if period else mean.new_zeros(())
            if not keep:
                log_prob = log_prob+component_log_prob[:-1].sum()
            log_probs.append(log_prob)
            episode_rewards.append(row['reward']*config.discount**period)
            row.update(episode_index=pair, period_index=period, branch=branch)
            _emit(raw_log, row)
            rows.append(row)
            samples.extend(transitions)
        returns = np.cumsum(episode_rewards[::-1])[::-1]
        observed_returns.append(returns)
        terms.extend((target-control)*score for target, control, score in zip(returns, baseline, log_probs))
    for positive, negative in zip(rows[:config.periods], rows[config.periods:]):
        if positive['nested_trace_hash'] != negative['nested_trace_hash']:
            raise AssertionError('Paired periodic request streams differed')
    baseline[:] = .85*baseline + .15*np.mean(observed_returns, axis=0)
    return rows, samples, -.5*torch.stack(terms).sum()


def train(config, out):
    stride = 2*config.periods
    if (stride < 2 or config.gs < stride or config.gs % stride or config.eval_every % stride
            or config.eval_every < stride or not 0. <= config.discount <= 1.
            or config.sigma <= 0 or min(config.fixed_scenes, config.holdout_scenes) < 1
            or config.mode not in ('d-only', 's-only', 'joint', 'periodic')
            or ((config.mode == 'periodic') != (config.periods > 1))):
        raise ValueError('GS and evaluation interval must be multiples of two times the configured periods')
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f'Use an empty output directory: {out}')
    torch.set_num_threads(1)
    torch.manual_seed(_identity(config, 'train', 'initial', 0))
    policy = PeriodicPlacementPolicy() if config.mode == 'periodic' else PlacementPolicy()
    scheduler = LoadAwareHeuristic() if config.mode == 'd-only' else SchedulingAgent(config.seed)
    initial_policy, initial_scheduler = deepcopy(policy), deepcopy(scheduler)
    optimizer = torch.optim.Adam(policy.parameters(), lr=config.learning_rate)
    replay = SReplay(25000, 128)
    elapsed = time.perf_counter()
    nominal = make_world(config.seed, 0)
    settings = {**asdict(config), 'gs_definition': ('one KEEP or BUILD commit on a persistent episode context'
                          if config.mode == 'periodic' else 'one actual training BUILD commit on a reset context'),
                'torch_version': torch.__version__, 'cpu_allocator': nominal.c.cpu_allocator,
                'configured_warmup_seconds': nominal.warm, 'window_seconds': nominal.window,
                'windows': nominal.windows, 'tail_seconds': nominal.tail,
                'failure_penalty_seconds': nominal.failure_penalty,
                'configured_period_seconds_not_simulated': nominal.c.period_seconds,
                'physical_cost': nominal.cost, 'source_experiment_config': json.loads(
                    (CONFIG_DIR/'experiment.json').read_text(encoding='utf8'))}
    (out/'run_config.json').write_text(json.dumps(settings, indent=2), encoding='utf8')
    best = _evaluate(config, policy, scheduler, 'fixed', 0, out, 'initial')
    _save(out/'best.pt', config, policy, scheduler, optimizer, 0)
    _save(out/'last.pt', config, policy, scheduler, optimizer, 0)
    totals = dict(s_decisions=0, simulated_seconds=0., d_updates=0)
    baseline = np.zeros(config.periods)
    for gs in range(stride, config.gs+1, stride):
        pair = gs//stride-1
        rng = np.random.default_rng(_identity(config, 'train', 'exploration', pair))
        env = make_world(config.seed, pair)
        mean = policy(env)
        noise_shape = (config.periods, *mean.shape) if config.mode == 'periodic' else mean.shape
        noise = torch.as_tensor(rng.normal(size=noise_shape), dtype=mean.dtype)
        epsilon = max(.05, .25-.20*pair/max(1, config.gs//stride-1))
        delta = loss = None
        if config.mode == 'periodic':
            rows, samples, loss = _periodic_pair(config, policy, scheduler, pair, gs-stride+1,
                                                  noise, epsilon, baseline, out/'train.jsonl')
        else:
            plus, minus = mean.detach()+config.sigma*noise, mean.detach()-config.sigma*noise
            rows, samples = [], []
            for commit, latent in enumerate((plus, minus), start=gs-1):
                index = commit-1 if config.mode == 's-only' else pair
                trial_env = env if commit == gs-1 and index == pair else make_world(config.seed, index)
                row, transitions = _physical(config, policy, scheduler, trial_env, 'train', index,
                                             commit, None if config.mode == 's-only' else latent, epsilon)
                _emit(out/'train.jsonl', row)
                rows.append(row)
                samples.extend(transitions)
            if config.mode != 's-only':
                if rows[0]['nested_trace_hash'] != rows[1]['nested_trace_hash']:
                    raise AssertionError('Paired request streams differed')
                delta = rows[0]['reward']-rows[1]['reward']
                loss = config.build_gradient_scale*paired_loss(mean, plus, minus, delta, config.sigma)
        for row in rows:
            totals['s_decisions'] += row['s_decisions']
            totals['simulated_seconds'] += row['simulated_seconds']
        d_grad = kl = None
        if loss is not None:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            d_grad = float(nn.utils.clip_grad_norm_(policy.parameters(), 5., error_if_nonfinite=True))
            optimizer.step()
            totals['d_updates'] += 1
            with torch.no_grad():
                kl = float((policy(make_world(config.seed, pair))-mean).square().sum()/(2*config.sigma**2))
        s_metrics = []
        if config.mode != 'd-only':
            replay.add(samples)
            replay.prune(gs)
            if len(replay) >= config.s_batch:
                for _ in range(config.periods*config.s_updates_per_pair):
                    s_metrics.append(scheduler.update(replay.sample(config.s_batch, gs, rng)))
                scheduler.version += 1
        _emit(out/'updates.jsonl', {'step': gs, 'd_grad_norm': d_grad, 'latent_kl': kl,
                                   'paired_reward_delta': delta,
                                   'keep': sum(row['macro_action'] == 'KEEP' for row in rows),
                                   'd_updates': totals['d_updates'],
                                   's_loss_mean': float(np.mean([x['s_loss'] for x in s_metrics])) if s_metrics else None,
                                   's_grad_norm': float(np.mean([x['s_grad_norm'] for x in s_metrics])) if s_metrics else None,
                                   's_replay_size': len(replay), 's_transitions_collected': len(samples),
                                   's_updates': getattr(scheduler, 'updates', 0),
                                   'elapsed_seconds': time.perf_counter()-elapsed})
        _save(out/'last.pt', config, policy, scheduler, optimizer, gs)
        if gs % config.eval_every == 0 or gs == config.gs:
            score = _evaluate(config, policy, scheduler, 'fixed', gs, out, 'current')
            if score['reward'] > best['reward']:
                best = score
                _save(out/'best.pt', config, policy, scheduler, optimizer, gs)
        print(f"GS={gs}/{config.gs} pair_reward={np.mean([r['reward'] for r in rows]):.4f}", flush=True)
    last_s_updates = getattr(scheduler, 'updates', 0)
    results = {'initial': _evaluate(config, initial_policy, initial_scheduler, 'holdout', 0, out, 'initial')}
    results['last'] = _evaluate(config, policy, scheduler, 'holdout', config.gs, out, 'last')
    state = torch.load(out/'best.pt', weights_only=True)
    policy.load_state_dict(state['d'])
    if state['s'] is not None:
        scheduler.load_state_dict(state['s'])
    results['best'] = _evaluate(config, policy, scheduler, 'holdout', state['gs'], out, 'best')
    with (out/'eval.jsonl').open(encoding='utf8') as stream:
        physical_evaluations = sum(1 for _ in stream)
    manifest = {'status': 'completed', 'training_gs': config.gs, 'evaluation_commits': physical_evaluations,
                'total_physical_evaluations': physical_evaluations+config.gs,
                's_updates': last_s_updates,
                **totals, 'best_fixed': best, 'holdout': results,
                'wall_seconds': time.perf_counter()-elapsed}
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf8')
    return manifest
