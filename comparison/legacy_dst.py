"""First native D/S training block of the pre-rebuild cold D/S/T schedule.

Reference 2d86f127: DST_ZERO_FRONTIER, D_LEARNED, S_LEARNED and edge_joint.
Use the ordinary continuous Runner and its S24 callback. No XML/trace inputs,
actor selection, old timeout, representative micro window or fallback policy.
"""
import argparse
from collections import deque
from copy import deepcopy
from hashlib import blake2b, sha256
import json
from pathlib import Path
import struct
import subprocess

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from agents.deployment.policy import DirectMatrix39, decode_scores_original
from agents.timing.policy import Timing74
from simulation.demand import EvolvingDemand, H
from simulation.environment import Runner, LIB, SCB, TCB, NATIVE_LIBRARY_PATH
from simulation.reward import legal, holding_cost, switch_cost, system_reward
from simulation.topology import (placement_features, CPU, INPUT, PATHS, SERVICES,
                                 STAGE_SERVICE, WORK, LINK_BW, RAMSSD_STAGE, RAMSSD_NODE)

SOURCE = '2d86f127effbe9536f611ed1dc4d9065115ccd0e'
ARCHIVE = '46676aa13c1702d09ba8d23ab5a6f89f88ebd87c'
SEED = 20261113
CHECK_SECONDS = 30
PENDING_LIMIT = 2500
BLOCK = 8
INDEX = [SERVICES[s].index(k) for k, s in enumerate(STAGE_SERVICE)]


def stable(*tokens):
    return int.from_bytes(sha256('\0'.join(map(str, tokens)).encode()).digest()[:4], 'big')


def key(*tokens):
    return stable('EXP115-v1', *tokens)


def weights(net):
    h = sha256()
    for name, value in sorted(net.state_dict().items()):
        a = value.detach().cpu().contiguous().numpy()
        h.update(repr((name, a.dtype.str, a.shape)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


class ColdRanker(nn.Module):
    def __init__(self, seed):
        super().__init__()
        self.seed = int(seed)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed)
            self.linear = nn.Linear(14, 1, bias=False)
            self.encoder = nn.Linear(14, 24)
            self.output = nn.Linear(24, 1, bias=False)
            nn.init.zeros_(self.linear.weight)
            nn.init.zeros_(self.output.weight)
        self.temperature = .5
        self.export()

    def export(self):
        self.arrays = tuple(t.detach().numpy().copy() for t in
                            (self.linear.weight[0], self.encoder.weight.T,
                             self.encoder.bias, self.output.weight[0]))

    def forward(self, x):
        return (self.linear(x) + self.output(torch.tanh(self.encoder(x)))).squeeze(-1)

    def scores(self, x, row, stage, legal, traffic):
        a, b, bias, c = self.arrays
        costs = x @ a + np.tanh(x @ b + bias) @ c
        if self.temperature:
            ident = struct.pack('<qqqdqqqq', self.seed, traffic, row['id'], row['arrival'],
                                row['user'], row['access'], row['service'], INDEX[stage])
            k = int.from_bytes(blake2b(ident, digest_size=8, person=b'cold-S-v1').digest(), 'little')
            noise = np.random.default_rng(k).gumbel(size=32).astype(np.float32)[legal]
            costs -= self.temperature * (noise - np.log1p(x[:, 5]))
        return costs


class Baseline(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Sequential(nn.Linear(12, 32), nn.Tanh())
        self.policy = nn.Linear(32, 1)
        self.value = nn.Linear(32, 1)
        self.hidden.requires_grad_(False)
        self.policy.requires_grad_(False)

    def forward(self, x):
        return self.value(self.hidden(x)).squeeze()


class Learners:
    def __init__(self, seed=SEED):
        self.seed = seed
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(key(seed, 'D_direct_matrix'))
            self.d = DirectMatrix39()
            torch.manual_seed(stable('EXP019', seed, 'macro-initial'))
            self.baseline = Baseline()
            self.t = Timing74()
            torch.manual_seed(key(seed, 'T'))
            # PlannedTiming first constructs Network(54), then replaces its input.
            self.t.encoder = nn.Sequential(nn.Linear(54, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU())
            self.t.value = nn.Linear(16, 1)
            self.t.advantage = nn.Linear(16, 2)
            self.t.encoder[0] = nn.Linear(74, 32)
        self.s = ColdRanker(seed)
        self.target_s = deepcopy(self.s).requires_grad_(False)
        self.target_t = deepcopy(self.t).requires_grad_(False)
        self.dopt = torch.optim.Adam(self.d.parameters(), lr=.003)
        self.gopt = torch.optim.Adam(self.baseline.value.parameters(), lr=.001)
        self.sopt = torch.optim.AdamW(self.s.parameters(), lr=.003, weight_decay=.0005)
        self.topt = torch.optim.Adam(self.t.parameters(), lr=.0003)
        self.offset = torch.zeros(BLOCK)
        self.history = deque(maxlen=2048)
        self.rng = np.random.default_rng(stable('S_LEARNED', seed, 'online_interventions'))
        self.counts = dict(episodes=0, steps=0, D=0, baseline=0, S=0, S_actions=0,
                           S_replay=0, T=0, T_decisions=0, T_replay=0)
        self.groups = self.budget = 0

    def networks(self):
        return dict(D=self.d, S_online=self.s, S_target=self.target_s,
                    T=self.t, T_target=self.target_t, baseline=self.baseline)

    def hashes(self):
        return {k: weights(v) for k, v in self.networks().items()}

    def proposal(self, features, period, population, scene):
        rng = np.random.default_rng(stable('EXP019', population, 'train', scene, period, 'policy'))
        if period:
            rng.random()  # historical macro_mode=redeploy still draws the gate uniform
        mean = self.d(features)
        draw = mean.detach() + .5 * torch.as_tensor(rng.normal(size=mean.shape), dtype=mean.dtype)
        logp = torch.distributions.Normal(mean, .5).log_prob(draw).sum()
        layout = decode_scores_original(draw.numpy())
        return layout, logp, draw.numpy(), mean.detach().numpy()

    def learn_scheduler(self, groups):
        self.history.extend(groups)
        self.groups += len(groups)
        self.budget += 8
        self.counts['S_replay'] = len(self.history)
        while self.budget and self.history:
            batch = [self.history[i] for i in self.rng.integers(len(self.history), size=64)]
            width = max(len(y) for _, y in batch)
            x = np.zeros((64, width, 14), dtype=np.float32)
            y = np.zeros((64, width), dtype=np.float32)
            valid = np.zeros_like(y, dtype=bool)
            for i, (features, delta) in enumerate(batch):
                n = len(delta)
                x[i, :n] = features
                y[i, :n] = 10 * (delta - delta.mean())
                valid[i, :n] = True
            mask = torch.from_numpy(valid)
            pred = self.s(torch.from_numpy(x))
            count = mask.sum(1, keepdim=True)
            center = (pred * mask).sum(1, keepdim=True) / count
            loss = F.smooth_l1_loss(pred-center, torch.from_numpy(y), beta=.3, reduction='none')
            step(self.s, self.sopt, ((loss * mask).sum(1, keepdim=True) / count).mean())
            self.counts['S'] += 1
            self.budget -= 1
        self.s.export()
        self.s.temperature = .5 * (1 - min(self.groups/192, self.counts['S']/128, 1.))
        self.target_s.load_state_dict(self.s.state_dict())
        self.target_s.export()
        self.target_s.temperature = self.s.temperature

    def learn_block(self, credits, rewards, last_completion):
        if len(rewards) != BLOCK or len(credits) != BLOCK or len(last_completion) != BLOCK:
            raise ValueError('Only a fully settled D/S episode carries deployment credit')
        # An earlier arrival cohort can still be affected until its last completion.
        discount = .99 ** np.arange(BLOCK)
        absolute = np.asarray(rewards) * discount
        returns = torch.tensor([absolute[np.asarray(last_completion) > i*H].sum()/discount[i]
                                for i in range(BLOCK)], dtype=torch.float32)
        values = torch.stack([v for _, v in credits])
        advantages = returns - values.detach()
        logp = torch.stack([p for p, _ in credits])
        loss = (-logp * (advantages-self.offset) * (.99 ** torch.arange(BLOCK))).mean()
        step(self.baseline, self.gopt, F.smooth_l1_loss(values, returns))
        step(self.d, self.dopt, loss)
        self.offset.lerp_(advantages, 1/16)
        for k in ('D', 'baseline', 'episodes'):
            self.counts[k] += 1


def step(model, optimizer, loss):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
    optimizer.step()


def route_features(layout):
    paths = np.zeros((28, 32, 5), dtype=np.float32)
    low, high = np.quantile(CPU, [1/3, 2/3])
    for chain in SERVICES:
        for i, stage in enumerate(chain[:-1]):
            nxt = chain[i+1]
            m = layout[nxt]
            for col, tier in enumerate((m, m & (CPU >= high), m & (CPU >= low) & (CPU < high),
                                        m & (CPU < low))):
                if tier.any():
                    paths[stage, :, col] = 10 * INPUT[nxt] * PATHS[:, tier].min(1)
            if i+2 < len(chain):
                later = chain[i+2]
                paths[stage, :, 4] = 10 * INPUT[later] * PATHS[:, layout[later]].min(1)
    return paths


def features(obs, distances):
    x = np.empty((len(obs), 14), dtype=np.float32)
    x[:, 0] = (obs[:, 8] * 2) / (obs[:, 0] * 20) * 10
    x[:, 1] = 10 * obs[:, 5]
    x[:, 2:5] = 10 * np.expm1(obs[:, 16:19])
    x[:, 5] = obs[:, 1] * 10
    x[:, 6] = 10 * np.expm1(obs[:, 19])
    x[:, 7:12] = distances
    x[:, 12] = obs[:, 8]
    x[:, 13] = obs[:, 15]
    return x


class Stream:
    """Online host choices and terminal accounting on one current V4 engine."""
    def __init__(self, model, traffic, times=(), intervention=None):
        self.model, self.traffic = model, traffic
        self.times, self.probe = deque(times), intervention
        self.fired = False
        self.openings = []
        self.live = {}
        self.count = self.actions = 0
        self.last = {}
        self.error = None
        self.explore = None
        self.record = False
        self.decisions, self.finishes = [], []
        self.engine = Runner(choose=self.choose, done=self.done)
        LIB.fast_use_callback24(self.engine.handle, 1)

    def install(self, layout):
        if not legal(layout):
            raise ValueError('Invalid D action')
        self.engine.set_layout(layout)
        self.layout = layout
        self.paths = route_features(layout)
        if not np.array_equal(self.engine.read_layout(), layout):
            raise RuntimeError('Action changed on installation')

    def choose(self, rid, now, stage, pointer, mask):
        # A ctypes callback must never propagate Python exceptions into C++.
        try:
            row = self.live[rid]
            allowed = np.ctypeslib.as_array(mask, (32,)).astype(bool)
            if not np.array_equal(self.layout[stage], allowed) or row['service'] != STAGE_SERVICE[stage]:
                raise ValueError('Wrong stage or legal hosts')
            legal_hosts = np.flatnonzero(allowed)
            obs = np.ctypeslib.as_array(pointer, (32, 24))
            x = features(obs[legal_hosts], self.paths[stage, legal_hosts])
            scores = self.model.scores(x, row, stage, legal_hosts, self.traffic)
            order = np.argsort(scores, kind='stable')
            chosen = int(legal_hosts[order[0]])
            if self.explore is not None:
                rng, epsilon, updated = self.explore
                if rng.random() < epsilon and updated:
                    chosen = int(rng.choice(legal_hosts))
            if self.probe and (rid, stage) == self.probe[:2]:
                if self.fired or (now, chosen, sha256(obs).digest()) != self.probe[2:5]:
                    raise ValueError('Intervention state changed')
                self.fired = True
                chosen = int(self.probe[5])
            if len(order) > 1 and self.times and self.times[0] <= now <= 1.30:
                self.times.popleft()
                self.openings.append(((rid, stage, now, chosen, sha256(obs).digest()),
                                      legal_hosts[order], x[order]))
            if self.record:
                self.decisions.append((rid, stage, now, chosen, tuple(legal_hosts), x[:, 5].copy()))
            self.actions += 1
            return chosen
        except Exception as exc:
            self.error = exc
            return -1

    def done(self, rid, now, cancelled):
        try:
            row = self.live.pop(rid)
            if cancelled or now < row['arrival']:
                raise ValueError('Invalid completion')
            self.last[int(row['arrival']//H)] = now
            if self.record:
                self.finishes.append((rid, now))
        except Exception as exc:
            self.error = exc

    def advance(self, raw, end):
        rows = [dict(id=self.count+i, arrival=float(r['t']), user=int(r['user']),
                     access=int(r['src']), service=int(r['svc'])) for i, r in enumerate(raw)]
        self.live.update((r['id'], r) for r in rows)
        self.count += len(rows)
        self.engine.arrivals(rows)
        try:
            self.engine.advance(end)
        finally:
            if self.error:
                raise RuntimeError('Invalid legacy dispatch or completion') from self.error
        if self.engine.active() != len(self.live) or self.actions != self.engine.decisions():
            raise ValueError('Callback and native accounting diverged')

    def checkpoint(self, path):
        # Pointer addresses cannot be part of a portable native snapshot.
        r = self.engine
        LIB.fast_set_callbacks(r.handle, SCB(), TCB())
        try:
            r.save_physical(path)
        finally:
            LIB.fast_set_callbacks(r.handle, r._choose, r._done)

    def close(self):
        self.engine.close()

def probe_cost(model, traffic, layout, raw, times=(), intervention=None):
    sim = Stream(model, traffic, times, intervention)
    sim.record = True
    try:
        sim.install(layout)
        sim.advance(raw, 2.)
        while sim.live:
            sim.advance([], sim.engine.time+2.)
        if intervention and not sim.fired:
            raise RuntimeError('Missing S intervention')
        return sum(t for _, t in sim.finishes) - raw['t'].sum(), sim.openings
    finally:
        sim.close()


def collect(learner, traffic, layout, tape, start):
    # Four two-second intervention cohorts, drawn only after the full GS closes.
    rng = learner.rng
    groups = []
    for offset in sorted(rng.choice(int(H/2), 4, replace=False)):
        t = start + offset*2
        part = tape[(tape['t'] >= t) & (tape['t'] < t+2)].copy()
        part['t'] -= t
        times = [.55 + (i+rng.random()) * .75/3 for i in range(3)]
        base, openings = probe_cost(learner.s, traffic, layout, part, times)
        for signature, order, x in openings:
            take = min(5, len(order))-2
            others = sorted(rng.choice(order[2:], size=take, replace=False))
            indices = [0, 1] + [int(np.flatnonzero(order == j)[0]) for j in others]
            ys = [0.]
            for i in indices[1:]:
                cost, _ = probe_cost(learner.s, traffic, layout, part,
                                     intervention=signature+(int(order[i]),))
                ys.append(cost-base)
            groups.append((x[indices], np.asarray(ys)))
    learner.learn_scheduler(groups)


def macro_input(r, layout, node, previous, i):
    pressure = np.zeros(28)
    wired = shift = 0.
    if i:
        pressure = node.sum(0)[STAGE_SERVICE]*WORK/(layout @ CPU)
        wired = (r.physical_snapshot()[2] / LINK_BW).max()
        shift = np.abs(node-previous).sum()/max(previous.sum(), 1.e-8)
    load = node.sum(0)[STAGE_SERVICE] @ WORK / CPU.sum()
    usage = layout.T @ RAMSSD_STAGE / RAMSSD_NODE
    return torch.tensor([np.log1p(node.sum())/4, np.log1p(load), float(i>0),
                         np.log1p(pressure.mean()), np.log1p(pressure.max()),
                         np.log1p(shift), np.log1p(r.active())/5, np.log1p(wired),
                         layout.mean(), *usage.max(0), i/BLOCK], dtype=torch.float32)


def save_json(path, data):
    with path.open('x', encoding='utf-8') as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write('\n')


def log_decisions(sim, out, begin):
    actions = sim.decisions
    counts = np.array([len(d[4]) for d in actions], dtype=np.int32)
    np.savez_compressed(out/f'dispatch-{begin}.npz',
                        events=np.array([d[:4] for d in actions], dtype=float).reshape(-1, 4),
                        offsets=np.r_[0, counts.cumsum()],
                        hosts=np.array([j for d in actions for j in d[4]], dtype=np.uint8),
                        resident=np.array([n for d in actions for n in d[5]], dtype=np.float32),
                        completions=np.array(sim.finishes, dtype=float).reshape(-1, 2))
    sim.decisions.clear()
    sim.finishes.clear()


def stage_checkpoint(l, sim, out, demand, partial):
    sim.checkpoint(out/'native.bin')
    torch.save(dict(policy={k: v.state_dict() for k, v in l.networks().items()},
                    optimizers=[opt.state_dict() for opt in [l.dopt, l.sopt, l.topt, l.gopt]],
                    counts=l.counts, groups=l.groups, budget=l.budget, offset=l.offset,
                    history=l.history, rng=l.rng.bit_generator.state, demand=demand,
                    live=sim.live, cursor=sim.count, temperature=l.s.temperature,
                    current_period_batches=partial), out/'training.pt')
    cpu, flight, links = sim.engine.physical_snapshot()
    np.savez_compressed(out/'physical.npz', cpu=cpu, flight=flight, wired=links,
                        pending_ids=np.array(sorted(sim.live), dtype=np.int64))
    verification = sim.engine.verify()
    if verification['code']:
        raise RuntimeError(verification)
    return verification


def stop_required(ages):
    return any(q[1] > PENDING_LIMIT for q in ages)


def first_episode(l, out, case):
    """One real eight-GS training unit. T has zero decisions in this unit."""
    traffic = case['traffic']
    d = EvolvingDemand(traffic, rate_scale=1.)
    sim = Stream(l.s, traffic)
    r = sim.engine
    previous = None
    old = np.zeros((28, 32), dtype=bool)
    fees, credits, checks, decisions = [], [], [], []
    try:
        for p in range(BLOCK):
            start = int(p*H)
            node = d.node_demand(start, start+H)
            state = macro_input(r, old, node, previous, p)
            inputs = placement_features(old, d)
            layout, logp, draw, mean = l.proposal(inputs, p, case['population'], case['scene'])
            credits.append((logp, l.baseline(state)))
            # Current official bootstrap has no transition from a billed empty layout.
            fees.append((float(holding_cost(layout)), float(switch_cost(old, layout)) if p else 0.))
            sim.install(layout)
            r.set_stage_work_rates(node.sum(0)[STAGE_SERVICE]*WORK)
            r.set_training_clock(l.counts['S'], p)
            eps = max(.05, .25-.20*p/511)
            sim.explore = (np.random.default_rng(stable('EXP019', case['population'], 'train',
                                                        case['scene'], p, 'schedule')),
                           eps, l.counts['S'] > 0)
            decisions.append(dict(gs=p+1, action='REDEPLOY' if p else 'BOOTSTRAP',
                                  copies=int(layout.sum()), per_stage=layout.sum(1).tolist(),
                                  matrix=sha256(layout).hexdigest(), holding=fees[-1][0],
                                  switch=fees[-1][1], history_periods=len(d.history),
                                  temperature=l.s.temperature))
            np.savez_compressed(out/f'proposal-{p+1}.npz', layout=layout, features=inputs.numpy(),
                                draw=draw, mean=mean, baseline=state.numpy())
            partial = []
            for begin in range(start, start+int(H), CHECK_SECONDS):
                end = begin + CHECK_SECONDS
                raw = d.read(begin, end)
                partial.append(raw)
                sim.record = True
                sim.advance(raw, end)
                l.counts['S_actions'] = sim.actions
                ages = r.cohort_ages(p+1)
                if int(ages[:, 0].sum()) != sim.count or int(ages[:, 1].sum()) != len(sim.live):
                    raise RuntimeError('Arrival cohort ledger mismatch')
                log_decisions(sim, out, begin)
                check = dict(seconds=end, gs=p+1, admitted=sim.count, pending=len(sim.live),
                             by_cohort=ages.tolist(), actions=sim.actions,
                             input_sha256=sha256(raw.tobytes()).hexdigest())
                checks.append(check)
                print(json.dumps(check), flush=True)
                if stop_required(ages):
                    np.save(out/f'arrivals-{p+1}.npy', np.concatenate(partial))
                    return dict(status='stopped_backlog', stopped_at=end,
                                checks=checks, proposals=decisions, rewards=None,
                                mean_completed_ms=None, statistics=r.statistics(),
                                verification=stage_checkpoint(l, sim, out, d, partial))
            tape = np.concatenate(partial)
            np.save(out/f'arrivals-{p+1}.npy', tape)
            l.counts['steps'] += 1
            collect(l, traffic, layout, tape, start)
            previous, old = node, layout
            if p+1 < BLOCK:
                d.advance()
        # The target cohorts settle with ordinary background arrivals. Tail cohorts
        # have no credit in this episode and do not trigger extra policy updates.
        sim.record = False
        sim.explore = None
        while any(r.macro(i)['pending'] for i in range(BLOCK)):
            if r.time == d.period*H:
                d.advance()
                node = d.node_demand(r.time, r.time+H)
                r.set_stage_work_rates(node.sum(0)[STAGE_SERVICE]*WORK)
            end = r.time+CHECK_SECONDS
            sim.advance(d.read(r.time, end), end)
        records = [r.macro(i) for i in range(BLOCK)]
        rewards = [float(system_reward(a['mean_completed_s'], *fee))
                   for a, fee in zip(records, fees)]
        l.learn_block(credits, rewards, [sim.last[i] for i in range(BLOCK)])
        mean = np.average([a['mean_completed_s'] for a in records],
                          weights=[a['arrived'] for a in records])
        return dict(status='block_settled', checks=checks, proposals=decisions,
                    rewards=rewards, mean_completed_ms=float(mean*1000), statistics=r.statistics(),
                    verification=stage_checkpoint(l, sim, out, d, []))
    finally:
        sim.close()


def run(out):
    if H != 7200 or not __debug__:
        raise RuntimeError('Use the reviewed 7200s runtime and enabled checks')
    torch.set_num_threads(1)
    case = {k: key(SEED, 'DS', 0, k) for k in ('population', 'scene', 'traffic')}
    l = Learners()
    initial = dict(hashes=l.hashes(), counts=l.counts.copy())
    expected = json.loads((Path(__file__).resolve().parents[1] /
                           'research/LEGACY_DST01/initial.json').read_bytes())
    if initial != expected:
        raise RuntimeError('Historical initialization mismatch')
    out.mkdir(parents=True, exist_ok=False)
    sha = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    save_json(out/'registration.json', dict(sha=sha, original=SOURCE, record=ARCHIVE,
              seed=SEED, case=case, initial=initial, stop_above=PENDING_LIMIT,
              check_interval=CHECK_SECONDS, gs_seconds=H, rate_scale=1.,
              native_sha256=sha256(NATIVE_LIBRARY_PATH.read_bytes()).hexdigest()))
    result = first_episode(l, out, case)
    result.update(sha=sha, seed=SEED, counts=l.counts, hashes=l.hashes())
    if any(result['hashes'][k] != initial['hashes'][k] for k in ('T', 'T_target')):
        raise RuntimeError('Timing network changed during native D/S warmup')
    save_json(out/'result.json', result)
    print(result['status'], l.counts, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--legacy-cold', action='store_true', required=True)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args().output)
