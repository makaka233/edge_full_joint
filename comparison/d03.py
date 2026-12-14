"""D03. Two-decision startup training and prospective convergence checks."""
from __future__ import annotations

import argparse
import ctypes as C
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

from agents.deployment.actor import D02Actor
from comparison.d01 import initial_state, require
from comparison.d02 import save
from comparison.physical import ARR, BUDGET, H, build, check, initial, stratified_pilot
from simulation.demand import EvolvingDemand
from simulation.environment import LIB, RUNTIME_IDENTITY, Arrival, Runner, SCB, TCB
from simulation.native.paths import PROJECT, RESULTS
from simulation.reward import holding_cost, legal, switch_cost, system_reward
from simulation.topology import placement_state
from training.deployment import paired_proposals, startup_pair_loss

TRAIN = (7401, 8402, 93151, 93152)
VALID = (94151, 94152, 94153, 94154)
INITS = (13, 14)
MILESTONES = (0, 1, 3, 6, 9, 12)
SIGMA = .5
INTERVAL = 30
LIMIT = 2500


def fingerprint(data):
    return sha256(data).hexdigest()


def generator(*keys):
    seed = int(np.random.SeedSequence([3, *keys]).generate_state(1, dtype=np.uint64)[0])
    return torch.Generator().manual_seed(seed)


class Tape:
    """Immutable exogenous data. Only the closed first-period counts enter D."""
    def __init__(self, seed):
        self.seed = seed
        stream = EvolvingDemand(seed)
        arrays = []
        for i in range(3):
            raw = stream.read(i*H, (i+1)*H)
            stream.advance()
            if i == 0:
                self.first_counts = stream.history[-1].copy()
            arrays.append(raw)
        self.cut = np.cumsum([0] + [len(a) for a in arrays])
        self.rows = np.zeros(self.cut[-1], dtype=ARR)
        for i, raw in enumerate(arrays):
            chunk = self.rows[self.cut[i]:self.cut[i+1]]
            for name in raw.dtype.names:
                chunk[name] = raw[name]
            chunk['id'] = np.arange(self.cut[i], self.cut[i+1])
        self.rows.flags.writeable = False
        self.times = np.ascontiguousarray(self.rows['t'])
        self.times.flags.writeable = False
        require(int(self.first_counts.sum()) == self.cut[1], 'History size mismatch')
        self.identity = dict(seed=seed, offsets=self.cut.tolist(),
                             sha=[fingerprint(self.rows[a:b]) for a, b in zip(self.cut, self.cut[1:])])

    def history(self):
        return SimpleNamespace(macro_time=H, period=2, history=[self.first_counts])


class Trial:
    """One engine per trajectory. A branch restores both the engine and tape cursor."""
    def __init__(self, schedule, tape, evaluate=False, snapshot=None):
        self.tape = tape
        self.runner = Runner()
        self.schedule = schedule
        self.cursor = 0
        self.finish = np.zeros(tape.cut[2]) if evaluate else None
        if snapshot is not None:
            require(snapshot['tape'] == tape.identity, 'Cross-tape restore')
            self.runner.restore_physical(snapshot['path'])
            self.cursor = snapshot['cursor']
            self.runner.allocated_arrivals = self.cursor
            require(self.runner.time == H and self.cursor == tape.cut[1], 'Restore clock mismatch')
            if evaluate:
                self.finish[:self.cursor] = snapshot['finish']
            require(self.state_hash() == snapshot['state'], 'Restored state mismatch')
        if evaluate:
            finish = self.finish
            def completed(owner, when, cancelled):
                if owner < len(finish):
                    finish[owner] = -1. if cancelled else when
            self.done = TCB(completed)
        else:
            self.done = TCB()
        self.attach()
        self.start = self.runner.time

    def attach(self):
        LIB.fast_use_callback24(self.runner.handle, 1)
        LIB.fast_set_callbacks(self.runner.handle, self.schedule, self.done)

    def close(self):
        self.runner.close()

    def state_hash(self):
        r = self.runner
        values = (r.read_layout(), *r.physical_snapshot(), r.cohort_ages(2))
        return fingerprint(b''.join(a.tobytes() for a in values))

    def snapshot(self, path):
        r = self.runner
        require(r.time == H and self.cursor == self.tape.cut[1], 'Not at the first boundary')
        LIB.fast_set_callbacks(r.handle, SCB(), TCB())
        try:
            r.save_physical(path)
        finally:
            self.attach()
        return dict(tape=self.tape.identity, path=path, state=self.state_hash(),
                    cursor=self.cursor, finish=self.finish[:self.cursor].copy())

    def advance(self, end):
        rows = self.tape.rows
        last = int(self.tape.times.searchsorted(end, side='left'))
        batch = rows[self.cursor:last]
        if len(batch):
            ptr = batch.ctypes.data_as(C.POINTER(Arrival))
            check(LIB.fast_add_arrivals(self.runner.handle, ptr, len(batch)))
        self.runner.allocated_arrivals = self.cursor = last
        self.runner.advance(end)

    def period(self, index, x):
        r = self.runner
        require(r.time == index*H and self.cursor == self.tape.cut[index], 'Wrong GS boundary')
        require(x.dtype == bool and legal(x), 'Illegal policy action')
        if index == 0 or not np.array_equal(r.read_layout(), x):
            r.set_layout(x)
        np.testing.assert_array_equal(x, r.read_layout())
        peak, passed = 0, 0
        for end in range(index*H+INTERVAL, (index+1)*H+1, INTERVAL):
            self.advance(end)
            details = [r.macro(i) for i in range(index+1)]
            require(all(q is None or not q['timed_out'] for q in details), 'Cancelled cohort')
            waiting = [q['pending'] if q else 0 for q in details]
            peak = max(peak, sum(waiting))
            if max(waiting) > LIMIT:
                break
            passed += 1
        require(sum(q['arrived'] for q in details if q) == self.cursor, 'Missing arrivals')
        return dict(passed=passed, peak=peak, pending=waiting, elapsed=int(r.time),
                    admitted=self.cursor, copies=int(x.sum()), holding=float(holding_cost(x)),
                    matrix=fingerprint(x.tobytes()))

    def settle(self, layouts):
        r = self.runner
        require(r.time == 2*H, 'Premature settlement')
        width = 1
        while any(r.macro(i)['pending'] for i in range(2)) and r.time < 3*H:
            self.advance(min(3*H, r.time+width))
            width = min(60, width*2)
        if any(r.macro(i)['pending'] for i in range(2)):
            return None
        require(r.verify()['code'] == 0, 'Conservation error')
        q = [r.macro(i) for i in range(2)]
        counts = [v['arrived'] for v in q]
        require(counts == np.diff(self.tape.cut)[:2].tolist(), 'Cohort size mismatch')
        means = [v['mean_completed_s'] for v in q]
        switch = float(switch_cost(*layouts))
        raw = [float(system_reward(means[i], holding_cost(layouts[i]), switch if i else 0.))
               for i in range(2)]
        report = dict(counts=counts, means=means, raw=raw, reward=sum(raw), switch=switch,
                      e2e_ms=1000*float(np.average(means, weights=counts)))
        if self.finish is not None:
            delay = self.finish - self.tape.rows['t'][:len(self.finish)]
            require((delay > 0).all(), 'Cancelled or missing completion')
            np.testing.assert_allclose(delay.mean()*1000, report['e2e_ms'], rtol=1e-9)
            report['p95_ms'], report['p99_ms'] = np.percentile(delay*1000, [95, 99]).tolist()
        return report


def static_control(lib, tapes):
    """One offline control, using only the training tapes. Never installed in training."""
    pilots = [stratified_pilot(t.rows[:t.cut[1]], np.random.default_rng(8000+t.seed), block=40)
              for t in tapes.values()]
    pooled = np.concatenate(pilots)
    starts = [initial(k) for k in (41, 42, 43)]
    values = []
    for i, x in enumerate(starts):
        lib.joint_search(x.ctypes.data, BUDGET.ctypes.data, pooled.ctypes.data, len(pooled),
                         310+i, False, 4500)
        values.append(lib.joint_search(x.ctypes.data, BUDGET.ctypes.data, pooled.ctypes.data,
                                       len(pooled), 0, False, 0))
    x = starts[int(np.argmin(values))].astype(bool)
    require(legal(x), 'Illegal static comparator')
    return x


def actor_for(init):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(init)
        return D02Actor()


def rollout(schedule, tape, actor, first, warm_eps, label, masks):
    """Run both decisions continuously. A stopped first period has no second score."""
    trial = Trial(schedule, tape)
    score = None
    try:
        masks[label+'-0'] = first
        periods = [trial.period(0, first)]
        result = None
        if periods[0]['passed'] == 240:
            obs = placement_state(trial.runner, first, tape.history())
            mu = actor(obs)
            score = (mu, warm_eps)
            second = actor.decode(mu.detach() + SIGMA*warm_eps).numpy()
            masks[label+'-1'] = second
            periods.append(trial.period(1, second))
            if periods[1]['passed'] == 240:
                result = trial.settle([first, second])
        passed = sum(row['passed'] for row in periods)
        return dict(label=label, tape=tape.seed, passed=passed, startup=passed/480.,
                    periods=periods, complete=result, seconds=trial.runner.time), score
    finally:
        trial.close()


def train(out, schedule, init, tapes, empty, masks):
    actor = actor_for(init)
    optimizer = torch.optim.Adam(actor.parameters(), lr=3.e-4)
    steps = []
    updates = 0
    for step in range(MILESTONES[-1]+1):
        if step:
            actor.train()
            optimizer.zero_grad(set_to_none=True)
            arms = []
            seeds = [7401, 8402, TRAIN[2+(step-1)%2]]
            for seed in seeds:
                pair = paired_proposals(actor, empty, generator(init, step, seed, 0), SIGMA)
                eps = torch.randn(pair.noise.shape, generator=generator(init, step, seed, 1))
                scores, counts = [], []
                for sign, x in ((1, pair.positive), (-1, pair.negative)):
                    label = f'train-{init}-{step}-{seed}-{sign:+}'
                    row, score = rollout(schedule, tapes[seed], actor, x.numpy(),
                                         sign*eps, label, masks)
                    arms.append(row)
                    scores.append(score)
                    counts.append(row['passed'])
                loss = startup_pair_loss(actor(empty), pair, counts, scores)
                (loss/len(seeds)).backward()
            norm = float(torch.nn.utils.clip_grad_norm_(actor.parameters(), 5., error_if_nonfinite=True))
            if norm > 0:
                optimizer.step()
                updates += 1
            record = dict(init=init, step=step, updates=updates, norm=norm, arms=arms,
                          score=float(np.mean([a['startup'] for a in arms])),
                          settled=sum(a['complete'] is not None for a in arms))
            steps.append(record)
            save(out/f'step-{init}-{step:02}.json', record)
            print('train', init, step, updates, round(record['score'], 4), record['settled'], flush=True)
        if step in MILESTONES:
            torch.save(actor.state_dict(), out/f'actor-{init}-{step:02}.pt')
    return steps


@torch.no_grad()
def probes(actor, obs, init, step, labels, masks):
    """Hold old layout, queues and phase constant. Only the closed history varies."""
    center = actor(obs)
    x = actor.decode(center).numpy()
    key = f'probe-{init}-{step}-{labels}'
    masks[key] = x
    eps = torch.randn((16, center.numel()), generator=generator(init, 101, labels))
    noise = torch.cat((eps, -eps))
    draws = actor.decode(center+SIGMA*noise).numpy()
    masks[key+'-draws'] = draws
    count = draws.sum(-1)
    return dict(key=key, copies=int(x.sum()), matrix=fingerprint(x.tobytes()),
                distinct_draws=len(np.unique(draws, axis=0)),
                count_variation=int(np.count_nonzero(np.ptp(count, axis=0))),
                count_range=[int(count.sum(1).min()), int(count.sum(1).max())],
                noisy_distance=float((draws != x).mean()),
                paired_distance=float((draws[:16] != draws[16:]).mean()))


def restore_check(schedule, tape, snapshot):
    """Replay the same first 30 s twice, with live cross-boundary requests."""
    observations = []
    for _ in range(2):
        trial = Trial(schedule, tape, True, snapshot)
        try:
            trial.advance(H+INTERVAL)
            observations.append(dict(state=trial.state_hash(), cursor=trial.cursor,
                                     finish=fingerprint(trial.finish.tobytes()),
                                     events=trial.runner.statistics()))
        finally:
            trial.close()
    require(observations[0] == observations[1], 'Same-action restore differs')
    return dict(tape=tape.seed, state=snapshot['state'], observations=observations, seconds=2*INTERVAL)


def branch(schedule, tape, snapshot, first, second, prefix, label, masks):
    trial = Trial(schedule, tape, True, snapshot)
    try:
        masks[label+'-1'] = second
        tail = trial.period(1, second)
        result = trial.settle([first, second]) if tail['passed'] == 240 else None
        passed = prefix['passed'] + tail['passed']
        return dict(label=label, prefix=prefix, second=tail, complete=result,
                    passed=passed, startup=passed/480., seconds=trial.runner.time-H,
                    changed_bits=int((first != second).sum()))
    finally:
        trial.close()


@torch.no_grad()
def evaluate_root(out, schedule, tape, first, name, policies, masks, audit):
    """One real prefix, then a KEEP branch and matched policy continuations."""
    trial = Trial(schedule, tape, True)
    masks[name+'-0'] = first
    try:
        prefix = trial.period(0, first)
        root = dict(name=name, tape=tape.seed, prefix=prefix, seconds=trial.runner.time,
                    outcomes={})
        if prefix['passed'] < 240:
            # Keep every failed prefix in every intended comparison.
            for key in ['hold', *policies]:
                root['outcomes'][key] = dict(label=name+'-'+key, complete=None, second=None,
                                            startup=prefix['passed']/480., passed=prefix['passed'],
                                            seconds=0)
            return root
        obs = placement_state(trial.runner, first, tape.history())
        snapshot = trial.snapshot(out/'snapshots'/f'{name}.bin')
        root['boundary'] = dict(state=snapshot['state'], cursor=snapshot['cursor'],
                                ages=trial.runner.cohort_ages(1).tolist())
        if not audit and prefix['pending'][0]:
            audit.update(restore_check(schedule, tape, snapshot))
            save(out/'restore.json', audit)
    finally:
        trial.close()
    choices = {'hold': first}
    for key, (actor, rng) in policies.items():
        choices[key] = actor.propose(obs, generator=rng, sigma=SIGMA).matrix.numpy()
    done = {}
    for key, action in choices.items():
        label = name+'-'+key
        ident = action.tobytes()
        if ident in done:
            masks[label+'-1'] = action
            value = dict(done[ident], label=label, reused=done[ident]['label'], seconds=0)
        else:
            value = branch(schedule, tape, snapshot, first, action, prefix, label, masks)
            done[ident] = value
        root['outcomes'][key] = value
    return root


def checkpoint(out, init, step):
    actor = actor_for(init)
    actor.load_state_dict(torch.load(out/f'actor-{init}-{step:02}.pt', weights_only=True))
    return actor.eval()


@torch.no_grad()
def evaluate(out, schedule, tapes, empty, static, masks):
    roots, diagnostics, audit = [], [], {}
    for seed, tape in tapes.items():
        controls = {f'{init}-{step}': (checkpoint(out, init, step), None)
                    for init in INITS for step in (0, 3, 12)}
        root = evaluate_root(out, schedule, tape, static, f'static-{seed}', controls, masks, audit)
        roots.append(root)
        save(out/f'static-{seed}.json', root)
        print('fixed control', seed, root['outcomes']['hold']['passed'], flush=True)
    for init in INITS:
        base = checkpoint(out, init, 0).propose(empty).matrix.float()
        previous = {}
        for step in MILESTONES:
            actor = checkpoint(out, init, step)
            cold = actor.propose(empty).matrix.numpy()
            snapshots = []
            for seed, tape in tapes.items():
                # Synthetic observations isolate history sensitivity; physical
                # evaluation below always uses the actual trajectory state.
                obs = replace(empty, old=base, phase=torch.tensor([.5, np.sqrt(.75)], dtype=torch.float32),
                              counts=torch.tensor(tape.first_counts[None], dtype=torch.float32))
                info = probes(actor, obs, init, step, seed, masks)
                x = masks[info['key']]
                info['bits_since_previous'] = int((x != previous[seed]).sum()) if step else None
                previous[seed] = x
                snapshots.append(info)
                for mode in (['mean', 'sample'] if step in (0, 3, 12) else ['mean']):
                    rng = generator(init, seed, 201) if mode == 'sample' else None
                    first = cold if rng is None else actor.propose(empty, generator=rng).matrix.numpy()
                    name = f'{mode}-{init}-{step}-{seed}'
                    # The exploration stream is distinct from all train/probe streams.
                    second_rng = generator(init, seed, 202) if rng is not None else None
                    root = evaluate_root(out, schedule, tape, first, name,
                                         {'dynamic': (actor, second_rng)}, masks, audit)
                    roots.append(root)
                    save(out/f'{name}.json', root)
            ds = [int((masks[a['key']] != masks[b['key']]).sum())
                  for i, a in enumerate(snapshots) for b in snapshots[i+1:]]
            row = dict(init=init, step=step, cold_hash=fingerprint(cold.tobytes()), cold_copies=int(cold.sum()),
                       unique_by_history=len({v['matrix'] for v in snapshots}),
                       history_bits=float(np.mean(ds)), snapshots=snapshots)
            diagnostics.append(row)
            print('evaluate', init, step, row['cold_copies'], row['unique_by_history'], flush=True)
    save(out/'probes.json', diagnostics)
    return roots, diagnostics, audit


def summarize(roots, diagnostics):
    lookup = {x['name']: x['outcomes'] for x in roots}
    def group(rows):
        settled = [x['complete'] for x in rows if x['complete'] is not None]
        return dict(n=len(rows), startup=float(np.mean([x['startup'] for x in rows])),
                    reached_second=sum(x['second'] is not None for x in rows),
                    settled=len(settled),
                    reward=(float(np.mean([r['reward'] for r in settled]))
                            if len(settled) == len(rows) else None), weighted_ms=(
                        float(np.average([r['e2e_ms'] for r in settled],
                                         weights=[sum(r['counts']) for r in settled]))
                        if len(settled) == len(rows) else None))
    results = []
    for diag in diagnostics:
        init, step = diag['init'], diag['step']
        entries = [lookup[f'mean-{init}-{step}-{seed}'] for seed in VALID]
        d = diag['snapshots']
        record = dict(init=init, step=step, copies=diag['cold_copies'],
                      exact_layouts=diag['unique_by_history'], history_bits=diag['history_bits'],
                      noise_bits=float(np.mean([v['noisy_distance'] for v in d])*896),
                      varying_stages=float(np.mean([v['count_variation'] for v in d])),
                      mean=group([v['dynamic'] for v in entries]), hold=group([v['hold'] for v in entries]))
        if step in (0, 3, 12):
            record['sample'] = group([lookup[f'sample-{init}-{step}-{s}']['dynamic'] for s in VALID])
            record['common_prefix'] = group([lookup[f'static-{s}'][f'{init}-{step}'] for s in VALID])
        results.append(record)
    return dict(static=group([lookup[f'static-{s}']['hold'] for s in VALID]), results=results)


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    require(out.is_relative_to(RESULTS.resolve()) and out != RESULTS.resolve(), 'Invalid output')
    def git(*a):
        return subprocess.check_output(['git', *a], cwd=PROJECT, text=True).strip()
    require(not git('status', '--porcelain', '--', 'main.py', 'agents', 'simulation', 'training',
                    'comparison', 'configs', 'research/D03', 'tests'), 'Commit D03 first')
    require(C.sizeof(Arrival) == ARR.itemsize and H == INTERVAL*240, 'Invalid input ABI or clock')
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    torch.set_num_threads(1)
    sha = git('rev-parse', 'HEAD')
    save(out/'identity.json', dict(sha=sha, branch=git('branch', '--show-current'), runtime=RUNTIME_IDENTITY,
                                   python=sys.version, torch=torch.__version__, numpy=np.__version__,
                                   init=INITS, train=TRAIN, validation=VALID, milestones=MILESTONES,
                                   sigma=SIGMA, lr=.0003, clip=5., check_seconds=INTERVAL, pending_limit=LIMIT))
    lib, native = build(out)
    save(out/'diagnostic_build.json', native)
    schedule = SCB(('load_aware', lib))
    LIB.fast_use_callback24.argtypes = [C.c_void_p, C.c_int]
    LIB.fast_use_callback24.restype = None
    LIB.fast_set_callbacks.restype = None
    runner = Runner()
    empty = initial_state(runner)
    runner.close()
    training = {k: Tape(k) for k in TRAIN}
    save(out/'training_tapes.json', [t.identity for t in training.values()])
    masks, steps = {}, []
    for init in INITS:
        steps.extend(train(out, schedule, init, training, empty, masks))
    np.savez_compressed(out/'training.npz', **masks)
    static = static_control(lib, training)
    del training
    valid = {k: Tape(k) for k in VALID}
    save(out/'validation_tapes.json', [t.identity for t in valid.values()])
    masks = {}
    roots, diagnostics, audit = evaluate(out, schedule, valid, empty, static, masks)
    np.savez_compressed(out/'evaluation.npz', **masks)
    save(out/'summary.json', summarize(roots, diagnostics))
    records = [a for step in steps for a in step['arms']]
    train_seconds = sum(a['seconds'] for a in records)
    eval_seconds = sum(root['seconds']+sum(v['seconds'] for v in root['outcomes'].values()) for root in roots)
    total = train_seconds + eval_seconds + audit.get('seconds', 0)
    files = {p.name: fingerprint(p.read_bytes()) for p in out.iterdir()
             if p.is_file() and p.suffix in ('.pt', '.json', '.npz')}
    save(out/'manifest.json', dict(sha=sha, files=files, train_seconds=train_seconds, eval_seconds=eval_seconds,
                                   physical_seconds=total, restore_checked=bool(audit), arms=len(records),
                                   train_complete=sum(a['complete'] is not None for a in records),
                                   actual_updates=sum(s['norm'] > 0 for s in steps),
                                   wall_seconds=time.monotonic()-start))


if __name__ == '__main__':
    main()
