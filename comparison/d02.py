"""D02: matched two-factor comparison of redundant placement exploration."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

from agents.deployment.actor import D02Actor
from agents.deployment.parallel import ResidualPlacement
from comparison.d01 import initial_state, inverse_example, require
from comparison.physical import _d_history, _supply, build, joint_windows, pf_replay
from simulation.demand import H
from simulation.environment import Runner, RUNTIME_IDENTITY
from simulation.native.paths import PROJECT, RESULTS
from simulation.reward import holding_cost, legal, switch_cost, system_reward
from simulation.topology import placement_state

ARMS = {'base': (False, False), 'bias': (False, True),
        'residual': (True, False), 'both': (True, True)}
HISTORY = (7401, 7402, 7403, 8401, 8402, 8403)
PHYSICAL = (7401, 8402)
PAIRS = 16
D01 = RESULTS / 'D01/run01'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def save(path, content):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(content, stream, allow_nan=False, indent=2)
        stream.write('\n')


def models(init):
    group = {}
    for name, (residual, bias) in ARMS.items():
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(init)
            group[name] = D02Actor(residual=residual, cell_bias=bias)
    for name, actor in group.items():
        weights = dict(actor.named_parameters())
        require(all(torch.equal(w, weights[k]) for k, w in group['base'].named_parameters()),
                'Shared network initialization mismatch')
    require(torch.equal(group['both'].extra_bias, group['bias'].extra_bias), 'Bias initialization')
    return group


def verify_inclusion(masks):
    for old, new in (('base', 'residual'), ('bias', 'both')):
        require(not (masks[old] & ~masks[new]).any(), 'D01 feasible prefix lost at same latent')
    for x in masks.values():
        require(all(legal(a) for a in x.reshape(-1, 28, 32)), 'Illegal deployment')


def verify_support():
    decoder = ResidualPlacement()
    archive = RESULTS/'D_TRANSFER_20261214/run02/actions.npz'
    with np.load(archive, allow_pickle=False) as source:
        x = np.unique(np.stack([source[k] for k in source.files]), axis=0)
    z = torch.tensor(np.stack([inverse_example(a, decoder) for a in x]))
    np.testing.assert_array_equal(decoder(z).numpy(), x)
    return len(x)


def stats(xs):
    return dict(min=float(np.min(xs)), mean=float(np.mean(xs)),
                median=float(np.median(xs)), max=float(np.max(xs)))


@torch.no_grad()
def cold(out):
    state = initial_state(Runner())
    with np.load(D01/'bootstrap.npz', allow_pickle=False) as source:
        original = source['matrices']
    matrices = {name: [] for name in ARMS}
    for init in range(128):
        group = models(init)
        trial = {name: actor.propose(state).matrix.numpy() for name, actor in group.items()}
        verify_inclusion(trial)
        if init < 64:
            np.testing.assert_array_equal(trial['base'], original[init])
        for name, x in trial.items():
            matrices[name].append(x)
    np.savez_compressed(out/'bootstrap.npz', **matrices)
    def describe(xs):
        counts = np.asarray(xs).sum((1, 2))
        return dict(at_floor=int((counts == 28).sum()), copies=stats(counts),
                    holding=stats([holding_cost(x) for x in xs]))
    return {name: dict(original=describe(xs[:64]), additional=describe(xs[64:]))
            for name, xs in matrices.items()}


def histories():
    root = RESULTS/'D_DECISION_20261214'
    known = json.loads((D01/'known.json').read_bytes())['inputs']
    states, archived = {}, {}
    for seed in HISTORY:
        key = f'run01/eval-{seed}.json'
        data = (root/key).read_bytes()
        require(sha(data) == known[key], 'Historical input changed')
        archived[seed] = json.loads(data)
        states[seed] = _d_history(seed, archived[seed]['plan'])
    return states, archived, known


def explore(xs):
    by_stage = xs.sum(-1)
    counts = by_stage.sum(-1)
    changes = by_stage[:PAIRS] != by_stage[PAIRS:]
    return dict(copies=counts.tolist(), unique_counts=len(set(counts.tolist())),
                stages_varying=np.where(np.ptp(by_stage, axis=0) > 0)[0].tolist(),
                pair_count_changes=int((counts[:PAIRS] != counts[PAIRS:]).sum()),
                pairs_with_stage_changes=int(changes.any(1).sum()),
                per_stage_changes=changes.sum(0).tolist(), stage12=by_stage[:, 12].tolist())


@torch.no_grad()
def history_trials(out, states):
    runner = Runner()
    boundary = SimpleNamespace(time=H, read_layout=runner.read_layout,
                               physical_snapshot=runner.physical_snapshot)
    matrices, records = {}, []
    with np.load(D01/'actions.npz', allow_pickle=False) as original:
        for init in (13, 14):
            group = models(init)
            old = original[f'{init}-bootstrap']
            runner.set_layout(old)
            matrices[f'{init}-old'] = old
            for seed, demand in states.items():
                obs = placement_state(boundary, old, demand)
                key = init*10000+seed
                gen = torch.Generator().manual_seed(key)
                eps = torch.stack([torch.randn(1852, generator=gen) for _ in range(PAIRS)])
                delta = .5*torch.cat((eps, -eps))
                v_only = delta.clone()
                v_only[:, :-896] = 0.
                noise = torch.cat((torch.zeros_like(delta[:1]), delta, v_only))
                trial = {}
                for name, actor in group.items():
                    mean = actor(obs)
                    if name == 'base':
                        common = mean[:-896]
                    require(torch.equal(common, mean[:-896]), 'Coverage channel changed')
                    latent = mean + noise
                    x = actor.decode(latent).numpy()
                    trial[name] = x
                    # Check the batch against the real one-proposal interface.
                    np.testing.assert_array_equal(x[0], actor.propose(obs).matrix.numpy())
                    draw = actor.propose(obs, generator=torch.Generator().manual_seed(key))
                    np.testing.assert_array_equal(x[1], draw.matrix.numpy())
                    if name == 'base':
                        for i, mode in enumerate(('mean', 'draw')):
                            np.testing.assert_array_equal(x[i], original[f'{init}-{seed}-{mode}'])
                    matrices[f'{init}-{seed}-{name}'] = x
                verify_inclusion(trial)
                for name, x in trial.items():
                    rates = demand.history[-1].sum(0)/H
                    full = x[1:1+2*PAIRS]
                    entry = dict(init=init, seed=seed, arm=name, key=key,
                                 copies=int(x[0].sum()), stage12=int(x[0, 12].sum()),
                                 holding=float(holding_cost(x[0])),
                                 switch=float(switch_cost(old, x[0])), prior=_supply(x[0], rates),
                                 full=explore(full), v_only=explore(x[1+2*PAIRS:]))
                    entry['full']['ratios'] = [_supply(mask, rates)['ratio'] for mask in full]
                    entry['full']['holding'] = [float(holding_cost(mask)) for mask in full]
                    records.append(entry)
    np.savez_compressed(out/'actions.npz', **matrices)
    save(out/'observations.json', records)
    return matrices, records


def summarize(records):
    def counts(rows, mode):
        all_counts = [n for row in rows for n in row[mode]['copies']]
        return dict(copies=stats(all_counts), at_floor=all_counts.count(28),
                    variable_states=sum(r[mode]['unique_counts'] > 1 for r in rows),
                    unique_counts=stats([r[mode]['unique_counts'] for r in rows]),
                    stages_varying=stats([len(r[mode]['stages_varying']) for r in rows]),
                    total_count_changes=sum(r[mode]['pair_count_changes'] for r in rows),
                    any_stage_changes=sum(r[mode]['pairs_with_stage_changes'] for r in rows),
                    per_stage_changes=np.sum([r[mode]['per_stage_changes'] for r in rows], axis=0).tolist())
    result = {}
    for arm in ARMS:
        rows = [r for r in records if r['arm'] == arm]
        ratios = [r['prior']['ratio'] for r in rows]
        draws = [v for r in rows for v in r['full']['ratios']]
        result[arm] = dict(copies=stats([r['copies'] for r in rows]),
                           at_floor=sum(r['copies'] == 28 for r in rows),
                           holding=stats([r['holding'] for r in rows]),
                           stage12=stats([r['stage12'] for r in rows]),
                           mean_over=sum(v > 1 for v in ratios), rho=stats(ratios),
                           draw_over=sum(v > 1 for v in draws), draw_rho=stats(draws),
                           full=counts(rows, 'full'), v_only=counts(rows, 'v_only'))
    return result


def physical(out, matrices, archived):
    lib, identity = build(out)
    save(out/'diagnostic_build.json', identity)
    results, cache = [], {}
    for seed in PHYSICAL:
        extra = []
        windows, _, plans = joint_windows(seed, H, days=(0,), continuation=extra)
        _, rows, n, _ = windows[0]
        cohort = sha(rows[:n].tobytes())
        continuation = sha(rows[n:].tobytes()+extra[0].tobytes())
        require(cohort == archived[seed]['cohort'] and continuation == archived[seed]['continuation'],
                'Unmatched physical stream')
        for init in (13, 14):
            old = matrices[f'{init}-old']
            for arm, index in ([(a, 0) for a in ARMS] + [('both', 1), ('both', PAIRS+1)]):
                mask = matrices[f'{init}-{seed}-{arm}'][index]
                matrix = sha(mask.tobytes())
                label = f'{init}-{seed}-{arm}-{index}'
                progress = []
                key = (cohort, continuation, matrix)
                if key in cache:
                    source, report = cache[key]
                else:
                    source = label
                    report = pf_replay(lib, np.ascontiguousarray(mask, dtype=np.uint8),
                                       rows, n, extra[0], H, aware=True, progress=progress)
                    cache[key] = (source, report)
                switch = float(switch_cost(old, mask))
                hold = float(holding_cost(mask))
                reward = system_reward(report['mean']/1000., hold, switch) if report['complete'] else None
                row = dict(label=label, seed=seed, init=init, arm=arm, index=index, source=source,
                           matrix=matrix, cohort=cohort, continuation=continuation,
                           copies=int(mask.sum()), observed=_supply(mask, plans[0]['observed_rps']),
                           hold=hold, switch=switch, reward=reward, outcome=report,
                           new_physical_seconds=progress[-1][0] if progress else 0)
                save(out/f'{label}.json', dict(**row, progress=progress))
                print(label, 'settled' if report['complete'] else report['reason'],
                      row['new_physical_seconds'], report['pending'], flush=True)
                results.append(row)
    save(out/'physical.json', results)
    return dict(conditions=len(results), unique=len(cache),
                settled=sum(r['outcome']['complete'] for r in results),
                seconds=sum(r['new_physical_seconds'] for r in results))


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--physical', action='store_true')
    args = parser.parse_args()
    out = args.output.resolve()
    require(out.is_relative_to(RESULTS.resolve()) and out != RESULTS.resolve(), 'Invalid output')
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    def git(*a):
        return subprocess.check_output(['git', *a], cwd=PROJECT, text=True).strip()
    start = time.monotonic()
    dirty = bool(git('status', '--porcelain', '--', 'main.py', 'agents', 'simulation',
                     'training', 'comparison', 'configs', 'tests', 'research/D02'))
    revision = git('rev-parse', 'HEAD')
    require(not (args.physical and dirty), 'Physical comparison requires a committed experiment')
    meta = dict(round='D02', sha=revision, branch=git('branch', '--show-current'),
                sources_dirty=dirty, python=sys.version, torch=torch.__version__, numpy=np.__version__,
                runtime=RUNTIME_IDENTITY, physical=args.physical, updates=0, pairs=PAIRS,
                arms=ARMS, sigma=.5, bias_std=.75, bias_seed='init XOR 0xD020',
                common_layout='D01 bootstrap per initialization', queue='empty',
                history_seconds=H*len(HISTORY), independent_histories=len(HISTORY))
    save(out/'identity.json', meta)
    d01 = json.loads((D01/'manifest.json').read_bytes())
    require(all(sha((D01/f).read_bytes()) == d01['files'][f]
                for f in ('bootstrap.npz', 'actions.npz', 'known.json')), 'D01 archive mismatch')
    reached = verify_support()
    boots = cold(out)
    save(out/'cold.json', boots)
    states, archived, inputs = histories()
    matrices, records = history_trials(out, states)
    report = summarize(records)
    save(out/'summary.json', report)
    gates = dict(fewer_floor_starts=all(boots['both'][k]['at_floor'] < boots['base'][k]['at_floor']
                                        for k in ('original', 'additional')),
                 extra_at_all_means=report['both']['at_floor'] == 0,
                 variable_with_coverage_fixed=report['both']['v_only']['variable_states'] == len(states)*2)
    print(json.dumps(gates), flush=True)
    receipt = physical(out, matrices, archived) if args.physical else dict(seconds=0)
    files = {p.name: sha(p.read_bytes()) for p in sorted(out.iterdir())
             if p.is_file() and p.suffix in ('.json', '.npz')}
    save(out/'manifest.json', dict(sha=revision, gates=gates, inputs=inputs, files=files,
                                  archived_reached=reached, physics=receipt,
                                  wall_seconds=time.monotonic()-start))
    print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main()
