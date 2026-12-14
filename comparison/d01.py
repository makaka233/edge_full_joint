"""Zero-GS acceptance for D01. Only the demand generator replays known histories."""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import itertools
import json
import math
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import torch

from agents.deployment.actor import DeploymentActor, DeploymentCritic
from agents.deployment.parallel import ParallelPlacement
from agents.timing.policy import Timing74
from comparison.physical import _d_history, _supply
from simulation.demand import H
from simulation.environment import Runner, RUNTIME_IDENTITY
from simulation.native.paths import PROJECT, RESULTS
from simulation.reward import legal, system_reward
from simulation.topology import placement_state, timing_observation
from training.deployment import (
    CohortCredit, Pair, joint_losses, pair_loss, paired_proposals, phase, submit,
)


def require(test, message):
    if not test:
        raise ValueError(message)


def inverse_example(mask, decoder):
    """Construct a latent witnessing reachability, exclusively for offline tests."""
    rows, cols = mask.shape
    home = mask.argmax(1)
    shared = np.bincount(home, minlength=cols)[home] >= 2
    u = np.full((rows, cols), -3.)
    for i in np.flatnonzero(shared):
        u[i, home[i]] = 3.
    beta = np.zeros(cols)
    for i in np.flatnonzero(~shared):
        beta[home[i]] = (rows+1)*(rows-int(decoder.group_id[i])) - i
    return np.r_[u.ravel(), -np.arange(rows), beta, np.where(mask, 2., -2.).ravel()]


def verify_support():
    small = ParallelPlacement([[2, 2], [1, 1], [1, 1]], [[3, 3], [2, 2], [1, 1]])
    candidates = np.array(list(itertools.product((False, True), repeat=9))).reshape(-1, 3, 3)
    fitted = (candidates.transpose(0, 2, 1) @ small.stage.numpy() <= small.node.numpy()).all((1, 2))
    valid = candidates[candidates.any(2).all(1) & fitted]
    full = ParallelPlacement()
    archive = RESULTS / 'D_TRANSFER_20261214/run02/actions.npz'
    with np.load(archive, allow_pickle=False) as data:
        prior = np.unique(np.stack([data[k] for k in data.files]), axis=0)
    require(all(legal(x) for x in prior), 'Invalid archived matrix')
    for decoder, targets in ((small, valid), (full, prior)):
        z = torch.tensor(np.stack([inverse_example(x, decoder) for x in targets]))
        np.testing.assert_array_equal(decoder(z).numpy(), targets)
    rng = torch.Generator().manual_seed(101)
    draws = [torch.full((1, full.width), x) for x in (-1., 0., 1.)]
    for scale in (.01, .5, 1., 10.):
        draws.extend([scale*torch.randn(64, full.width, generator=rng) for _ in range(16)])
    for z in draws:
        masks = full(z)
        require(all(legal(x) for x in masks.numpy()), 'Storage or coverage failure')
        require(torch.equal(masks[0], full(z[0])), 'Batch-dependent placement')
    return dict(enumerated=len(candidates), legal_and_reached=len(valid),
                archived_and_reached=len(prior), archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                legal_random_and_ties=sum(map(len, draws)), hosts_by_class=full.groups.sum(1).tolist())


def verify_gradient():
    # Only V[0,1] varies. Host zero is the sole witness. The second copy
    # has expectation Phi(mu/sigma), whose derivative is known analytically.
    decoder = ParallelPlacement([[1, 1]], [[1, 1], [1, 1]])
    n, sigma, mu = 65536, .5, .25
    mean = torch.tensor([-2., -2., 0., 1., -1., 0., mu], dtype=torch.double, requires_grad=True)
    noise = torch.zeros((n, decoder.width), dtype=mean.dtype)
    noise[:, -1] = torch.special.ndtri((torch.arange(n, dtype=mean.dtype)+.5)/n)
    a, b = [decoder(mean.detach()+sign*sigma*noise) for sign in (1, -1)]
    pair = Pair(mean.detach(), noise, sigma, a, b)
    loss = pair_loss(mean, pair, a[:, 0, 1], b[:, 0, 1])
    actual = -float(torch.autograd.grad(loss, mean)[0][-1])
    exact = math.exp(-.5*(mu/sigma)**2)/(sigma*math.sqrt(2*math.pi))
    require(abs(actual-exact) < 5e-5, 'Incorrect antithetic gradient')
    return dict(quadrature=n, estimate=actual, analytic=exact, error=abs(actual-exact))


def verify_credit():
    # Fixed synthetic events span multiple GS, an empty cohort and settlement.
    gamma = .99
    ledger = CohortCredit(3, gamma)
    arrivals = np.array([1., H-.5, 2*H-1., 2*H-.25])
    ends = np.array([2., H+1., 3*H+3., 2*H+2.])
    owners = (arrivals//H).astype(int)
    costs = [.17, .4, .2, 0.]
    credits = []
    for k, cost in enumerate(costs):
        now = (k+1)*H
        rows = []
        for u in range(min(3, k+1)):
            m = owners == u
            done, active = m & (ends <= now), m & (ends > now)
            rows.append([m.sum(), active.sum(), (ends-arrivals)[done].sum(), (now-arrivals)[active].sum()])
        credits.append(ledger.record(k, rows, cost))
    raw = [system_reward(float((ends-arrivals)[owners == i].mean()) if (owners == i).any() else 0., costs[i])
           for i in range(3)]
    error = abs(sum(x*gamma**k for k, x in enumerate(raw)) -
                sum(x*gamma**k for k, x in enumerate(credits)))
    require(ledger.settled and error < 1e-9, 'Credit does not telescope')
    return dict(synthetic_raw=raw, credits=credits, error=error)


def initial_state(runner):
    demand = SimpleNamespace(history=[], macro_time=0, period=1)
    return placement_state(runner, np.zeros((28, 32), bool), demand)


def verify_actor():
    torch.manual_seed(13)
    actor, joint = DeploymentActor(), DeploymentCritic()
    fixed = DeploymentCritic(independent=True)
    runner = Runner()
    empty = initial_state(runner)
    boot = submit(runner, None, actor.propose(empty))
    require(boot.joint_sample is None, 'Deterministic bootstrap received actor credit')
    old = boot.layout
    counts = torch.randint(0, 3000, (84, 32, 10), generator=torch.Generator().manual_seed(5))
    obs = replace(empty, counts=counts.float(), old=torch.tensor(old).float())
    mean = actor(obs)
    require(mean.shape == (1852,), 'Incorrect latent dimension')
    require(not torch.equal(mean, actor(replace(obs, counts=obs.counts.flip(0)))),
            'Temporal order has no effect')
    before = torch.random.get_rng_state()
    gen = torch.Generator().manual_seed(25)
    sample = actor.propose(obs, generator=gen)
    replay = actor.propose(obs, generator=torch.Generator().manual_seed(25))
    require(torch.equal(replay.latent, sample.latent) and torch.equal(before, torch.random.get_rng_state()),
            'Exploration stream not isolated')
    keep = submit(runner, old, sample, lambda _: 'KEEP')
    switch = submit(runner, old, sample, lambda _: 'REDEPLOY')
    same = submit(runner, switch.layout, sample, lambda _: 'REDEPLOY')
    require(not keep.changed and switch.changed and not same.changed, 'Invalid change flag')
    require(all(x.joint_sample is sample for x in [keep, switch, same]), 'Lost joint sample')
    require(runner.time == 0 and not runner.cohort_ages(3).any(), 'Physical execution during P0')
    value = joint(obs)
    actor_loss, value_loss = joint_losses(mean, keep, value, -3.)
    actor_loss.backward()
    require(all(p.grad is None for p in joint.parameters()), 'Baseline leaked gradient')
    value_loss.backward()
    fixed(obs, sample.matrix).backward()
    for model in (actor, joint, fixed):
        require(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()),
                'Disconnected or non-finite gradient')
    pair = paired_proposals(actor, obs, gen)
    direction = torch.autograd.grad(pair_loss(mean, pair, 2., -1.), mean)[0]
    torch.testing.assert_close(direction, -3*pair.noise)
    schedule = [phase(p) for p in range(168)]
    clocks = {key: sum(row[key] for row in schedule) for key in schedule[0]}
    require(clocks == dict(bootstrap=1, propose=105, timing=84, synchronize=42), 'Invalid clocks')
    return dict(dim=mean.numel(), parameters={k: sum(p.numel() for p in model.parameters())
                for k, model in [('actor', actor), ('joint', joint), ('independent', fixed)]},
                clocks=clocks, history_length=84, seed=13, submitted=keep.candidate_id,
                physical_readback=hashlib.sha256(runner.read_layout().tobytes()).hexdigest(),
                actions=[x.action for x in (keep, switch, same)], finite_gradients=True)


def contention(decoder, sample):
    """Account for all non-witness cells. This diagnostic cannot change a matrix."""
    witness, scores = decoder._scores(sample.latent)
    optional = (scores > 0) & ~witness
    # Storage occupied by all higher-or-equal scores alone. Remaining
    # rejections arise from the fractional contribution of lower scores.
    full = (scores.T[:, None, :] >= scores.T[:, :, None]).double() @ decoder.stage
    over = (full > decoder.node[:, None, :] + 1e-9).any(-1).T
    extra = ~witness & sample.matrix
    require(not (extra & over).any(), 'Accepted an overfull prefix')
    return dict(positive=int(optional.sum()), higher_or_tied=int((optional & over).sum()),
                fractional=int((optional & ~over & ~extra).sum()), accepted=int(extra.sum()))


def cold_check(out):
    """Post-hoc replication of the sparsity finding. No selection or fitting."""
    obs = initial_state(Runner())
    rows, matrices = [], []
    for init in range(64):
        torch.manual_seed(init)
        actor = DeploymentActor()
        proposal = actor.propose(obs)
        x = proposal.matrix.numpy()
        require(legal(x), 'Illegal bootstrap')
        rows.append(dict(init=init, replicas=int(x.sum()), **contention(actor.decode, proposal)))
        matrices.append(x)
    np.savez_compressed(out/'bootstrap.npz', matrices=np.stack(matrices))
    return dict(post_hoc=True, exactly_one_per_stage=sum(x['replicas'] == 28 for x in rows),
                distinct=len({x.tobytes() for x in matrices}), records=rows)


def regression(out):
    """Known previous counts, zero queue fixture. No next arrivals provided to D."""
    root = RESULTS/'D_DECISION_20261214'
    proof = json.loads((root/'verification.json').read_bytes())
    histories, inputs, records, matrices, starts = {}, {}, [], {}, {}
    for seed in (7401, 7402, 7403, 8401, 8402, 8403):
        name = f'run01/eval-{seed}.json'
        data = (root/name).read_bytes()
        inputs[name] = hashlib.sha256(data).hexdigest()
        require(inputs[name] == proof['files'][name], 'Mismatched archived inputs')
        plan = json.loads(data)['plan']
        histories[seed] = _d_history(seed, plan)
    for init in (13, 14):
        torch.manual_seed(init)
        actor, timing, runner = DeploymentActor(), Timing74(), Runner()
        initial = actor.propose(initial_state(runner))
        boot = submit(runner, None, initial).layout
        starts[init] = contention(actor.decode, initial)
        matrices[f'{init}-bootstrap'] = boot
        for seed, history in histories.items():
            # A fixture at a synthetic boundary, never set a native clock manually.
            boundary = SimpleNamespace(time=H, read_layout=runner.read_layout,
                                       physical_snapshot=runner.physical_snapshot)
            obs = placement_state(boundary, boot, history)
            key = init*10000+seed
            for mode, rng in [('mean', None), ('draw', torch.Generator().manual_seed(key))]:
                sample = actor.propose(obs, generator=rng)
                x = sample.matrix.numpy()
                require(legal(x), 'Invalid actor output')
                ident = hashlib.sha256(x.tobytes()).hexdigest()
                def decide(candidate):
                    require(ident == hashlib.sha256(candidate.tobytes()).hexdigest(), 'T saw different bits')
                    features = timing_observation(runner, boot, candidate, history, None, None, 1, 1)
                    with torch.no_grad():
                        return ('KEEP', 'REDEPLOY')[int(timing(torch.tensor(features)).argmax())]
                decision = submit(runner, boot, sample, decide)
                runner.set_layout(boot)
                matrices[f'{init}-{seed}-{mode}'] = x
                prior = _supply(x, history.history[-1].sum(0)/H)
                records.append(dict(init=init, seed=seed, mode=mode, copies=int(x.sum()),
                                    stage12=int(x[12].sum()), prior=prior, timing=decision.action,
                                    competition=contention(actor.decode, sample),
                                    candidate=ident, noise_key=key if rng else None))
        require(runner.time == 0 and runner.allocated_arrivals == 0, 'P0 advanced physics')
    np.savez_compressed(out/'actions.npz', **matrices)
    return dict(inputs=inputs, demand_seconds=H*len(histories), physical_seconds=0,
                queue='empty synthetic boundary', bootstrap=starts, records=records)


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument('--output', type=Path, required=True)
    out = parser.parse_args().output.resolve()
    require(out.is_relative_to(RESULTS.resolve()) and out != RESULTS.resolve(), 'Invalid output')
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    def git(*args):
        return subprocess.check_output(['git', *args], cwd=PROJECT, text=True).strip()
    meta = dict(round='D01', sha=git('rev-parse', 'HEAD'), branch=git('branch', '--show-current'),
                sources_dirty=bool(git('status', '--porcelain', '--', 'main.py', 'agents', 'simulation',
                                       'training', 'comparison', 'configs', 'tests')),
                torch=torch.__version__, numpy=np.__version__, python=sys.version,
                physical_seconds=0, updates=0, runtime=RUNTIME_IDENTITY)
    def save(name, data):
        (out/name).write_text(json.dumps(data, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    save('identity.json', meta)
    report = dict(support=verify_support(), gradient=verify_gradient(),
                  credit=verify_credit(), network=verify_actor())
    save('checks.json', report)
    save('known.json', regression(out))
    save('cold.json', cold_check(out))
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.iterdir())}
    status = 'DEVELOPMENT_CHECKS' if meta['sources_dirty'] else 'P0_PASS'
    save('manifest.json', dict(sha=meta['sha'], files=files, status=status))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
