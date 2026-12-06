"""Replay existing observations and run static EXP127 interface checks (zero GS)."""
import argparse
from dataclasses import replace
import gzip
import json
from pathlib import Path
import subprocess
import time
import tracemalloc

import numpy as np
import torch

from edge_d._engine.edge_rl.model import Arrival
from edge_d._engine.edge_rl.physics import Job, Request
from edge_d.placement import decode
from edge_d.replica_marginal import ConditionedReplicaScorer, ReplaySupport, frozen_s_probabilities
from edge_joint import adaptive_training as at
from edge_joint.adaptive_physics import PeriodSimulator
from edge_joint.matched_service import Learners
from edge_joint.placement_state import DispatchContext, counterfactual_s_observation
from edge_s.agent import resource_advantage
from scripts import exp126_audit as previous


BASE = 'db4a39ba0823bec4df59461041069140bc48ef8f'
FORMAL = Path('runs/results/comparison_evaluation/eight_scenarios/jobs')
PREVIOUS = Path('research/EXP126/evidence/audit.json')
ROOT = Path('runs/results/EXP127')


def static_panel(env, matrix, model, contexts_per_stage=2):
    """Engineering fixture only. Jobs are operands, never scheduled or advanced."""
    sim = PeriodSimulator(env, matrix, None, 0, model.version, collect=False)
    contexts, reference_actions = [], []
    decision = model.scheduler(np.random.default_rng(127), 0.)
    old_actions = model.actions
    try:
        for replica in range(contexts_per_stage):
            for group in (sim.cpu, sim.wired):
                for node, resource in enumerate(group):
                    if (node + replica) % 3 == 0:
                        resource.jobs[0] = Job((.015 + .15 * replica) * resource.capacity, 0., None)
                    else:
                        resource.jobs.clear()
            sim.inflight_cpu[:] = (np.arange(env.N) % 4) * replica * .3
            for service, chain in enumerate(env.w.c.services):
                positive = np.flatnonzero(env.w.node_demand()[:, service] > 0.)
                if not len(positive):
                    continue
                for stage_index, stage in enumerate(chain):
                    access = int(positive[(stage + replica) % len(positive)])
                    legal_prev = np.flatnonzero(matrix[chain[stage_index - 1]]) if stage_index else [access]
                    source = int(legal_prev[(stage + replica) % len(legal_prev)])
                    req = Request(replica * env.K + stage, Arrival(sim.now - .02, 0, access, service),
                                  index=stage_index, source=source)
                    obs, mask = sim.observation(req)
                    ctx = DispatchContext.capture(sim, req, obs)
                    rebuilt, rebuilt_mask = counterfactual_s_observation(env.w, ctx, matrix)
                    np.testing.assert_array_equal(rebuilt, obs)
                    np.testing.assert_array_equal(rebuilt_mask, mask)
                    contexts.append(ctx)
                    reference_actions.append(decision(obs, mask))
    finally:
        model.actions = old_actions
    assert sim.events == sim.decisions == 0 and not sim.heap
    probability, greedy = frozen_s_probabilities(model, np.stack([c.observation for c in contexts]), 0.)
    np.testing.assert_array_equal(greedy, reference_actions)
    np.testing.assert_array_equal(probability.argmax(1), reference_actions)
    return tuple(contexts)


def recorded_decisions(path):
    decisions = ties = inconsistent = 0
    stage_pairs, sources = set(), set()
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            legal = row['legal']
            nodes, q = map(list, zip(*row['legal_Q'], strict=True))
            if legal != sorted(set(legal)) or legal != nodes or not np.isfinite(q).all():
                raise AssertionError('Invalid recorded legal candidate list')
            best = max(q)
            chosen = legal[q.index(best)]
            inconsistent += row['node'] != chosen
            ties += q.count(best) > 1
            decisions += 1
            stage_pairs.add((row['service'], row['stage']))
            sources.add(row['source'])
    return dict(decisions=decisions, exact_ties=ties, recorded_argmax_mismatches=inconsistent,
                stage_pairs=len(stage_pairs), sources=len(sources), raw_observation_and_queue_present=False)


def replay_audit(agent, state, stage_count):
    rows = state['sreplay']['columns']
    obs, mask, actions = (rows[key].numpy() for key in ('obs', 'mask', 'action'))
    stages = np.rint(obs[:, 0, 11] * (stage_count - 1)).astype(int)
    support = ReplaySupport.from_columns(stages, mask, actions, stage_count)
    assert np.array_equal(mask, obs[..., 7] > .5) and mask[np.arange(len(actions)), actions].all()
    greedy_all, prior_difference = [], 0
    with torch.no_grad():
        for begin in range(0, len(obs), 256):
            block = obs[begin:begin + 256]
            _, greedy = frozen_s_probabilities(agent, block, 0.)
            x = torch.as_tensor(block)
            prior = resource_advantage(x, agent.config.latency_ref_seconds)
            expected = (agent.online(x) + prior).masked_fill(~(x[..., 7] > .5), -1e9)
            np.testing.assert_array_equal(greedy, expected.argmax(1).numpy())
            prior_difference += int((expected.argmax(1) != prior.masked_fill(~(x[..., 7] > .5), -1e9).argmax(1)).sum())
            greedy_all.extend(greedy.tolist())
    summary = dict(samples=len(actions), prior_enabled=agent.resource_q_prior, model_version=agent.version,
                   observed_versions=np.unique(rows['version'].numpy()).tolist(),
                   prior_only_disagreements=prior_difference,
                   frozen_vs_recorded_actions=int(np.count_nonzero(np.asarray(greedy_all) != actions)),
                   legal_counts=support.legal.tolist(), executed_counts=support.executed.tolist(),
                   source_nodes=np.unique(obs[..., 6].argmax(1)).tolist(),
                   covered_stages=np.unique(stages).tolist(),
                   chosen_observed_cpu_queue_range=np.quantile(np.expm1(obs[np.arange(len(obs)), actions, 16]),
                                                                 [0., .5, .95, 1.]).tolist())
    return support, summary


def fixture_audit(env, agent, support, cfg, row, reference):
    latent = np.asarray(reference['original_actor_latent'], dtype=np.float32)
    key = row['decoder_key']
    base = decode(env, latent[:8], key, True, include_optional=False, link_priced=True,
                  stage_controls=latent[8:].reshape(env.K, 3)).matrix
    assert at.matrix_hex(base) == reference['base_matrix']
    start = time.perf_counter()
    contexts = static_panel(env, base, agent)
    capture_seconds = time.perf_counter() - start
    old, old_time = previous.measured_decode(at.decode_placement, cfg, env, latent, key)
    marginal, marginal_time = previous.measured_decode(at.decode_placement,
        replace(cfg, d_decoder=at.MARGINAL_DECODER), env, np.r_[latent, 0.], key)
    assert at.matrix_hex(old.matrix) == reference['old_matrix']
    assert at.matrix_hex(marginal.matrix) == reference['new_matrix']
    cfg127 = replace(cfg, d_decoder=at.S_CONDITIONED_DECODER)
    cfg127zero = replace(cfg, d_decoder=at.S_CONDITIONED_ZERO_DECODER)
    report = {}
    args = dict(s_agent=agent, s_contexts=contexts, s_support=support)
    new, new_time = previous.measured_decode(at.decode_placement, cfg127, env, np.r_[latent, 0.],
                                             key, s_report=report, **args)
    quiet = at.decode_placement(cfg127zero, env, np.r_[latent, 0.], key, **args)
    no_context = at.decode_placement(cfg127, env, np.r_[latent, 0.], key, s_agent=agent)
    np.testing.assert_array_equal(quiet.matrix, old.matrix)
    np.testing.assert_array_equal(no_context.matrix, old.matrix)
    assert new.matrix.shape == (28, 32) and new.matrix.dtype == bool and new.matrix.any(1).all()
    assert np.all(new.matrix.T @ env.spec <= env.capacity + 1e-8) and new.matrix[base].all()
    assert old_time['original_LP'] == marginal_time['original_LP'] == new_time['original_LP']
    assert old_time['original_MILP'] == marginal_time['original_MILP'] == new_time['original_MILP']
    tracemalloc.start()
    at.decode_placement(cfg127, env, np.r_[latent, 0.], key, **args)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    valid = [r for r in report['candidates'] if r['estimated_reward'] is not None]
    assert valid
    for r in valid:
        if not r['changed_contexts']:
            assert r['chosen_probability'] == r['solo_saving'] == r['cpu_saving'] == r['link_saving'] == 0.
    return dict(legacy=old_time, exp126=marginal_time, exp127=new_time, capture_seconds=capture_seconds,
                python_traced_peak_bytes=peak, observations_rebuilt=len(contexts),
                exp127_vs_legacy_hamming=int((new.matrix != old.matrix).sum()),
                exp127_vs_exp126_hamming=int((new.matrix != marginal.matrix).sum()),
                copies=[int(x.matrix.sum()) for x in (old, marginal, new)],
                zero_origin_matches_legacy=True, missing_context_matches_legacy=True,
                evaluated=len(valid), no_greedy_change=sum(not r['changed_contexts'] for r in valid),
                chooses_added_replica=sum(r['chosen_probability'] > 0. for r in valid),
                exp127_matrix=at.matrix_hex(new.matrix), audit=report)


def restore(seed, root):
    source = Learners(seed, arm='multi', s_conditioned_replicas=True, zero_origin_strength=True)
    weight = source.d.strength.weight
    source.dopt.state[weight].update(step=torch.tensor(3.), exp_avg=torch.full_like(weight, .25),
                                    exp_avg_sq=torch.full_like(weight, .125))
    path = root / 'restore_fixture.pt'
    torch.save(source.state(), path)
    state = torch.load(path, map_location='cpu', weights_only=False)
    restored = Learners(seed, arm='multi', s_conditioned_replicas=True, zero_origin_strength=True)
    restored.restore(state)
    assert restored.hashes() == source.hashes()
    for name, tensor in source.dopt.state[weight].items():
        assert torch.equal(tensor, restored.dopt.state[restored.d.strength.weight][name])
    np.testing.assert_array_equal(restored.drng.normal(size=93), source.drng.normal(size=93))
    np.testing.assert_array_equal(restored.srng.normal(size=17), source.srng.normal(size=17))
    blocked = []
    for flags in ({}, dict(replica_marginal=True), dict(s_conditioned_replicas=True)):
        try:
            Learners(seed, arm='multi', **flags).restore(state)
        except ValueError as error:
            assert 'decoder contract' in str(error)
            blocked.append(flags)
        else:
            raise AssertionError('Checkpoint contract allowed mixing modes')
    z = source.d.mean_from_features(torch.ones(28, 32, 39))
    logp = torch.distributions.Normal(z, source.cfg.sigma).log_prob(z.detach() + .25).sum()
    grads = torch.autograd.grad(logp, tuple(source.d.strength.parameters()))
    return dict(checkpoint=path.as_posix(), sha256=previous.sha(path), rejected_contracts=blocked,
                d_s_rng_equal=True, optimizer_state_equal=True, actor_mean_dim=len(z),
                zero_origin_mean=float(z[-1].detach()), score_gradient_norm=float(
                    torch.cat([g.detach().flatten() for g in grads]).norm()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--label', default='verified')
    args = parser.parse_args()
    if not args.label.isalnum():
        raise ValueError('Expected an alphanumeric label')
    root = ROOT / args.label
    root.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    previous.ROOT = root
    baseline = previous.load_json(PREVIOUS)
    protocol = previous.load_json(previous.EXP115 / 'protocol.json')
    def protected():
        result = previous.protected_inputs(protocol)
        files = [PREVIOUS, PREVIOUS.parent.parent / 'AI_RESEARCH_REVIEW.md']
        files.extend(FORMAL / f'baseline.proposed.{seed}' / 'decisions.jsonl.gz' for seed in previous.SEEDS)
        result.update({p.as_posix(): previous.sha(p) for p in files})
        return result
    before = protected()
    assert all(before[p] == sha for p, sha in baseline['source_SHA256'].items())
    historical = previous.historical('local_artifact_index.json')
    results, real_observations, failures = [], {}, []
    for seed in previous.SEEDS:
        learner = Learners(seed, arm='multi')
        prefix = previous.EXP115 / 'multi' / f'seed{seed}'
        checkpoint = torch.load(prefix / 'models/last.pt', map_location='cpu', weights_only=False)
        learner.s.load_state_dict(checkpoint['state']['s'])
        support, summary = replay_audit(learner.s, checkpoint['state'], 28)
        real_observations[seed] = dict(train_replay=summary, evaluation=recorded_decisions(
            FORMAL / f'baseline.proposed.{seed}' / 'decisions.jsonl.gz'))
        stored = previous.load_json(prefix / 'episodes/test.0.last.json')
        env = previous.setup_world(stored['case'], protocol)
        for period in range(1, max(previous.PERIODS) + 1):
            if period > 1:
                env.w.advance()  # Revealed-demand plan only.
            env.w.t = (period - 1) * 24.
            if period not in previous.PERIODS:
                continue
            row = stored['rows'][period - 1]
            env.old = previous.matrix(row['old_matrix'])
            ref = next(x for x in baseline['decoder_cases'] if (x['seed'], x['period']) == (seed, period))
            results.append(dict(seed=seed, period=period, **fixture_audit(env, learner.s, support, learner.cfg, row, ref)))
            for old in baseline['historical_interventions']:
                if (old['seed'], old['period']) != (seed, period):
                    continue
                path = f'snapshots/replica.{seed}.p{period}.pkl'
                assert not (Path('runs/results/EXP122') / path).exists(), 'Review restored case snapshots separately'
                stage, node = old['stage'], old['node']
                estimator = ConditionedReplicaScorer(env, (), env.w.node_demand(), learner.s, support=support)
                failures.append(dict(seed=seed, period=period, stage=stage, node=node,
                    missing_snapshot=dict(path=path, **historical['snapshots'][path]),
                    status=estimator.availability(stage), forecast_saving=None, forecast_reward=None,
                    historical_eps_zero_action_probabilities=None, fallback='EXP116 optional score',
                    replay_legal=int(support.legal[stage, node]), replay_executed=int(support.executed[stage, node]),
                    old_forecast=old['proxy_ADD'], old_affected_window=old['historical_DELETE']['1']['difference']))
    state_recovery = restore(previous.SEEDS[0], root)
    assert protected() == before
    cost_ratio = float(np.median([r['exp127']['seconds'] for r in results]) /
                       np.median([r['exp126']['seconds'] for r in results]))
    clean = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    modified = subprocess.check_output(['git', 'diff', '--name-only', BASE, '--',
                                       'edge_d', 'edge_s', 'edge_joint', 'scripts', 'tests'], text=True).splitlines()
    code_sha = {name:previous.sha(Path(name)) for name in sorted(set(modified) | {
        Path(__file__).relative_to(Path.cwd()).as_posix(), 'tests/test_exp127_s_response.py'})}
    data = dict(base_commit=BASE, checkout_commit=clean, code_sha256=code_sha, physics_GS=0, optimizer_steps=0,
                protected_sha256=before, formal_and_replay=real_observations, fixture_runs=results,
                historical_negative_cases=failures, state_recovery=state_recovery,
                qualification=dict(real_complete_contexts=0, wall_ratio_to_exp126=cost_ratio,
                                   within_fivefold_cost=cost_ratio <= 5., physical_validation_ready=False))
    (root / 'audit.json').write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps(dict(fixtures=len(results), historical_fallbacks=len(failures), cost_ratio=cost_ratio,
                          physics_GS=0, optimizer_steps=0)))


if __name__ == '__main__':
    main()
