"""Replay one registered sample-versus-mean deployment pair on the frozen physical engine."""
import argparse
import gzip
import json
import re
from dataclasses import replace
from pathlib import Path

import cloudpickle
import numpy as np
import torch

from edge_joint import adaptive_training as training, experiment, matched_service as service
from edge_joint import physical_checkpoint as physical, runtime as core, timing_physics as timing
from edge_joint.adaptive_physics import capacity_ok
from edge_joint.checkpoint_io import atomic
from edge_joint.lifecycle_learning import PlannedPlacementPolicy
from edge_joint.runtime_io import file_lock
from edge_s.agent import SchedulingAgent
from scripts.exp118_audit import min_utilization


ROOT = Path('runs/results/EXP120')
HORIZONS = (1, 4, 12)
MAX_PROBE_GS = 336


def allocation(probe):
    opening = probe['opening']
    if not isinstance(opening, int) or not 2 <= opening <= probe['case']['slots'] - max(HORIZONS):
        raise ValueError('The paired opening requires an existing state and 13 ordinary windows')
    return opening - 1 + 2 * (max(HORIZONS) + 1)


def _from_checkpoint(path, container, key, cls, **kwargs):
    payload = torch.load(path, map_location='cpu', weights_only=False)
    model = cls(**kwargs)
    model.load_state_dict(payload[container][key])
    return model, payload


def _layout(cfg, env, latent, decoder_key):
    placement = training.decode_placement(cfg, env, latent.numpy(), decoder_key)
    matrix = placement.matrix
    if matrix.shape != (28, 32) or not matrix.any(axis=1).all() or not capacity_ok(matrix, env.spec, env.capacity):
        raise ValueError('The registered latent decode violates physical placement constraints')
    return matrix, bool(placement.coverage_fallback)


def _prepare(env, sim, period, matrix):
    env.w.t = (period - 1) * 24
    if sim is not None:
        env.old = sim.deployment.copy()
        sim.refresh_pressure()
    return dict(candidate=matrix, x=None, audit=None, demand=env.w.node_demand(), decode_seconds=0.)


def _layout_summary(env, matrix, demand):
    occupancy = matrix.T @ env.spec
    work = demand.sum(axis=0)[env.w.stage_service] * env.w.stages[:, 0]
    capacity = env.w.nodes[:, 0]
    rho, singleton = min_utilization(training.matrix_hex(matrix), capacity, work)
    replicas = matrix.sum(axis=1)
    stage_cpu = matrix @ capacity
    return dict(matrix=training.matrix_hex(matrix), replicas=int(matrix.sum()),
                stage_replicas=replicas.astype(int).tolist(), node_ram=occupancy[:, 0].tolist(),
                node_ssd=occupancy[:, 1].tolist(), stage_eligible_cpu=stage_cpu.tolist(),
                node_equal_split_cpu_utilization=(((work / replicas) @ matrix) / capacity).tolist(),
                max_stage_cpu_utilization=float((work / stage_cpu).max()),
                min_shared_cpu_utilization=rho, singleton_stages=singleton)


def _requests(cohort):
    return [dict(id=int(r.id), user=int(r.arrival.user), arrival=float(r.arrival.time), service=int(r.arrival.service),
                 access=int(r.arrival.access), finish=None if r.finish is None else float(r.finish)) for r in cohort]


def _write_ledger(path, rows):
    def write(handle):
        with gzip.GzipFile(fileobj=handle, mode='wb', mtime=0) as archive:
            for row in rows:
                archive.write((json.dumps(row, separators=(',', ':'), allow_nan=False) + '\n').encode())

    atomic(path, write)


def _summarize(rows, request_ledger):
    deadline = rows[-1]['score_deadline']
    admitted = [r for r in request_ledger if r['arrival'] < rows[-1]['end']]
    completed = [r['finish'] - r['arrival'] for r in admitted if r['finish'] is not None and r['finish'] <= deadline]
    scored_complete = [v for row in rows for v in row['completed_delays']]
    penalty = [v for row in rows for v in row['penalized_delays']]
    n = len(admitted)
    if n != len(penalty) or n != sum(r['requests'] for r in rows):
        raise ValueError('The horizon request denominators do not reconcile')
    reward = [r['reward_raw'] for r in rows]
    holding = sum(r['holding_cost'] for r in rows)
    initial = sum(r['switch_cost'] for r in rows if r['action'] == 'BOOTSTRAP')
    switch = sum(r['switch_cost'] for r in rows if r['action'] != 'BOOTSTRAP')
    censored = sum(r['censored'] for r in rows)
    if len(scored_complete) + censored != n:
        raise ValueError('The deadline-censored and on-time completion counts do not reconcile')
    def mean(values):
        return float(np.mean(values)) if values else None

    def percentile(values, p):
        return float(np.quantile(values, p)) if values else None

    return dict(requests=n, completed=len(completed), scored_completed=len(scored_complete),
                task_e2e=mean(completed), scored_completed_e2e=mean(scored_complete), task_penalized=mean(penalty),
                p95=percentile(penalty,.95), p99=percentile(penalty,.99), completed_p99=percentile(completed,.99),
                reward_sum=sum(reward), reward=float(np.mean(reward)), holding=holding, initial=initial, switch=switch,
                total=holding+initial+switch, censored=censored, dropped=sum(r['drops'] for r in rows),
                severe=sum(x <= -20 for x in reward), worst_reward=min(reward), cpu_peak=max(r['cpu_backlog'] for r in rows),
                link_peak=max(r['link_backlog'] for r in rows), boundary_inflight=rows[-1]['backlog_out'],
                unfinished_at_horizon_cutoff=n-len(completed), terminal=None, settled_at_micro=deadline)


def _model_fingerprint(d, scheduler, gate):
    return core.digest_state((d.state_dict(), scheduler.state_dict(), gate.state_dict()))


def _run(root, protocol, probe, result_dir):
    started = core.now()
    case, opening = probe['case'], probe['opening']
    expected = allocation(probe)
    d_path = Path(probe['checkpoint'])
    s_path = Path(probe['scheduler_checkpoint'])
    if not d_path.resolve().is_relative_to(root.resolve()):
        raise ValueError('A probe D checkpoint must come from EXP120')
    d_sha, s_sha = core.sha(d_path), core.sha(s_path)
    checkpoint_gs = probe.get('checkpoint_gs', 336)
    receipt_path = d_path.parents[1]/f'checkpoint.{checkpoint_gs}.json'
    receipt_sha = core.sha(receipt_path)
    if core.read(receipt_path)['sha256'] != d_sha:
        raise ValueError('The trained D checkpoint differs from its lane receipt')
    if s_sha != probe['scheduler_sha256']:
        raise ValueError('The mature read-only scheduler differs from its registered identity')
    if 'checkpoint_sha256' in probe and d_sha != probe['checkpoint_sha256']:
        raise ValueError('The probe D checkpoint differs from its registered identity')

    experiment.set_root(root)
    service.install('multi')
    seed = probe.get('train_seed', case['seed'])
    cfg = replace(core.settings(seed), freeze_ds=True)
    d, d_payload = _from_checkpoint(d_path, 'learner', 'd', PlannedPlacementPolicy)
    d_state = d_payload['learner']
    if d_state['format'] != 'EXP120.D.v1':
        raise ValueError('The probe requires an EXP120 D-only checkpoint')
    if d_payload['training_gs'] != checkpoint_gs or d_state['training_gs'] != checkpoint_gs:
        raise ValueError(f'Expected a completed GS{checkpoint_gs} D checkpoint')
    if d_payload['source_commit'] != protocol['source_commit']:
        raise ValueError('The source commit of the D checkpoint differs from the probe protocol')
    if d_state['seed'] != seed:
        raise ValueError('The probe D checkpoint has the wrong training seed')
    if 'arm' in probe and d_payload['arm'] != probe['arm']:
        raise ValueError('The probe D checkpoint has the wrong training arm')
    if d_state.get('s_source_sha256') != s_sha:
        raise ValueError('The D checkpoint was trained with a different read-only scheduler')
    scheduler, _ = _from_checkpoint(s_path, 'state', 's', SchedulingAgent, seed=seed,
                                    resource_q_prior=cfg.s_resource_q_prior)
    gate = training.Gate()
    for module in (d, scheduler.online, scheduler.target, gate):
        module.eval().requires_grad_(False)
    model = (cfg, d, scheduler, gate)
    before = _model_fingerprint(d, scheduler, gate)
    s_calls = scheduler.actions

    env = service.world(case, protocol['candidate'])
    ctx = timing.context()
    sim = None
    count = 0

    def step(arm, period, env, sim, ctx, target, action):
        nonlocal count
        if count >= expected:
            raise ValueError('The probe reached its registered physical budget')
        prepared = _prepare(env, sim, period, target)
        count += 1
        attempt = dict(index=count, arm=arm, period=period)
        core.append(result_dir/'attempts.jsonl', dict(**attempt, start=True))
        sim, row, cohort = timing.step(env, sim, ctx, period, case, model, prepared, action)
        core.append(result_dir/'attempts.jsonl', dict(**attempt, start=False, events=row['events']))
        return sim, row, cohort

    with torch.no_grad():
        _prepare(env, None, 1, None)
        initial, _ = _layout(cfg, env, d(env), case['decoder'])
        for period in range(1, opening):
            sim, _, _ = step('prefix', period, env, sim, ctx, initial, int(period == 1))

        prepared = _prepare(env, sim, opening, None)
        physical_key = physical.physical_fingerprint(env, sim, ctx)
        scenario_snapshot = cloudpickle.dumps((env, sim, ctx), protocol=5)
        prefix_s_calls = scheduler.actions
        mean = d(env)
        innovation = np.random.default_rng(probe['latent_seed']).normal(size=mean.shape)
        sample = mean + cfg.sigma * torch.as_tensor(innovation, dtype=mean.dtype)
        latents = {'mean': mean, 'sample': sample}
        arms, matrices = {}, {}

        for arm, latent in latents.items():
            env, sim, ctx = cloudpickle.loads(scenario_snapshot)
            scheduler.actions = prefix_s_calls
            if physical.physical_fingerprint(env, sim, ctx) != physical_key:
                raise ValueError('A paired branch did not restore the same physical opening')
            matrix, fallback = _layout(cfg, env, latent, case['decoder'])
            if physical.physical_fingerprint(env, sim, ctx) != physical_key:
                raise ValueError('Layout decoding mutated the branch opening')
            matrices[arm] = matrix
            layout = _layout_summary(env, matrix, prepared['demand'])
            prior = [r for r in sim.requests if (opening - 2) * 24 <= r.arrival.time < (opening - 1) * 24]
            rows, requests = [], []
            for period in range(opening, opening + max(HORIZONS) + 1):
                sim, row, cohort = step(arm, period, env, sim, ctx, matrix, int(period == opening))
                if not np.array_equal(sim.deployment, matrix):
                    raise ValueError('The active deployment changed inside a held branch')
                rows.append((row, cohort))
                requests.extend(cohort)

            recorded = _requests(requests)
            identity = core.fp([[r[k] for k in ('id', 'user', 'arrival', 'service', 'access')] for r in recorded])
            _write_ledger(result_dir/f'requests.{arm}.jsonl.gz', recorded)
            settled = []
            for row, cohort in rows[:-1]:
                timing.settle(env, row, cohort)
                work = np.asarray(row['demand_by_service'])[env.w.stage_service] * env.w.stages[:, 0]
                rho, _ = min_utilization(row['active_matrix'], env.w.nodes[:, 0], work)
                row.update(min_cpu_utilization=rho, cpu_backlog=sum(x['work_pending'] for x in row['cpu']),
                           link_backlog=sum(x['work_pending'] for x in row['wired']))
                settled.append(row)
            fields = ('period', 'score_deadline', 'reward_raw', 'requests', 'completed', 'censored', 'drops',
                      'e2e_completed', 'e2e_penalized', 'p99', 'holding_cost', 'switch_cost', 'backlog_out',
                      'cpu_backlog', 'link_backlog', 'min_cpu_utilization', 'active_replicas')
            prior_metrics = training.request_metrics(prior, (opening - 1) * 24 + env.tail, env.failure_penalty)
            arms[arm] = dict(**layout, latent=latent.tolist(), decoder_fallback=fallback, request_identity=identity,
                             horizons={str(h): _summarize(settled[:h], recorded) for h in HORIZONS},
                             previous_cohort={k: prior_metrics[k] for k in ('requests', 'censored', 'e2e_penalized')},
                             rows=[{k: r[k] for k in fields} for r in settled])

    scheduler.actions = s_calls
    if _model_fingerprint(d, scheduler, gate) != before:
        raise ValueError('Frozen D or S weights or optimizer state changed during the probe')
    if arms['mean']['request_identity'] != arms['sample']['request_identity'] or count != expected:
        raise ValueError('The two branch request ledgers or the physical budget do not match')
    d_mean, d_sample = arms['mean'], arms['sample']
    delta = matrices['sample'].astype(int) - matrices['mean'].astype(int)
    return dict(name=probe['name'], case=case, opening=opening, physical_gs=count, seeded_draws=1,
                latent_seed=probe['latent_seed'], source_d_sha256=d_sha, source_s_sha256=s_sha,
                source_d_receipt_sha256=receipt_sha,
                decoder_key=case['decoder'], sigma=cfg.sigma, state=physical_key, new_gradients=0,
                hamming=int(np.count_nonzero(delta)), replica_difference=int(delta.sum()),
                stage_replica_difference=delta.sum(axis=1).tolist(),
                node_ram_difference=(np.array(d_sample['node_ram']) - d_mean['node_ram']).tolist(),
                node_ssd_difference=(np.array(d_sample['node_ssd']) - d_mean['node_ssd']).tolist(),
                stage_eligible_cpu_difference=(np.array(d_sample['stage_eligible_cpu']) - d_mean['stage_eligible_cpu']).tolist(),
                min_shared_cpu_utilization_difference=d_sample['min_shared_cpu_utilization'] - d_mean['min_shared_cpu_utilization'],
                model_hash=before, source_commit=protocol.get('source_commit'),
                elapsed_seconds=(core.now() - started).total_seconds(), arms=arms)


def run_probe(root, protocol, probe):
    root = Path(root).resolve()
    if not root.is_relative_to(ROOT.resolve()) or not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9._-]*', probe['name']):
        raise ValueError('Use a registered name and an output directory under EXP120')
    probes = protocol['probes']
    if probe not in probes or sum(allocation(p) for p in probes) > MAX_PROBE_GS:
        raise ValueError('The paired probe or its budget is outside the registered design')
    result_dir = root/'probes'/probe['name']
    result_dir.mkdir(parents=True, exist_ok=True)
    result_path = result_dir/'result.json'
    with file_lock(result_dir/'worker.lock'):
        if result_path.exists():
            result = core.read(result_path)
            if result['identity'] != core.fp(probe) or result['source_d_sha256'] != core.sha(probe['checkpoint']):
                raise ValueError('A prior result uses different registered inputs')
            return result
        if (result_dir/'attempts.jsonl').exists():
            raise RuntimeError('A partial probe has recorded physical attempts and requires an audit before resuming')
        result = _run(root, protocol, probe, result_dir)
        result['identity'] = core.fp(probe)
        core.write(result_path, result)
        return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--name', required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    plan = core.read(args.root/'protocol.json')
    selected = next(p for p in plan['probes'] if p['name'] == args.name)
    run_probe(args.root, plan, selected)
