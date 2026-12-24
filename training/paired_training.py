"""REBUILD163 fresh training with paired, complete physical continuations.

The probe distribution collects supervision; it never selects the deployment
used by the baseline or evaluation. No interrupted suffix is assigned a cost.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, is_dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import subprocess
import threading
import time
import traceback
import uuid

import numpy as np
import torch

from agents.deployment.actor import State
from agents.deployment.paired_actor import PairedAgentD
from training.environment import CURRENT_ENGINE, OBSERVER, Environment, load_library, read_catalog, read_routes
from training.rollout import advance, traffic_rates
from training.paired_credit import paired_log_ratio_loss, paired_log_ratio_residual, paired_credit_diagnostics
from training.paired_objective import (PERIODS, NOMINAL_REQUESTS, NOMINAL_REQUESTS_PER_PERIOD,
    terminal_metrics, population_metrics, pair_signal)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'runs/results/REBUILD163'
HEADS = {'pair': 'pair', 'count': 'quantity', 'position': 'position'}


def _jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value):
        return _jsonable(asdict(value))
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def _write(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(_jsonable(value), ensure_ascii=False, allow_nan=False,
                                    indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def _append(path, value):
    with Path(path).open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(_jsonable(value), ensure_ascii=False, allow_nan=False) + '\n')
        stream.flush()


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def fingerprint(module):
    h = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        h.update(name.encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _record(record):
    result = dict(record)
    result['matrix'] = dict(shape=[22, 32], packed=np.packbits(record['matrix']).tobytes().hex())
    action = result.get('action')
    if hasattr(action, 'to_dict'):
        result['action'] = action.to_dict()
    return _jsonable(result)


def _conditioning(record):
    return _record({k: v for k, v in record.items()
                    if k not in ('action', 'old_logp', 'uniform_logp')})


def _seed(*values):
    return int(np.random.SeedSequence(values).generate_state(1)[0])


class Journal:
    def __init__(self, folder, identity):
        self.folder, self.lock, self.started = Path(folder), threading.RLock(), time.time()
        self.data = dict(state='running', identity=identity, physical_steps=0,
                         completed_trajectories=0, active={}, updates=[], initial={}, final={})
        self.save()

    def save(self):
        with self.lock:
            self.data['wall_seconds'] = time.time() - self.started
            _write(self.folder / 'status.json', self.data)

    def step(self, tag, period, row):
        with self.lock:
            self.data['physical_steps'] += 1
            brief = dict(tag=tag, period=period, report=row['report'], risk=row['risk'])
            self.data['active'][tag] = brief
            _append(self.folder / 'progress.jsonl', brief)
            self.save()

    def finish(self, tag, metrics):
        with self.lock:
            self.data['active'].pop(tag, None)
            self.data['completed_trajectories'] += 1
            self.data['last_trajectory'] = dict(tag=tag, metrics=metrics)
            self.save()

    def event(self, row):
        with self.lock:
            _append(self.folder / 'events.jsonl', row)


@dataclass
class Prefix:
    group: str
    period: int
    state: State
    key: tuple
    index: int
    record: dict
    snapshot: object
    report: dict
    risk: dict
    audit: dict
    candidates: int
    layer_probability: float
    inverse_selection_probability: float = 0.


@dataclass
class Trajectory:
    tag: str
    metrics: dict
    flow: list
    prefixes: dict
    calls: int
    first_area: float
    first_action: object
    intervention_record: object


def _check_restore(env, prefix):
    actual = asdict(env.report())
    for source, expected in ((actual, prefix.report), (env.risk(), prefix.risk)):
        for key, value in expected.items():
            if isinstance(value, float):
                if not math.isclose(source[key], value, rel_tol=1e-12, abs_tol=1e-7):
                    raise ArithmeticError('native snapshot did not preserve ' + key)
            elif source[key] != value:
                raise ArithmeticError('native snapshot did not preserve ' + key)
    audit = env.audit()
    for key in ('counts', 'marks', 'fingerprint'):
        if audit[key] != prefix.audit[key]:
            raise ArithmeticError('native snapshot changed request audit')
    np.testing.assert_allclose(audit['delay'], prefix.audit['delay'], rtol=1e-12, atol=1e-7)
    restored = State.read(*env.observe(), env.resources())
    for name in prefix.state.__dataclass_fields__:
        np.testing.assert_array_equal(getattr(restored, name), getattr(prefix.state, name))


def _cleanup_snapshots(folder, prefixes):
    folder = Path(folder).resolve()
    for prefix in prefixes.values():
        if prefix.snapshot is None:
            continue
        for path in (Path(prefix.snapshot), Path(str(prefix.snapshot) + '.demand')):
            path = path.resolve()
            if path.parent != folder / 'snapshots' or not path.is_relative_to(folder):
                raise ValueError('snapshot cleanup escaped current run')
            if not (path.name.endswith('.state') or path.name.endswith('.state.demand')):
                raise ValueError('unexpected snapshot extension')
            path.unlink(missing_ok=True)


def simulate(dll, model, scene, draw, model_seed, folder, tag, journal, *,
             population='baseline', select_prefixes=False, prefix=None,
             intervention_seed=None, continuation_seed=None, collect_flow=True):
    """One real trajectory, ending only at native protection or full settlement."""
    folder = Path(folder)
    steps_path, choices_path = (folder / 'trajectories' / (tag + suffix)
                                for suffix in ('.steps.jsonl', '.choices.jsonl'))
    if steps_path.exists() or choices_path.exists():
        raise FileExistsError('trajectory names are fresh, never resumed: ' + tag)
    rngs = {name: np.random.default_rng(_seed(model_seed, scene, draw, 410 + index))
            for index, name in enumerate(HEADS)}
    layer_rng = np.random.default_rng(_seed(model_seed, scene, draw, 420))
    position_layer = ('cover', 'place', 'terminal_place')[int(layer_rng.integers(3))]
    flow_rng = np.random.default_rng(_seed(model_seed, scene, draw, 430,
                                         0 if intervention_seed is None else intervention_seed))
    selected, flow_samples = {}, []
    calls = flow_seen = 0
    period = prefix.period if prefix else 0
    first_area, first_action, intervention_record = 0., None, None
    model.eval()
    with Environment(dll, int(scene), PERIODS, occupancy=True) as env:
        if prefix:
            if prefix.snapshot is not None:
                env.restore(prefix.snapshot)
            _check_restore(env, prefix)
        previous = (env.report().arrived, env.risk()['area'])
        last_action = None
        while True:
            is_first = first_action is None
            if period < PERIODS:
                state = State.read(*env.observe(), env.resources())
                key = (int(model_seed), int(scene), int(draw), int(period))
                intervention = (prefix.index, int(intervention_seed)) if prefix and is_first else None
                if prefix and not is_first:
                    key = (*key, int(continuation_seed))
                if intervention is not None:
                    action = model.generate(state, key, intervention=intervention,
                                            continuation_seed=int(continuation_seed))
                else:
                    action = model.generate(state, key)
                calls += 1
                if prefix and is_first:
                    if key != prefix.key:
                        raise ArithmeticError('branch logical random keys changed')
                    intervention_record = action.trace[prefix.index]
                    if _conditioning(intervention_record) != _conditioning(prefix.record):
                        raise ArithmeticError('intervention changed its own conditioning prefix')
                if select_prefixes:
                    for group, rng in rngs.items():
                        indices = [index for index, record in enumerate(action.trace)
                                   if (record['kind'] == group if group != 'position'
                                       else record['kind'] == position_layer)]
                        if not indices:
                            raise ArithmeticError('required credit family has no candidates')
                        if int(rng.integers(calls)) == 0:
                            index = indices[int(rng.integers(len(indices)))]
                            snapshot = folder / 'snapshots' / (tag + '-' + group + '.state') if period else None
                            if snapshot is not None:
                                env.save(snapshot)
                            selected[group] = Prefix(group, period, state, key, index,
                                action.trace[index], snapshot, asdict(env.report()), env.risk(),
                                env.audit(), len(indices), 1 / 3 if group == 'position' else 1.)
                _append(choices_path, dict(period=period, key=key, population=population,
                        intervention=intervention, continuation_seed=continuation_seed,
                        counts=action.action.sum(1),
                        total=int(action.action.sum()), trace=[_record(r) for r in action.trace]))
                before_traffic = env.traffic_totals() if collect_flow else None
            else:
                if last_action is None:
                    raise ArithmeticError('settlement requires the actual last deployment')
                action = last_action
                before_traffic = None
            row = advance(env, action, period, previous)
            if is_first:
                first_area = row['risk']['area'] - previous[1]
                first_action = action.action.copy()
            if before_traffic is not None:
                target = traffic_rates(before_traffic, env.traffic_totals())
                flow_seen += 1
                sample = (state, action.action.copy(), target)
                if len(flow_samples) < 4:
                    flow_samples.append(sample)
                else:
                    chosen = int(flow_rng.integers(flow_seen))
                    if chosen < 4:
                        flow_samples[chosen] = sample
            _append(steps_path, dict(period=period, population=population, **row))
            journal.step(tag, period, row)
            last_action = action
            previous = (row['report']['arrived'], row['risk']['area'])
            if row['report']['done'] or row['risk']['reason']:
                metrics = terminal_metrics(row['report'], row['risk'])
                break
            period += 1
    for chosen in selected.values():
        chosen.inverse_selection_probability = calls * chosen.candidates / chosen.layer_probability
    metrics.update(deployment_calls=calls, flow_observations=flow_seen,
                   flow_samples=len(flow_samples), population=population)
    _write(folder / 'trajectories' / (tag + '.terminal.json'), metrics)
    if flow_samples:
        torch.save(flow_samples, folder / 'trajectories' / (tag + '.flow.pt'))
    journal.finish(tag, metrics)
    return Trajectory(tag, metrics, flow_samples, selected, calls, first_area,
                      first_action, intervention_record)


def branch_pair(dll, model, scene, draw, model_seed, folder, tag, journal, prefix, multiplier, eta):
    """Two probe continuations are both retained; neither chooses the baseline."""
    group_index = tuple(HEADS).index(prefix.group)
    continuation_seed = _seed(model_seed, scene, draw, 501, group_index)
    arms = [simulate(dll, model, scene, draw, model_seed, folder, tag + '-' + str(arm), journal,
                     population='probe', prefix=prefix,
                     intervention_seed=_seed(model_seed, scene, draw, 500, group_index, arm),
                     continuation_seed=continuation_seed)
            for arm in range(2)]
    pure_position = prefix.record['kind'] == 'terminal_place' or (
        prefix.record['kind'] == 'pair' and prefix.record.get('terminal', False))
    if pure_position:
        np.testing.assert_array_equal(arms[0].first_action.sum(1), arms[1].first_action.sum(1))
    first_delta = arms[0].first_area - arms[1].first_area
    signal = pair_signal(arms[0].metrics, arms[1].metrics, multiplier=multiplier,
                         eta=eta, first_interval_area_delta=first_delta)
    evidence = dict(group=prefix.group, kind=prefix.record['kind'], period=prefix.period,
        key=prefix.key, trace_index=prefix.index, prefix_report=prefix.report,
        continuation_seed=continuation_seed,
        prefix_risk=prefix.risk, conditioning=_conditioning(prefix.record),
        inverse_selection_probability=prefix.inverse_selection_probability,
        prefix_weight_scope='audit only; balanced head/position-stratum regression has equal pair weight',
        common_prefix_cost=prefix.risk['area'] / NOMINAL_REQUESTS,
        proposal='0.5 frozen policy + 0.5 sequential-uniform entire choice',
        same_conditioning=True, same_first_matrix=bool(np.array_equal(arms[0].first_action, arms[1].first_action)),
        same_counts=bool(np.array_equal(arms[0].first_action.sum(1), arms[1].first_action.sum(1))),
        pure_current_position=pure_position,
        current_period_observed_delta_s=first_delta / NOMINAL_REQUESTS_PER_PERIOD,
        later_observed_delta_s=(arms[0].metrics['area'] - arms[1].metrics['area'] - first_delta)
                              / NOMINAL_REQUESTS_PER_PERIOD,
        endpoints=[arm.metrics for arm in arms],
        choices=[_record(arm.intervention_record) for arm in arms], signal=signal)
    _write(Path(folder) / 'pairs' / (tag + '.json'), evidence)
    torch.save(dict(state=prefix.state, records=[a.intervention_record for a in arms],
                    key=prefix.key, evidence=evidence), Path(folder) / 'pairs' / (tag + '.pt'))
    return dict(prefix=prefix, arms=arms, evidence=evidence)


def _norm_and_step(module, optimizer, limit):
    norm = torch.nn.utils.clip_grad_norm_(module.parameters(), limit, error_if_nonfinite=True)
    optimizer.step()
    return dict(gradient_norm=float(norm), clipped=bool(norm > limit))


def update(model, pairs, flow_samples, optimizers, cfg, multiplier):
    """Freeze measured targets, update flow, then fit three separate policy heads."""
    flow_before = fingerprint(model.flow)
    for pair in pairs:
        for arm in pair['arms']:
            record = arm.intervention_record
            measured = float(model.score(pair['prefix'].state, record).detach())
            if not math.isclose(measured, record['old_logp'], rel_tol=1e-6, abs_tol=2e-5):
                raise ArithmeticError('stored frozen-policy probability is not reproducible')
    limit = float(cfg['gradient_clip'])
    flow_value, flow_step = None, None
    if flow_samples:
        optimizers['flow'].zero_grad(set_to_none=True)
        flow_value = 0.
        for state, matrix, target in flow_samples:
            loss = model.flow.loss(state, matrix, target) / len(flow_samples)
            loss.backward()
            flow_value += float(loss.detach())
        flow_step = _norm_and_step(model.flow, optimizers['flow'], limit)
    for pair in pairs:
        state = pair['prefix'].state
        pair['post_flow_ratio'] = float((model.score(state, pair['arms'][0].intervention_record)
                                       - model.score(state, pair['arms'][1].intervention_record)).detach())
    fitted = {group: [] for group in HEADS}
    for epoch in range(int(cfg['fit_epochs'])):
        for group, module_name in HEADS.items():
            selected = [pair for pair in pairs if pair['prefix'].group == group]
            if not selected:
                continue
            optimizer = optimizers[group]
            optimizer.zero_grad(set_to_none=True)
            value = 0.
            for pair in selected:
                state = pair['prefix'].state
                records = [arm.intervention_record for arm in pair['arms']]
                new = [model.score(state, record) for record in records]
                old = [record['old_logp'] for record in records]
                common = pair['evidence']['common_prefix_cost']
                costs = [arm.metrics['cost'] + multiplier * arm.metrics['risk_failure'] - common
                         for arm in pair['arms']]
                loss = paired_log_ratio_loss(*new, *old, *costs, eta=cfg['eta']) / len(selected)
                loss.backward()
                value += float(loss.detach())
            result = _norm_and_step(getattr(model, module_name), optimizer, limit)
            fitted[group].append(dict(epoch=epoch, regression_loss=value, **result))
    diagnostics = []
    for pair in pairs:
        records = [arm.intervention_record for arm in pair['arms']]
        new = [model.score(pair['prefix'].state, record).detach() for record in records]
        old = [record['old_logp'] for record in records]
        costs = [arm.metrics['cost'] + multiplier * arm.metrics['risk_failure']
                 - pair['evidence']['common_prefix_cost'] for arm in pair['arms']]
        risk = [arm.metrics['risk_failure'] for arm in pair['arms']]
        residual = paired_log_ratio_residual(*new, *old, *costs, eta=cfg['eta'])
        old_ratio, new_ratio = old[0] - old[1], float(new[0] - new[1])
        target = -pair['evidence']['signal']['eta_delta_g']
        actual = new_ratio - old_ratio
        diagnostics.append(dict(group=pair['prefix'].group, kind=pair['prefix'].record['kind'],
            period=pair['prefix'].period, old_log_ratio=old_ratio,
            post_flow_log_ratio=pair['post_flow_ratio'], new_log_ratio=new_ratio,
            desired_log_ratio_change=target, actual_log_ratio_change=actual,
            actor_only_log_ratio_change=new_ratio - pair['post_flow_ratio'],
            target_direction_improved=bool(actual * target > 0) if target else None,
            target_distance_reduced=bool(abs(actual - target) < abs(target)) if target else None,
            signal=pair['evidence']['signal'],
            diagnostics=paired_credit_diagnostics(residual, *costs, eta=cfg['eta'],
                                                  risk_a=risk[0], risk_b=risk[1])))
    return dict(flow_hash_before=flow_before, flow_hash_after=fingerprint(model.flow),
                flow_loss=flow_value, flow_samples=len(flow_samples), flow_step=flow_step,
                heads=fitted, pairs=diagnostics)


def setup(config):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError as error:
        if 'cannot set number' not in str(error):
            raise
    hashes = dict(engine_sha256=_sha(CURRENT_ENGINE), observer_sha256=_sha(OBSERVER))
    for key, value in hashes.items():
        if value != config[key]:
            raise ValueError('unregistered simulation binary: ' + key)
    reference, observer = load_library(), load_library(OBSERVER)
    expected, catalog = read_catalog(reference), read_catalog(observer)
    for name in ('nodes', 'links', 'stages'):
        np.testing.assert_array_equal(getattr(expected, name), getattr(catalog, name))
    routes = read_routes(observer)
    np.testing.assert_array_equal(read_routes(reference), routes)
    return observer, catalog, routes, hashes


def _identity(hashes):
    def git(*args):
        result = subprocess.run(['git', *args], cwd=ROOT, capture_output=True, text=True, check=True)
        return result.stdout.strip()
    sources = [str(path.relative_to(ROOT)).replace('\\', '/')
               for directory in ('agents/deployment', 'training')
               for path in sorted((ROOT / directory).glob('*.py'))]
    return dict(commit=git('rev-parse', 'HEAD'), git_status=git('status', '--short'),
                source_sha256={name: _sha(ROOT / name) for name in sources},
                python=platform.python_version(), torch=str(torch.__version__),
                numpy=np.__version__, platform=platform.platform(), **hashes)


def _checkpoint(folder, model, seed, name, initial_hash, cfg, identity):
    path = Path(folder) / (str(seed) + '-' + name + '.pt')
    if path.exists():
        raise FileExistsError('checkpoint cannot be overwritten: ' + str(path))
    digest = fingerprint(model)
    torch.save(dict(experiment='REBUILD163', seed=seed, from_zero=True,
                    initial_hash=initial_hash, model_hash=digest, config=cfg,
                    identity=identity, model=model.state_dict()), path)
    return dict(path=path.name, model_hash=digest, file_sha256=_sha(path))


def _evaluate(dll, model, cfg, folder, journal, seed, update_index, kind):
    scenes = cfg['development'] if kind == 'development' else cfg['test']
    endpoints = []
    for scene in scenes:
        tag = f'{seed}-{kind}-{update_index}-{scene}'
        result = simulate(dll, model, scene, 900 if kind == 'development' else 901,
                          seed, folder, tag, journal, population=kind, collect_flow=False)
        endpoints.append(result.metrics)
    metrics = population_metrics(endpoints)
    journal.event(dict(seed=seed, update=update_index, kind=kind,
                       metrics=metrics, endpoints=endpoints))
    return metrics


def run(config_path, folder=None):
    """Start independent random models in a new directory; no resume/load path."""
    cfg = json.loads(Path(config_path).read_text(encoding='utf-8'))
    if cfg.get('experiment') != 'REBUILD163':
        raise ValueError('wrong experiment configuration')
    for name in ('updates', 'scenes', 'workers', 'fit_epochs', 'dim'):
        if isinstance(cfg[name], bool) or int(cfg[name]) != cfg[name] or cfg[name] <= 0:
            raise ValueError('invalid positive integer: ' + name)
    for name in ('learning_rate', 'flow_learning_rate', 'gradient_clip', 'eta', 'dual_learning_rate'):
        if not math.isfinite(cfg[name]) or cfg[name] <= 0:
            raise ValueError('invalid positive scale: ' + name)
    if not 0 <= cfg['risk_tolerance'] <= 1 or not math.isfinite(cfg['initial_dual']) or cfg['initial_dual'] < 0:
        raise ValueError('invalid risk constraint')
    seeds = [int(value) for value in cfg['seeds']]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('independent initialization seeds must be nonempty and distinct')
    train_scenes = set(range(int(cfg['train_start']), int(cfg['train_start']) +
                            len(seeds) * int(cfg['updates']) * int(cfg['scenes'])))
    development, test = set(cfg['development']), set(cfg['test'])
    if not development or not test or train_scenes & (development | test) or development & test:
        raise ValueError('training, development and test scenes must be disjoint')
    if folder is None:
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        folder = RESULTS / ('run-' + stamp + '-' + uuid.uuid4().hex[:6])
    folder = Path(folder).resolve()
    if not folder.is_relative_to(RESULTS.resolve()) or folder == RESULTS.resolve():
        raise ValueError('run must be a fresh directory under runs/results/REBUILD163')
    folder.mkdir(parents=True, exist_ok=False)
    for name in ('snapshots', 'trajectories', 'pairs'):
        (folder / name).mkdir()
    _write(folder / 'config.json', cfg)
    journal = Journal(folder, dict(config_path=str(Path(config_path).resolve())))
    try:
        dll, catalog, routes, hashes = setup(cfg)
        identity = _identity(hashes)
        identity['config_sha256'] = _sha(folder / 'config.json')
        identity['source_config_sha256'] = _sha(config_path)
        _write(folder / 'identity.json', identity)
        journal.data['identity'] = identity
        journal.save()
        for seed_index, seed in enumerate(seeds):
            model = PairedAgentD(catalog, routes, seed=seed, dim=int(cfg['dim']))
            initial_hash = fingerprint(model)
            journal.data['initial'][str(seed)] = _checkpoint(folder, model, seed, 'initial',
                                                            initial_hash, cfg, identity)
            optimizers = {group: torch.optim.Adam(getattr(model, name).parameters(),
                                                 lr=cfg['learning_rate'])
                          for group, name in HEADS.items()}
            optimizers['flow'] = torch.optim.Adam(model.flow.parameters(), lr=cfg['flow_learning_rate'])
            multiplier = float(cfg['initial_dual'])
            _evaluate(dll, model, cfg, folder, journal, seed, 0, 'development')
            for update_index in range(1, int(cfg['updates']) + 1):
                journal.data['current'] = dict(seed=seed, update=update_index, phase='collect',
                                               multiplier=multiplier)
                journal.save()
                frozen_hash = fingerprint(model)
                pairs, flow_samples, baseline_metrics, probe_metrics = [], [], [], []
                for scene_index in range(int(cfg['scenes'])):
                    offset = ((seed_index * int(cfg['updates']) + update_index - 1)
                              * int(cfg['scenes']) + scene_index)
                    scene, draw = int(cfg['train_start']) + offset, update_index
                    tag = f'{seed}-train-{update_index}-{scene}'
                    baseline = simulate(dll, model, scene, draw, seed, folder, tag, journal,
                                        select_prefixes=True)
                    baseline_metrics.append(baseline.metrics)
                    flow_samples.extend(baseline.flow)
                    try:
                        with ThreadPoolExecutor(max_workers=min(3, int(cfg['workers']))) as pool:
                            jobs = [pool.submit(branch_pair, dll, model, scene, draw, seed, folder,
                                                tag + '-' + group, journal, baseline.prefixes[group],
                                                multiplier, cfg['eta']) for group in HEADS]
                            for job in jobs:
                                pair = job.result()
                                pairs.append(pair)
                                for arm in pair['arms']:
                                    probe_metrics.append(arm.metrics)
                                    flow_samples.extend(arm.flow)
                    finally:
                        _cleanup_snapshots(folder, baseline.prefixes)
                if fingerprint(model) != frozen_hash:
                    raise ArithmeticError('policy changed during frozen physical collection')
                journal.data['current']['phase'] = 'fit'
                journal.save()
                fit = update(model, pairs, flow_samples, optimizers, cfg, multiplier)
                baseline_summary, probe_summary = (population_metrics(rows)
                                                   for rows in (baseline_metrics, probe_metrics))
                next_multiplier = max(0., multiplier + cfg['dual_learning_rate'] *
                                      (baseline_summary['protected_stop_fraction'] - cfg['risk_tolerance']))
                evidence = dict(seed=seed, update=update_index, policy_before=frozen_hash,
                    policy_after=fingerprint(model), multiplier_before=multiplier,
                    multiplier_after=next_multiplier, baseline=baseline_summary,
                    probes=probe_summary, baseline_endpoints=baseline_metrics,
                    probe_endpoints=probe_metrics, fit=fit)
                _write(folder / f'{seed}-update-{update_index}.json', evidence)
                journal.event(dict(seed=seed, update=update_index, kind='training',
                                   metrics=baseline_summary, probes=probe_summary, fit=fit))
                multiplier = next_multiplier
                journal.data['updates'].append(dict(seed=seed, update=update_index,
                    model_hash=fingerprint(model), baseline=baseline_summary, multiplier=multiplier))
                journal.save()
                _evaluate(dll, model, cfg, folder, journal, seed, update_index, 'development')
            journal.data['final'][str(seed)] = _checkpoint(folder, model, seed, 'final',
                                                          initial_hash, cfg, identity)
            _evaluate(dll, model, cfg, folder, journal, seed, int(cfg['updates']), 'test')
        journal.data['state'] = 'completed'
        journal.data.pop('current', None)
        journal.save()
    except BaseException as error:
        journal.data.update(state='interrupted' if isinstance(error, KeyboardInterrupt) else 'error',
                            error=repr(error), traceback=traceback.format_exc())
        journal.save()
        raise
    return folder


def load(folder, seed=None):
    """Load a completed round for inference, not a claim of quality acceptance.

    Training never calls this function and has no checkpoint loading path.
    """
    folder = Path(folder)
    cfg = json.loads((folder / 'config.json').read_text(encoding='utf-8'))
    if cfg.get('experiment') != 'REBUILD163':
        raise ValueError('inference accepts only this experiment')
    seed = int(cfg['seeds'][0] if seed is None else seed)
    if seed not in cfg['seeds']:
        raise ValueError('unknown independent model seed')
    status = json.loads((folder / 'status.json').read_text(encoding='utf-8'))
    if status.get('state') != 'completed' or str(seed) not in status.get('final', {}):
        raise ValueError('inference requires a completed round and its recorded final model')
    recorded = status['final'][str(seed)]
    checkpoint_path = folder / f'{seed}-final.pt'
    if _sha(checkpoint_path) != recorded['file_sha256']:
        raise ValueError('final checkpoint file hash differs from the run record')
    _, catalog, routes, _ = setup(cfg)
    model = PairedAgentD(catalog, routes, seed=seed, dim=int(cfg['dim']))
    initial_hash = fingerprint(model)
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    if (checkpoint.get('experiment') != 'REBUILD163' or checkpoint.get('seed') != seed
            or checkpoint.get('from_zero') is not True or checkpoint['initial_hash'] != initial_hash):
        raise ValueError('checkpoint lacks this fresh initialization identity')
    model.load_state_dict(checkpoint['model'], strict=True)
    if fingerprint(model) != checkpoint['model_hash'] or checkpoint['model_hash'] != recorded['model_hash']:
        raise ValueError('checkpoint model hash mismatch')
    return model.eval(), cfg, checkpoint


def predict(folder, input_path, seed=None, draw=0):
    """One raw deployment from NPZ (obs/valid/frame) or equivalent JSON input."""
    model, _, checkpoint = load(folder, seed)
    input_path = Path(input_path)
    if input_path.suffix.lower() == '.npz':
        with np.load(input_path, allow_pickle=False) as data:
            supplied = {name: data[name].copy() for name in data.files}
    else:
        supplied = json.loads(input_path.read_text(encoding='utf-8'))
    state = State.read(np.asarray(supplied['obs'], dtype=np.float64), int(supplied['valid']),
                       np.asarray(supplied['frame'], dtype=np.float64))
    key = (checkpoint['seed'], int(supplied.get('scene', 0)), int(draw), int(supplied.get('period', 0)))
    deployment = model.generate(state, key)
    return _jsonable(dict(experiment='REBUILD163', seed=checkpoint['seed'], key=key,
                    model_hash=checkpoint['model_hash'], matrix=deployment.action,
                    counts=deployment.action.sum(1), total=int(deployment.action.sum()),
                    logp=deployment.logp, choices=[_record(record) for record in deployment.trace]))
