"""Frozen, fixed-count terminal-pair position audit for a completed REBUILD163.

This module is never imported by the training loop.  It compares the initial
and final position parameters on a common final-policy prefix and final flow
predictor.  Both arms are executed; no outcome selects a deployment or model.
"""
from pathlib import Path
import json
import math
import traceback

import numpy as np
import torch

from agents.deployment.actor import State
from agents.deployment.paired_actor import Deployment, PairedAgentD
from agents.deployment.paired_distribution import draw_positions, replay_positions
from training.environment import Environment
from training import paired_training as training
from training.paired_objective import PERIODS, NOMINAL_REQUESTS, pair_signal, population_metrics


SCOPE = ('Initial versus final position parameters, conditional on the final '
         'policy prefix, selected terminal pair, complete 22-stage counts and '
         'final flow predictor. This is not an estimate of all-stage placement '
         'learning or a deployment acceptance result.')
FROZEN_SOURCES = (
    'agents/deployment/actor.py', 'agents/deployment/flow.py',
    'agents/deployment/paired_actor.py', 'agents/deployment/paired_distribution.py',
    'training/environment.py', 'training/rollout.py',
    'training/paired_training.py', 'training/paired_objective.py',
)


class _FirstDeployment:
    """Use the audit matrix once, then the same final policy with fresh keys."""

    def __init__(self, final, state, key, deployment, future_seed):
        self.final, self.state, self.key = final, state, tuple(key)
        self.deployment, self.future_seed = deployment, int(future_seed)
        self.used = False

    def eval(self):
        self.final.eval()
        return self

    def generate(self, state, key, **kwargs):
        if not self.used:
            if tuple(key) != self.key or kwargs:
                raise ValueError('audit first-call key or intervention changed')
            for name in self.state.__dataclass_fields__:
                np.testing.assert_array_equal(getattr(state, name), getattr(self.state, name))
            self.used = True
            return self.deployment
        return self.final.generate(state, (*key, self.future_seed), **kwargs)


def _load_initial(folder, seed, cfg, status, catalog, routes, final_checkpoint):
    recorded = status['initial'][str(seed)]
    path = folder / f'{seed}-initial.pt'
    if training._sha(path) != recorded['file_sha256']:
        raise ValueError('initial checkpoint file differs from this run record')
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if (checkpoint.get('experiment') != 'REBUILD163' or checkpoint.get('seed') != seed
            or checkpoint.get('from_zero') is not True or checkpoint.get('config') != cfg
            or checkpoint.get('initial_hash') != final_checkpoint['initial_hash']):
        raise ValueError('initial checkpoint is not the origin of this final model')
    initial = PairedAgentD(catalog, routes, seed=seed, dim=int(cfg['dim']))
    if training.fingerprint(initial) != checkpoint['initial_hash']:
        raise ValueError('fresh initialization identity changed before the audit')
    initial.load_state_dict(checkpoint['model'], strict=True)
    digest = training.fingerprint(initial)
    if (digest != checkpoint['model_hash'] or digest != recorded['model_hash']
            or digest != checkpoint['initial_hash']):
        raise ValueError('initial parameters are not the recorded untrained model')
    return initial.eval(), checkpoint


@torch.no_grad()
def _prepare_pair(initial, final, state, key, position_seed):
    generated = final.generate(state, key)
    if len(generated.trace) != 57 or generated.trace[-1]['kind'] != 'terminal_place':
        raise ValueError('unexpected frozen terminal-pair policy protocol')
    terminal = generated.trace[-1]
    prefix = terminal['matrix']
    pair, counts, order = terminal['pair'], terminal['counts'], terminal['node_order']
    full_counts = prefix.sum(1)
    if not np.array_equal(full_counts, generated.action.sum(1)):
        raise ArithmeticError('final-policy terminal operation changed quantities')
    geometry = final.geometry(state, prefix, pair)
    predictions = final.predictions(state, prefix)
    heads = (initial.position, final.position)
    callbacks = [head.callback(head.encoder(state, prefix, predictions), pair, counts,
                               order, geometry.allowed) for head in heads]
    draws = [draw_positions(geometry, counts, order, callback,
                            np.random.default_rng(position_seed), uniform_mix=0.0)
             for callback in callbacks]
    deployments, choices = [], []
    other = [stage for stage in range(22) if stage not in pair]
    for arm, draw in enumerate(draws):
        matrix = prefix.copy()
        matrix[pair] = draw.matrix
        final.audit(state, matrix)
        np.testing.assert_array_equal(matrix.sum(1), full_counts)
        np.testing.assert_array_equal(matrix[other], prefix[other])
        record = dict(terminal, action=draw.record, old_logp=draw.old_logp,
                      uniform_logp=draw.uniform_logp,
                      audit_position_parameters='initial' if arm == 0 else 'final')
        trace = [dict(row) for row in generated.trace[:-1]] + [record]
        deployments.append(Deployment(matrix, trace, sum(row['old_logp'] for row in trace)))
        logp = [float(replay_positions(geometry, draw.record, callback).policy_logp)
                for callback in callbacks]
        if not math.isclose(logp[arm], draw.old_logp, rel_tol=1e-10, abs_tol=1e-9):
            raise ArithmeticError('audit position likelihood replay changed')
        choices.append(dict(arm='initial' if arm == 0 else 'final',
                            position_logp_initial=logp[0], position_logp_final=logp[1],
                            uniform_logp=draw.uniform_logp, choice=training._record(record),
                            matrix_packed=np.packbits(matrix).tobytes().hex()))
    return deployments, dict(pair=pair, counts=counts, full_counts=full_counts,
        node_order=order, position_seed=int(position_seed),
        conditioning=training._conditioning(terminal), choices=choices,
        counts_identical=True, unchanged_other_rows=True,
        matrix_changed=not np.array_equal(deployments[0].action, deployments[1].action))


def _aggregate(records, planned_pairs):
    records = list(records)

    def mean(values):
        values = list(values)
        return math.fsum(values) / len(values)

    def variance(values):
        values = list(values)
        center = mean(values)
        return math.fsum((value - center) ** 2 for value in values) / (len(values) - 1)

    def repeated_group(rows):
        rows = sorted(rows, key=lambda row: row['repeat'])
        if len(rows) > 2 or len({row['repeat'] for row in rows}) != len(rows):
            raise ValueError('duplicate future repeat for one fixed current action pair')
        cost = [row['signal']['delta_cost'] for row in rows]
        current = [row['signal']['first_interval_nominal_delta_s'] for row in rows]
        future = [row['signal']['observed_later_nominal_delta_s'] for row in rows]
        complete = [row['repeat'] for row in rows] == [0, 1]
        return dict(seed=rows[0]['seed'], scene=rows[0]['scene'], repeats=len(rows),
            complete=complete, matrix_changed=rows[0]['matrix_changed'],
            same_current_actions=all(row['same_current_actions_across_repeats'] for row in rows),
            same_first_period_physics=all(row['same_first_period_physics_across_repeats'] for row in rows),
            full_cost_deltas=cost,
            full_cost_sign_changed=(min(cost) < 0 < max(cost)) if complete else None,
            full_cost_delta_sample_variance=variance(cost) if complete else None,
            initial_cost_sample_variance=variance(row['endpoints'][0]['cost'] for row in rows) if complete else None,
            final_cost_sample_variance=variance(row['endpoints'][1]['cost'] for row in rows) if complete else None,
            mean_full_cost_delta=mean(cost),
            current_observed_nominal_deltas_s=current,
            future_observed_nominal_deltas_s=future,
            current_observed_delta_sample_variance=variance(current) if complete else None,
            future_observed_delta_sample_variance=variance(future) if complete else None,
            full_cost_delta_repeat_change=cost[1] - cost[0] if complete else None,
            current_observed_delta_repeat_change=current[1] - current[0] if complete else None,
            future_observed_delta_repeat_change=future[1] - future[0] if complete else None,
            all_repeats_have_linear_cost_decomposition=all(row['signal']['both_settled'] for row in rows))

    def summarize(rows):
        if not rows:
            return None
        groups = [repeated_group([row for row in rows if (row['seed'], row['scene']) == key])
                  for key in sorted({(row['seed'], row['scene']) for row in rows})]
        scenes = {}
        for scene in sorted({row['scene'] for row in rows}):
            selected = [row for row in rows if row['scene'] == scene]
            scene_groups = [group for group in groups if group['scene'] == scene]
            scenes[str(scene)] = dict(
                model_seeds=sorted({row['seed'] for row in selected}),
                repeated_pairs=len(selected), observed_groups_complete=all(group['complete'] for group in scene_groups),
                mean_full_cost_delta=mean(group['mean_full_cost_delta'] for group in scene_groups),
                mean_current_observed_nominal_delta_s=mean(
                    mean(group['current_observed_nominal_deltas_s']) for group in scene_groups),
                mean_future_observed_nominal_delta_s=mean(
                    mean(group['future_observed_nominal_deltas_s']) for group in scene_groups),
                initial=population_metrics([row['endpoints'][0] for row in selected]),
                final=population_metrics([row['endpoints'][1] for row in selected]))
        return dict(
            pairs=len(rows), distinct_scene_clusters=len(scenes), seed_scene_groups=len(groups),
            matrix_changed_groups=sum(group['matrix_changed'] for group in groups),
            counts_identical=all(row['counts_identical'] for row in rows),
            initial=population_metrics([row['endpoints'][0] for row in rows]),
            final=population_metrics([row['endpoints'][1] for row in rows]),
            mean_initial_minus_final_cost=mean(scene['mean_full_cost_delta'] for scene in scenes.values()),
            final_lower_cost_scene_clusters=sum(scene['mean_full_cost_delta'] > 0 for scene in scenes.values()),
            final_higher_cost_scene_clusters=sum(scene['mean_full_cost_delta'] < 0 for scene in scenes.values()),
            equal_cost_scene_clusters=sum(scene['mean_full_cost_delta'] == 0 for scene in scenes.values()),
            both_naturally_settled=sum(row['signal']['both_settled'] for row in rows),
            completed_repeat_groups=sum(group['complete'] for group in groups),
            full_cost_sign_changed_groups=sum(group['full_cost_sign_changed'] is True for group in groups),
            mean_current_observed_nominal_delta_s=mean(
                scene['mean_current_observed_nominal_delta_s'] for scene in scenes.values()),
            mean_later_observed_nominal_delta_s=mean(
                scene['mean_future_observed_nominal_delta_s'] for scene in scenes.values()),
            scene_clusters=scenes, repeat_diagnostics=groups)
    return dict(scope=SCOPE, planned_pairs=planned_pairs, completed_pairs=len(records),
                complete=len(records) == planned_pairs,
                difference_direction='initial minus final; positive cost difference favors final',
                sampling_unit='four scene clusters; model seeds are crossed with scenes; two future repeats reuse each current action pair',
                repeat_warning='two repeats give only a preliminary conditional variance diagnostic; a large future effect is not itself noise',
                residence_warning='current/later residence differences are not a failure-cost decomposition',
                all=summarize(records),
                by_seed={str(seed): summarize([row for row in records if row['seed'] == seed])
                         for seed in sorted({row['seed'] for row in records})})


def audit(run_folder):
    """Run the preregistered audit only after every requested model is complete.

    Each seed uses all four config.test scenes. A single current action pair
    per scene is followed by two independent, within-pair common future streams.
    The output directory is fresh and cannot resume or overwrite an audit.
    Initial parameters are loaded solely for frozen evaluation, never training.
    """
    folder = Path(run_folder).resolve()
    if not folder.is_relative_to(training.RESULTS.resolve()) or folder == training.RESULTS.resolve():
        raise ValueError('audit source must be a run under runs/results/REBUILD163')
    cfg = json.loads((folder / 'config.json').read_text(encoding='utf-8'))
    status = json.loads((folder / 'status.json').read_text(encoding='utf-8'))
    identity = json.loads((folder / 'identity.json').read_text(encoding='utf-8'))
    seeds, scenes = [int(value) for value in cfg['seeds']], [int(value) for value in cfg['test']]
    if cfg.get('experiment') != 'REBUILD163' or status.get('state') != 'completed':
        raise ValueError('position audit requires a completed REBUILD163 run')
    if len(scenes) != 4 or len(set(scenes)) != 4 or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('audit protocol requires all four distinct test scenes and registered seeds')
    if any(str(seed) not in status.get('initial', {}) or str(seed) not in status.get('final', {})
           for seed in seeds):
        raise ValueError('all initial and final checkpoints must be recorded')
    for source in FROZEN_SOURCES:
        if training._sha(training.ROOT / source) != identity['source_sha256'].get(source):
            raise ValueError('frozen evaluation source changed: ' + source)
    output = folder / 'position-audit'
    output.mkdir(exist_ok=False)
    for child in ('trajectories', 'pairs'):
        (output / child).mkdir()
    protocol = dict(scope=SCOPE, scenes=scenes, future_repeats=[0, 1], seeds=seeds,
                    planned_pairs=8 * len(seeds), training_commit=identity['commit'],
                    planned_current_action_pairs=4 * len(seeds), distinct_scene_clusters=4,
                    fixed_predictor='final.flow for both first-decision arms',
                    future_policy='final policy for both arms, fresh common logical random keys',
                    first_policy='one fixed final prefix and current initial/final action pair per scene, reused in both future repeats',
                    placement_randomness='common node order and per-node uniform innovations',
                    prefix_random_key='(seed, scene, 0, 0), independent of future repeat',
                    position_random_seed='SeedSequence(seed, scene, 7311), independent of future repeat',
                    future_random_seed='SeedSequence(seed, scene, repeat, 7312); simulator draw=repeat',
                    uniform_mix=0.0, selected_winner=False,
                    audit_source_sha256=training._sha(Path(__file__)),
                    limitations=['conditional on final-policy quantity, pair and prefix',
                                 'not the contribution of all 22 position rows',
                                 'two future repeats are only a preliminary variance diagnostic',
                                 'large future differences are not automatically labeled noise',
                                 'current/later cost decomposition only when both arms settle',
                                 'all failed and settled trajectories retained'])
    training._write(output / 'protocol.json', protocol)
    journal = training.Journal(output, protocol)
    evidence = []
    try:
        dll, catalog, routes, hashes = training.setup(cfg)
        journal.data['binary_hashes'] = hashes
        for seed in seeds:
            final, loaded_cfg, final_checkpoint = training.load(folder, seed)
            if loaded_cfg != cfg:
                raise ValueError('inference configuration changed during audit')
            initial, _ = _load_initial(folder, seed, cfg, status, catalog, routes, final_checkpoint)
            model_hashes = dict(initial_model=training.fingerprint(initial),
                                final_model=training.fingerprint(final),
                                initial_position=training.fingerprint(initial.position),
                                final_position=training.fingerprint(final.position),
                                common_final_flow=training.fingerprint(final.flow))
            for scene in scenes:
                prefix_key = (seed, scene, 0, 0)
                position_seed = training._seed(seed, scene, 7311)
                with Environment(dll, scene, PERIODS, occupancy=True) as env:
                    state = State.read(*env.observe(), env.resources())
                    cold_report, cold_audit = env.report(), env.audit()
                    if cold_report.time != 0 or cold_report.arrived or cold_report.pending:
                        raise ArithmeticError('position audit did not start from a cold environment')
                    deployments, prepared = _prepare_pair(initial, final, state, prefix_key, position_seed)
                    for deployment in deployments:
                        env.validate_layout(deployment.action)
                    if env.report() != cold_report or env.audit() != cold_audit:
                        raise ArithmeticError('preparing the position audit advanced physical state')
                current_actions = [deployment.action.copy() for deployment in deployments]
                reference_steps, reference_first_areas = None, None
                for repeat in (0, 1):
                    key = (seed, scene, repeat, 0)
                    future_seed = training._seed(seed, scene, repeat, 7312)
                    tag = f'{seed}-position-{scene}-{repeat}'
                    arms, first_steps = [], []
                    for arm, deployment in enumerate(deployments):
                        name = 'initial' if arm == 0 else 'final'
                        wrapper = _FirstDeployment(final, state, key, deployment, future_seed)
                        result = training.simulate(dll, wrapper, scene, repeat, seed, output,
                            tag + '-' + name, journal, population='position-audit-' + name,
                            collect_flow=False)
                        np.testing.assert_array_equal(result.first_action, current_actions[arm])
                        with (output / 'trajectories' / (result.tag + '.steps.jsonl')).open(
                                encoding='utf-8') as stream:
                            first_steps.append(json.loads(next(stream)))
                        if reference_steps is not None and first_steps[-1] != reference_steps[arm]:
                            raise ArithmeticError('future random repeat changed first-period physical outcome')
                        if reference_first_areas is not None and result.first_area != reference_first_areas[arm]:
                            raise ArithmeticError('future random repeat changed first-period residence area')
                        arms.append(result)
                    if reference_steps is None:
                        reference_steps = first_steps
                        reference_first_areas = [arm.first_area for arm in arms]
                    first_delta = arms[0].first_area - arms[1].first_area
                    signal = pair_signal(arms[0].metrics, arms[1].metrics, multiplier=0.0,
                                         eta=1.0, first_interval_area_delta=first_delta)
                    row = dict(seed=seed, scene=scene, repeat=repeat, key=key,
                        prefix_key=prefix_key, scope=SCOPE,
                        future_seed=future_seed, parameter_hashes=model_hashes, **prepared,
                        same_current_actions_across_repeats=True,
                        same_first_period_physics_across_repeats=True,
                        endpoints=[arm.metrics for arm in arms],
                        first_intervals=[dict(seconds=step['report']['time'], area=arm.first_area,
                                              pending=step['report']['pending'], risk=step['risk'])
                                         for step, arm in zip(first_steps, arms)],
                        same_first_interval_duration=first_steps[0]['report']['time'] == first_steps[1]['report']['time'],
                        current_observed_area_delta=first_delta,
                        future_observed_area_delta=arms[0].metrics['area']-arms[1].metrics['area']-first_delta,
                        full_cost_decomposition_valid=signal['both_settled'], signal=signal)
                    if signal['both_settled'] and not math.isclose(signal['delta_cost'],
                            (row['current_observed_area_delta']+row['future_observed_area_delta'])/NOMINAL_REQUESTS,
                            rel_tol=1e-10, abs_tol=1e-9):
                        raise ArithmeticError('settled position-cost decomposition failed')
                    if training.fingerprint(initial) != model_hashes['initial_model'] or training.fingerprint(final) != model_hashes['final_model']:
                        raise ArithmeticError('frozen model parameters changed during evaluation')
                    evidence.append(row)
                    training._write(output / 'pairs' / (tag + '.json'), row)
                    training._write(output / 'aggregate.json', _aggregate(evidence, protocol['planned_pairs']))
                    journal.data['completed_pairs'] = len(evidence)
                    journal.save()
        journal.data['state'] = 'completed'
        journal.save()
    except BaseException as error:
        journal.data.update(state='interrupted' if isinstance(error, KeyboardInterrupt) else 'error',
                            error=repr(error), traceback=traceback.format_exc(), completed_pairs=len(evidence))
        journal.save()
        raise
    return output
