"""EXP122 read-only D representation audit. No simulator stepping or learning.

Protocol is emitted before any decoding; fixed cases cannot be replaced on failure.
Run from the existing project root: python -B -m scripts.exp122_d_audit
"""
from __future__ import annotations

import gzip
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time
import re

import numpy as np
import torch

from edge_joint import adaptive_training as at
from edge_joint import matched_service as m
from edge_joint.lifecycle_learning import PlannedPlacementPolicy
from edge_d.world import stable_seed

ROOT = Path('runs/results/EXP122')
SEEDS = (20261113, 20261117)
PERIODS = (1, 85, 168)
EXPECTED_MODEL_SHA = {
    20261113: '657162537f6e0d59d6fb8a5953013e35f6248126f6c19baa3812a50ceb1220ad',
    20261117: '07dc7039ff1a56c9204016019e003488fad6da21d0136fea0b45f44449b139c3',
}
SOURCE_FILES = (
    'edge_d/placement.py', 'edge_d/world.py', 'edge_d/user_lifecycle.py',
    'edge_joint/lifecycle_learning.py', 'edge_joint/adaptive_training.py',
    'edge_joint/matched_service.py', 'configs/exp112_lifecycle.json',
    'runs/results/EXP114/resource_tables.json', 'scripts/exp122_d_audit.py',
)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    path = Path(path)
    if path.suffix == '.gz':
        return json.loads(gzip.decompress(path.read_bytes()))
    return json.loads(path.read_text(encoding='utf8'))


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(',', ':')), encoding='utf8')


def unpack(value):
    if isinstance(value, str):
        return np.unpackbits(np.frombuffer(bytes.fromhex(value), dtype=np.uint8)).reshape(28, 32).astype(bool)
    return np.asarray(value, dtype=bool)


def matrix_stats(env, matrix):
    assert matrix.shape == (28, 32) and matrix.any(1).all()
    used = matrix.T @ env.spec
    assert np.all(used <= env.capacity + 1e-7)
    demand = env.w.node_demand()[:, env.w.stage_service].T
    work = demand.sum(1) * env.w.stages[:, 0]
    # Descriptive proxies; never used as a physical reward or true dispatch label.
    uniform_work = (work[:, None] * matrix / matrix.sum(1)[:, None]).sum(0)
    ratios = uniform_work / env.w.nodes[:, 0]
    nearest = np.where(matrix[:, None, :], env.w.path_seconds_per_mbit[None, :, :], np.inf).min(2)
    return dict(
        matrix_hex=at.matrix_hex(matrix), replicas=int(matrix.sum()),
        stage_replicas=matrix.sum(1).tolist(), node_replicas=matrix.sum(0).tolist(),
        ram_ssd_used=used.tolist(), ram_ssd_utilization=(used / env.capacity).tolist(),
        uniform_dispatch_cpu_proxy=ratios.tolist(), uniform_dispatch_cpu_proxy_max=float(ratios.max()),
        offered_stage_work=work.tolist(),
        stage_capacity_proxy=(work / (matrix @ env.w.nodes[:, 0])).tolist(),
        access_to_nearest_replica_seconds_per_mbit_proxy=float((demand * nearest).sum() / demand.sum()),
    )


def history_usage(record, env):
    rows = record['rows']
    exposure = np.zeros((28, 32), dtype=int)
    dispatch = np.zeros((28, 32), dtype=np.int64)
    used_exposures = np.zeros_like(exposure)
    series = []
    for row in rows:
        matrix = unpack(row['active_matrix'])
        counts = np.zeros((28, 32), dtype=np.int64)
        for stage, node, count in row['dispatch_stage_node']:
            counts[stage, node] += count
        # Active jobs can belong to prior layouts, but dispatch must use current layout.
        assert not np.any((counts > 0) & ~matrix)
        exposure += matrix
        dispatch += counts
        used_exposures += matrix & (counts > 0)
        cpu = row['cpu']
        wired = row['wired']
        series.append(dict(
            period=row['period'], replicas=int(matrix.sum()),
            selected_replicas=int(np.count_nonzero(counts)),
            unused_in_window=int(np.count_nonzero(matrix & (counts == 0))),
            holding_cost=row['holding_cost'], switch_cost=row['switch_cost'],
            reward_raw=row['reward_raw'], requests=row['requests'],
            e2e_completed=row['e2e_completed'], e2e_penalized=row['e2e_penalized'],
            p99=row['p99'], censored=row['censored'],
            cpu_utilization=[v['utilization'] for v in cpu],
            cpu_work_pending=[v['work_pending'] for v in cpu],
            cpu_work_injected=[v['work_injected'] for v in cpu],
            cpu_end_jobs=[v['end_jobs'] for v in cpu],
            wired_work_pending=[v['work_pending'] for v in wired],
            wired_utilization=[v['utilization'] for v in wired],
            stage_node_dispatch=counts.tolist(), active_matrix=row['active_matrix'],
            ram_ssd_used=(matrix.T @ env.spec).tolist(),
        ))
    node_dispatch_work = (dispatch * env.w.stages[:, 0, None]).sum(0)
    cpu_util = np.asarray([r['cpu_utilization'] for r in series])
    node_pending = np.asarray([r['cpu_work_pending'] for r in series])
    never_used = (exposure > 0) & (dispatch == 0)
    pairs = []
    for k, n in zip(*np.where(exposure > 0)):
        pairs.append(dict(stage=int(k), node=int(n), exposure_GS=int(exposure[k, n]),
                          dispatches=int(dispatch[k, n]), selected_GS=int(used_exposures[k, n]),
                          never_selected_in_this_trajectory=bool(never_used[k, n])))
    return dict(
        interpretation='Observed use only: unselected windows or pairs do not prove absence of long-term, backup, or other-demand value.',
        periods=len(rows), metrics=record['metrics'],
        initial_matrix=rows[0]['active_matrix'],
        exposure_GS_by_stage_node=exposure.tolist(), dispatches_by_stage_node=dispatch.tolist(),
        selected_GS_by_stage_node=used_exposures.tolist(),
        distinct_ever_active=int(np.count_nonzero(exposure)), distinct_ever_used=int(np.count_nonzero(dispatch)),
        active_but_never_selected=int(never_used.sum()),
        total_replica_window_exposures=int(exposure.sum()),
        unused_replica_window_exposures=int((exposure - used_exposures).sum()),
        replica_window_unused_fraction=float((exposure - used_exposures).sum() / exposure.sum()),
        node_dispatch_work=node_dispatch_work.tolist(),
        node_cpu_utilization_mean=cpu_util.mean(0).tolist(),
        node_cpu_pending_max=node_pending.max(0).tolist(),
        stage_node_pairs=pairs, series=series,
    )


def training_history():
    """Read every registered DS update; no replay, policy call, or physics."""
    target = ROOT / 'd_training_history.json'
    assert not target.exists(), 'Preserve existing history audit'
    protocol = read('runs/results/EXP115/protocol.json')
    output = dict(physical_GS=0, new_learning_updates=0, seeds=[])
    for seed in SEEDS:
        runs = []
        for job in protocol['training'][str(seed)]['multi']:
            if not job['ds']:
                continue
            path = Path(f'runs/results/EXP115/multi/seed{seed}/compact/{job["name"]}.json')
            z = read(path)
            assert z['train'] and z['case'] == job['case'] and len(z['rows']) == 8
            runs.append(dict(name=job['name'], path=str(path), sha256=sha(path),
                             physical_training_start=job['case']['training_start'],
                             changes=z['changes'], metrics=z['metrics'],
                             rows=[{k: r[k] for k in ('period', 'gs', 'action', 'd_logp', 'd_credit',
                                   'reward_raw', 'e2e_completed', 'e2e_penalized', 'p99', 'censored',
                                   'holding_cost', 'switch_cost', 'active_replicas')} for r in z['rows']]))
        assert len(runs) == 672 and sum(r['changes']['d_samples'] for r in runs) == 5376
        summary = {}
        for label, subset in [('all', runs), ('first50', runs[:50]), ('last50', runs[-50:])]:
            summary[label] = dict(episodes=len(subset),
                d_value_mae=float(np.mean([r['changes']['d_value_mae'] for r in subset])),
                calibrated_advantage_mae=float(np.mean([r['changes']['d_actor_advantage_mae'] for r in subset])),
                preclip_gradient_median=float(np.median([r['changes']['d_gradient'] for r in subset])),
                clipped_updates=sum(r['changes']['d_gradient'] > 5 for r in subset),
                d_parameter_change_mean=float(np.mean([r['changes']['d_change'] for r in subset])),
                anchor_hamming_mean=float(np.mean([r['changes']['d_anchor_changed_bits'] for r in subset])),
                unchanged_anchors=sum(r['changes']['d_anchor_changed_bits'] == 0 for r in subset),
                raw_reward_mean=float(np.mean([v['reward_raw'] for r in subset for v in r['rows']])),
                censored=sum(v['censored'] for r in subset for v in r['rows']))
        output['seeds'].append(dict(seed=seed, summary=summary, runs=runs))
    write(target, output)
    print(json.dumps({x['seed']: x['summary'] for x in output['seeds']}), flush=True)


def plot_existing():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    results = read(ROOT / 'd_zero_r2_results.json')
    historical = read(ROOT / 'd_historical_usage_r2.json')
    history = read(ROOT / 'd_training_history.json')
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True)
    for ax, state in zip(axes.flat, results['states']):
        vals = [v for v in state['variants'] if v['label'] == 'coordinate']
        ax.bar(np.arange(92)-.17, [v['hamming_from_mean'] for v in vals[::2]], .34, label='-0.5')
        ax.bar(np.arange(92)+.17, [v['hamming_from_mean'] for v in vals[1::2]], .34, label='+0.5')
        ax.set(xlabel='Latent coordinate (0-7 global, 8-91 stage)', ylabel='Matrix changed bits',
               title=f"Seed {state['seed']} period {state['period']}")
        ax.axvline(7.5, color='grey', linewidth=.6)
    axes[0, 0].legend()
    fig.savefig(ROOT / 'd_coordinate_hamming.png', dpi=160); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    labels = [f"{s['seed']}\np{s['period']}" for s in results['states']]
    axes[0].bar(np.arange(6), [s['summary']['support_replicas'] for s in results['states']], label='Transport support')
    axes[0].bar(np.arange(6), [s['summary']['optional_added_replicas'] for s in results['states']],
                bottom=[s['summary']['support_replicas'] for s in results['states']], label='Optional additions')
    axes[0].set(xticks=np.arange(6), xticklabels=labels, ylabel='Mean layout replicas'); axes[0].legend()
    axes[1].boxplot([[v['hamming_from_mean'] for v in s['variants'] if v['label']=='Gaussian'] for s in results['states']], tick_labels=labels)
    axes[1].set(ylabel='Sample vs mean Hamming bits', title='32 predeclared Gaussian draws per state')
    fig.savefig(ROOT / 'd_replica_and_sampling.png', dpi=160); plt.close(fig)
    fig, axes = plt.subplots(2, 4, figsize=(15, 7), constrained_layout=True)
    for index, seed in enumerate(SEEDS):
        for rec in historical['records']:
            if rec['seed'] != seed:
                continue
            periods = [r['period'] for r in rec['series']]
            for j, key in enumerate(('reward_raw', 'e2e_completed', 'holding_cost')):
                axes[index, j].plot(periods, [r[key] for r in rec['series']], linewidth=.65, label=rec['method'])
            axes[index, 3].plot(periods, [sum(r['cpu_work_pending']) for r in rec['series']], linewidth=.65, label=rec['method'])
        for ax, name in zip(axes[index], ('Original reward', 'Period completed E2E (s)', 'Holding cost', 'CPU pending work (CU)')):
            ax.set(xlabel='Physical period', ylabel=name, title=f'Seed {seed}'); ax.legend()
    fig.savefig(ROOT / 'd_historical_raw_curves.png', dpi=160); plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True)
    for i, item in enumerate(history['seeds']):
        runs = item['runs']
        x = np.arange(1, len(runs) + 1)
        axes[i, 0].plot(x, [r['changes']['d_gradient'] for r in runs], linewidth=.6)
        axes[i, 0].set(ylabel='Preclip gradient norm', xlabel='Actual D update')
        for field, label in [('d_value_mae','Value MAE'), ('d_actor_advantage_mae','After offset MAE')]:
            axes[i, 1].plot(x, [r['changes'][field] for r in runs], linewidth=.6, label=label)
        axes[i, 1].legend(); axes[i, 1].set(xlabel='Actual D update', ylabel='Reward units')
        # Each eight-GS physical episode remains a separate segment.
        for run in runs:
            axes[i, 2].plot([run['physical_training_start']+r['period'] for r in run['rows']],
                            [r['reward_raw'] for r in run['rows']], color='C0', linewidth=.55)
        axes[i, 2].set(xlabel='Registered total training GS (T gaps retained)', ylabel='Raw original DS reward')
        for ax in axes[i]:
            ax.set_title(f"Seed {item['seed']}")
    fig.savefig(ROOT / 'd_historical_learning_raw.png', dpi=160); plt.close(fig)


def select_marginal():
    """Predeclare one low-use copy per seed using only periods 1..32."""
    target = ROOT / 'd_marginal_selection_static_initial.json'
    assert not target.exists(), 'Selection must not be silently changed'
    tables = read('runs/results/EXP114/resource_tables.json')
    spec = np.asarray([[r['ram'], r['ssd']] for r in tables['stages']])
    capacity = np.asarray([[r['available_ram'], r['available_ssd']] for r in tables['nodes']])
    result = dict(physical_GS=0,
        rule='Use historical dynamic P1 periods1..32 only: present all32 windows, dispatch count zero, still present in period32 active matrix, and in initial matrix with stage retaining coverage after deletion. Rank node prefix mean CPU utilization descending, then stage/node ascending. Fixed copy reused at periods33/113 of new initial-D-static trajectory; never reselect from later outcomes.',
        intervention_origin='New D0_KEEP_S physical snapshots; original layout is P1 period1 active_matrix at both periods. Historical dynamic usage is a biased selection aid and not actual past usage of the new static rollout.',
        supersedes='d_marginal_selection.json contains dynamic-P1 fork matrices, retained but must not be used for the new static fork.',
        selection_is_not_value_proof=True, seeds=[])
    for seed in SEEDS:
        path = Path(f'runs/results/EXP115/multi/seed{seed}/episodes/test.0.last.json')
        z = read(path)
        prefix = z['rows'][:32]
        counts = np.zeros((28,32), dtype=int)
        exposure = np.zeros_like(counts)
        for row in prefix:
            exposure += unpack(row['active_matrix'])
            for k,n,c in row['dispatch_stage_node']:
                counts[k,n] += c
        cpu = np.asarray([[v['utilization'] for v in r['cpu']] for r in prefix]).mean(0)
        old = unpack(prefix[-1]['active_matrix'])
        initial = unpack(prefix[0]['active_matrix'])
        eligible = [(int(k), int(n)) for k,n in zip(*np.where(old))
                    if old[k].sum() >= 2 and exposure[k,n] == 32 and counts[k,n] == 0
                    and initial[k,n] and initial[k].sum() >= 2]
        assert eligible
        k,n = min(eligible, key=lambda kn:(-cpu[kn[1]], kn[0], kn[1]))
        item = dict(seed=seed, source=str(path), source_sha256=sha(path), stage=k, node=n,
                    exposure_GS=int(exposure[k,n]), dispatches=int(counts[k,n]),
                    node_prefix_cpu_utilization_mean=float(cpu[n]), eligible_count=len(eligible),
                    removed_ram_ssd=spec[k].tolist(), interventions=[])
        for period in (33,113):
            before = initial.copy()
            after = before.copy(); after[k,n] = False
            legal = bool(before[k,n] and after.any(1).all() and np.all(after.T @ spec <= capacity + 1e-7))
            item['interventions'].append(dict(period=period, legal=legal,
                before_matrix=at.matrix_hex(before), after_matrix=at.matrix_hex(after),
                before_stage_replicas=int(before[k].sum()), after_stage_replicas=int(after[k].sum()),
                changed_bits=int(np.count_nonzero(before != after)),
                cpu_capacity_unchanged=True, request_deadlines_unchanged=True))
        result['seeds'].append(item)
    write(target,result)
    print(json.dumps(result),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', default='r1', help='Unique lowercase alphanumeric identity; never overwrites.')
    parser.add_argument('--history-only', action='store_true')
    parser.add_argument('--plot-only', action='store_true')
    parser.add_argument('--select-marginal', action='store_true')
    args = parser.parse_args()
    if args.history_only:
        training_history(); return
    if args.plot_only:
        plot_existing(); return
    if args.select_marginal:
        select_marginal(); return
    attempt = args.attempt
    assert re.fullmatch('[a-z0-9]+', attempt)
    prefix = 'd_zero' if attempt == 'r1' else f'd_zero_{attempt}'
    torch.set_num_threads(1)
    ROOT.mkdir(parents=True, exist_ok=True)
    outputs = [ROOT / name for name in (f'{prefix}_protocol.json', f'{prefix}_results.json', f'd_historical_usage_{attempt}.json')]
    assert not any(p.exists() for p in outputs), 'Do not overwrite a previous audit; preserve failure evidence.'
    inputs = []
    records = {}
    for seed in SEEDS:
        model = Path(f'runs/results/EXP115/multi/seed{seed}/models/last.pt')
        path = Path(f'runs/results/EXP115/multi/seed{seed}/episodes/test.0.last.json')
        p4path = Path(f'runs/results/comparison_evaluation/static_placement/jobs/seed{seed}/complete_result.json.gz')
        assert sha(model) == EXPECTED_MODEL_SHA[seed]
        records[seed] = read(path)
        inputs.append(dict(seed=seed, model=str(model), model_sha256=sha(model),
                           history=str(path), history_sha256=sha(path),
                           p4_history=str(p4path), p4_history_sha256=sha(p4path),
                           case=records[seed]['case']))
    protocol = dict(
        experiment='EXP122-D-zero', attempt=attempt, physical_GS=0, learning_updates=0,
        source_head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        source_sha256={p: sha(p) for p in SOURCE_FILES}, models_and_histories=inputs,
        periods=list(PERIODS), per_state_decodes=219, total_decodes=1314,
        coordinate_perturbations='Each of 92 coordinates, +sigma and -sigma; sigma=0.5.',
        gaussian_samples_per_state=32,
        decoder_keys='Exact formal case.decoder, fixed for every decode within a state.',
        sample_keys={f'{s}:{p}': stable_seed('EXP122', s, p, 'D-draws') for s in SEEDS for p in PERIODS},
        variants=['mean', 'mean_optional_additions_disabled_support_diagnostic', 'zero_latent_diagnostic', 'coordinate_perturbations', 'Gaussian32'],
        reconstruction='Original frozen world and demand-only advance; row old_matrix; exact base/mean check where first-period observation was saved, otherwise exact demand and candidate check. Reject any mismatch. No queue simulation.',
        selection='Predeclared periods 1,85,168 of already-seen formal test.0, not new generalization evidence.',
        limits='No physical benefits, full reachability, optimality, or causal value inferred from representation statistics. Support-only is diagnostic and never executed.',
    )
    write(outputs[0], protocol)
    m.ROOT = ROOT / 'd_zero_worlds'
    m.ARM = 'multi'
    candidate = read('runs/results/EXP115/protocol.json')['candidate']
    result = dict(protocol=str(outputs[0]), states=[], models=[], comparisons=[], physical_GS=0, learning_updates=0)
    historical = dict(physical_GS=0, inputs=inputs, records=[])
    tick = time.perf_counter()
    for info in inputs:
        seed = info['seed']
        cfg = m.c.r.settings(seed)
        saved = torch.load(info['model'], map_location='cpu', weights_only=False)
        d = PlannedPlacementPolicy().eval().requires_grad_(False)
        d.load_state_dict(saved['state']['d'])
        before = m.c.r.old.weights_digest(d.state_dict())
        assert before == saved['state']['hashes']['D']
        result['models'].append(dict(seed=seed, hash=before, parameter_count=sum(p.numel() for p in d.parameters()),
                                     parameter_shapes={k: list(v.shape) for k, v in d.state_dict().items()},
                                     d_updates=saved['state']['d_updates'], cfg=vars(cfg)))
        env = m._world(info['case'], candidate)
        seed_states = []
        for period in PERIODS:
            while env.w.plan_period < period:
                env.w.advance()
            row = records[seed]['rows'][period - 1]
            env.old = unpack(row['old_matrix'])
            env.w.t = float(row['start'])
            base = d.features(env)
            assert np.allclose(env.w.node_demand().sum(0), row['demand_by_service'], atol=1e-11, rtol=1e-11), 'Demand reconstruction mismatch'
            if 'placement_observation' in row:
                saved_base = np.asarray(row['placement_observation']['base'], dtype=np.float32)
                assert np.array_equal(base.numpy(), saved_base), 'D input reconstruction mismatch'
            with torch.no_grad():
                mean = d.mean_from_features(base).numpy()
            if 'placement_observation' in row:
                assert np.array_equal(mean, np.asarray(row['placement_observation']['mean'], dtype=np.float32)), 'D mean mismatch'
            stage_mean = mean[8:].reshape(28, 3)
            state = dict(seed=seed, period=period, case=info['case']['id'],
                         decoder_key=info['case']['decoder'], sample_key=protocol['sample_keys'][f'{seed}:{period}'],
                         demand_by_service=row['demand_by_service'], old_matrix=row['old_matrix'],
                         saved_candidate_matrix=row['candidate_matrix'], mean=mean.tolist(), observation=base.tolist(),
                         stage_controls_tanh=np.tanh(stage_mean).tolist(),
                         stage_control_saturation_abs_gt_095=int(np.count_nonzero(np.abs(np.tanh(stage_mean)) > .95)),
                         variants=[])
            mean_matrix = None

            def run(label, latent, optional=True, **meta):
                nonlocal mean_matrix
                proposal = at.decode_placement(cfg, env, latent, info['case']['decoder'], include_optional=optional)
                matrix = proposal.matrix
                if mean_matrix is None:
                    mean_matrix = matrix.copy()
                    assert at.matrix_hex(matrix) == row['candidate_matrix'], 'Mature candidate reconstruction mismatch'
                st = matrix_stats(env, matrix)
                st.update(label=label, latent=latent.tolist(), hamming_from_mean=int(np.count_nonzero(matrix != mean_matrix)),
                          coverage_fallback=proposal.coverage_fallback, inventory_reroutes=proposal.inventory_reroutes,
                          transport_cpu_ceiling=proposal.transport_cpu_ceiling, global_cpu_lb=proposal.global_cpu_lb, **meta)
                state['variants'].append(st)

            run('mean', mean)
            run('mean_optional_additions_disabled_support_diagnostic', mean, False)
            run('zero_latent_diagnostic', np.zeros_like(mean))
            for coordinate in range(92):
                for sign in (-1, 1):
                    latent = mean.copy()
                    latent[coordinate] += sign * cfg.sigma
                    run('coordinate', latent, coordinate=coordinate, sign=sign)
            rng = np.random.default_rng(state['sample_key'])
            for sample in range(32):
                latent = mean + cfg.sigma * rng.normal(size=mean.shape).astype(np.float32)
                run('Gaussian', latent, sample=sample)
            assert len(state['variants']) == 219
            coords = [v for v in state['variants'] if v['label'] == 'coordinate']
            samples = [v for v in state['variants'] if v['label'] == 'Gaussian']
            state['summary'] = dict(
                mean_replicas=state['variants'][0]['replicas'], support_replicas=state['variants'][1]['replicas'],
                optional_added_replicas=state['variants'][0]['replicas'] - state['variants'][1]['replicas'],
                coordinate_nochange_directions=sum(v['hamming_from_mean'] == 0 for v in coords),
                coordinate_unique_matrices=len({v['matrix_hex'] for v in coords}),
                Gaussian_unique_matrices=len({v['matrix_hex'] for v in samples}),
                Gaussian_hamming_mean=float(np.mean([v['hamming_from_mean'] for v in samples])),
                Gaussian_replicas_mean=float(np.mean([v['replicas'] for v in samples])),
                fallback_decodes=sum(v['coverage_fallback'] for v in state['variants']),
                rerouted_decodes=sum(v['inventory_reroutes'] > 0 for v in state['variants']),
            )
            result['states'].append(state)
            seed_states.append(state)
            write(ROOT / f'{prefix}_state_seed{seed}_p{period}.json', state)
            print(json.dumps(dict(seed=seed, period=period, seconds=time.perf_counter() - tick, **state['summary'])), flush=True)
        for i, left in enumerate(seed_states):
            for right in seed_states[i + 1:]:
                lm, rm = unpack(left['saved_candidate_matrix']), unpack(right['saved_candidate_matrix'])
                result['comparisons'].append(dict(seed=seed, periods=[left['period'], right['period']],
                                                   candidate_hamming=int(np.count_nonzero(lm != rm)),
                                                   mean_l2=float(np.linalg.norm(np.asarray(left['mean']) - right['mean'])),
                                                   interpretation='Demand and old layout both differ; not isolated demand sensitivity.'))
        assert m.c.r.old.weights_digest(d.state_dict()) == before
        assert sha(info['model']) == info['model_sha256']
        p4 = read(info['p4_history'])
        assert p4['case'] == info['case']
        for name, record in [('P1', records[seed]), ('P4', p4)]:
            historical['records'].append(dict(seed=seed, method=name, **history_usage(record, env)))
    result.update(actual_decodes=sum(len(s['variants']) for s in result['states']), elapsed_seconds=time.perf_counter() - tick,
                  source_sha256_after={p: sha(p) for p in SOURCE_FILES})
    assert result['actual_decodes'] == 1314
    assert result['source_sha256_after'] == protocol['source_sha256']
    write(outputs[1], result)
    write(outputs[2], historical)
    print(json.dumps(dict(complete=True, physical_GS=0, actual_decodes=1314, elapsed_seconds=result['elapsed_seconds'])), flush=True)


if __name__ == '__main__':
    main()
