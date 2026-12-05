"""Read-only, zero-physical-GS postmortem of EXP124 value and S credit failure.

Loads sealed checkpoints and original logs. Only writes a new audit JSON. The
state-aliasing demonstration changes an in-memory copy of completed history,
never a physical rollout or a source snapshot.
"""
from __future__ import annotations

import json
from pathlib import Path

import cloudpickle
import numpy as np
import torch

from edge_joint.system_scheduler import central_state


ROOT = Path('runs/results/EXP124')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def json_lines(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf8').splitlines() if line.strip()]


def linear_tanh_bound(state, head):
    # The preceding representation is elementwise tanh, hence |h_i| <= 1.
    return float(state[head + '.weight'].abs().sum() + state[head + '.bias'].abs().sum())


def source_references():
    needles = {
        'edge_joint/core_value.py': ['def selected(', 'vloss=F.smooth_l1_loss', 'self.optimizer.step()'],
        'edge_joint/joint_value.py': ['self.output = nn.Sequential', 'return self.output('],
        'edge_joint/system_scheduler.py': ['def central_state(', 'class CentralValue', 'def publish(',
                                            'def _update(', 'aloss=-', 'vloss=F.smooth_l1_loss'],
        'scripts/exp124_train.py': ['bootstrap=0. if terminal', 'advantage=float(target-item',
                                    'value=L.value.update(batch)'],
    }
    result = {}
    for name, patterns in needles.items():
        content = Path(name).read_text(encoding='utf8').splitlines()
        result[name] = {pattern: [i for i, line in enumerate(content, 1) if pattern in line] for pattern in patterns}
    return result


def aliasing_example():
    filename = ROOT / 'diagnostic_snapshots/eval.test.C.20320111.gs336.p9.pt'
    saved = torch.load(filename, map_location='cpu', weights_only=False)
    physical = cloudpickle.loads(saved['physical'])['state']
    env, sim = physical['e'], physical['sim']
    current = next(request for request in sim.requests if request.finish is None
                   and request.index < len(env.c.services[request.arrival.service]))
    before = central_state(env, sim, current, 9)
    cohort = [request for request in sim.requests if 168 <= request.arrival.time < 192]
    completed = next(request for request in cohort
                     if request.finish is not None and request.finish + .01 < sim.now)
    original_finish = completed.finish
    completed.finish += .01
    after = central_state(env, sim, current, 9)
    delta = completed.finish - original_finish
    assert np.array_equal(before, after)
    return {
        'snapshot': str(filename), 'sim_time': sim.now, 'period': 9,
        'current_request': current.id, 'modified_completed_history_request': completed.id,
        'known_cohort_N': len(cohort), 'completed_delay_sum_delta_seconds': delta,
        'next_delayed_macro_credit_delta': -10 * delta / len(cohort) / .99,
        'central_state_bitwise_identical': True, 'original_file_modified': False,
        'interpretation': 'The S critic input omits an already-known completed-cohort delay accumulator that changes its next delayed reward. This demonstrates observation aliasing for the delayed-return target.',
        'limit': 'In-memory representation counterexample only. No alternative physical trajectory was simulated; it does not quantify the failure contribution.',
    }


def build():
    arms = []
    for seed in (20320111, 20320112):
        for arm in 'ABC':
            checkpoint = ROOT / 'models' / f'{arm}.{seed}.gs336.pt'
            state = torch.load(checkpoint, map_location='cpu', weights_only=False)['state']
            updates = json_lines(ROOT / 'updates' / f'train.{arm}.{seed}.jsonl')
            credits = [credit for update in updates for credit in update['credits']]
            online = state['value']['online']
            bounds = {head: linear_tanh_bound(online, head) for head in ('v_head', 'keep_head', 'redeploy_head')}
            targets = np.array([credit['return_target'] for credit in credits])
            baseline = np.array([credit['baseline'] for credit in credits])
            test = read(ROOT / 'jobs' / f'eval.test.{arm}.{seed}.gs336' / 'summary.json')
            q = np.array([row['q_macro'] for row in test['rows']])
            record = {
                'seed': seed, 'arm': arm, 'checkpoint': str(checkpoint),
                'D_samples': len(credits), 'macro_updates': len(updates),
                'mean_factual_nstep_target': float(targets.mean()),
                'min_factual_nstep_target': float(targets.min()),
                'max_factual_nstep_target': float(targets.max()),
                'mean_behavior_baseline': float(baseline.mean()),
                'positive_D_advantages': int(np.sum(targets - baseline > 0)),
                'D_clipped_updates': sum(update['D_grad_norm'] > 5 for update in updates),
                'final_V_Q_output_absolute_bounds': bounds,
                'collected_targets_exceed_final_V_bound': int(np.sum(np.abs(targets) > bounds['v_head'])),
                'collected_targets_guaranteed_Huber_linear_region_under_final_V': int(np.sum(np.abs(targets) > bounds['v_head'] + 1)),
                'value_MAE_first': updates[0]['value']['value_MAE'],
                'value_MAE_last': updates[-1]['value']['value_MAE'],
                'Q_MAE_last': updates[-1]['value']['q_MAE'],
                'shared_V_Q_gradient_cosine_last': updates[-1]['value']['shared_V_Q_gradient_cosine'],
                'test_KEEP': test['metrics']['keep'], 'test_REDEPLOY': test['metrics']['redeploy'],
                'test_Q_min': q.min(axis=0).tolist(), 'test_Q_max': q.max(axis=0).tolist(),
                'test_mean_raw_reward': test['metrics']['reward'],
                'test_censored': test['metrics']['censored'],
            }
            if arm == 'C':
                scheduling = json_lines(ROOT / 's_updates' / f'train.{arm}.{seed}.jsonl')
                count = sum(update['samples'] for update in scheduling)
                sparse = sum(update['reward_nonzero'] for update in scheduling)
                record['system_S'] = {
                    'updates': len(scheduling), 'samples': count, 'nonzero_reward_intervals': sparse,
                    'nonzero_fraction': sparse / count,
                    'value_MAE_first': scheduling[0]['value_MAE'],
                    'value_MAE_last': scheduling[-1]['value_MAE'],
                    'entropy_first': scheduling[0]['entropy'], 'entropy_last': scheduling[-1]['entropy'],
                    'actor_gradient_norm_first': scheduling[0]['grad_norm'],
                    'actor_gradient_norm_last': scheduling[-1]['grad_norm'],
                    'critic_final_absolute_output_bound': linear_tanh_bound(state['s']['critic'], 'net.4'),
                }
            arms.append(record)
    timing = []
    for period in (9, 85, 129):
        record = read(ROOT / 'jobs' / f'diag.T.p{period}.redeploy' / 'summary.json')
        timing.append({
            'period': period, 'candidate_equals_old': record['candidate'] == record['rows'][0]['old_matrix'],
            'executed_layout_unchanged': record['rows'][0]['active_matrix'] == record['rows'][0]['old_matrix'],
            'predicted_delta_Q': record['predicted_delta_q'],
        })
    return {
        'physical_GS': 0, 'gradient_updates': 0, 'historical_files_modified': False,
        'source_references': source_references(), 'arms': arms,
        'T_calibration_candidate_equivalence': timing,
        'paired_frozen_diagnostics': read(ROOT / 'diagnostics' / 'paired_summary.json'),
        'S_delayed_reward_state_aliasing': aliasing_example(),
        'interpretation_limits': [
            'Final checkpoint output bounds describe these actual weights, not a permanent function-class bound.',
            'Stored n-step targets are collected bootstrap targets, not true optimal long-horizon values.',
            'Huber-region counts are guaranteed when comparing stored targets with final V; they do not reconstruct every historical gradient.',
            'All-negative advantages with an inaccurate baseline raise variance but do not alone prove a biased full-return policy-gradient estimator.',
            'Conserved delayed credit remains sparse. Sparsity and baseline error are observed; their exact causal contribution needs separate controlled validation.',
            'T diagnostics used identical old/candidate layouts and thus did not test discrimination among different layouts.',
        ],
    }


if __name__ == '__main__':
    result = build()
    destination = ROOT / 'postmortem' / 'credit_failure.json'
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf8')
    print(destination)
