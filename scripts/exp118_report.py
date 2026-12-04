"""Export EXP118 compact evidence and plots from completed physical receipts."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from edge_joint import runtime as core


ROOT = Path('runs/results/EXP118')
JOBS = ('control.20261205', 'aligned.20261205', 'smoke.20261204')
LABELS = ('Original T', 'T with pressure prior', 'Smoke with pressure prior')
COLORS = ('#4f6279', '#107876', '#7552a5')


def read_if_present(path):
    return core.read(path) if path.is_file() else None


def step_record(row):
    replicas = row['active_replicas']
    audit = row.get('timing_audit')
    pressure = None if not audit else [max(audit[key]) for key in ('pressure_old', 'pressure_new')]
    return dict(period=row['period'], reward=row['reward_raw'],
                completed=row.get('true_completed', row['completed']), requests=row['requests'],
                mean_e2e=row['e2e_completed'], mean_penalized=row['e2e_penalized'], p99=row['p99'],
                censored=row['censored'], dropped=row['drops'], in_flight=row['backlog_out'],
                replicas=sum(replicas) if isinstance(replicas, list) else replicas,
                holding_cost=row['holding_cost'], switch_cost=row['switch_cost'], action=row['action'],
                changed=row['old_matrix']!=row['active_matrix'], pressure=pressure,
                S_updates_at_action=row.get('s_updates_at_decision'), T_updates_at_action=row.get('T_updates_at_action'))


def receipt(path):
    record = core.read(path)
    return dict(job=path.stem, case=record['case']['id'], request_identity=record.get('user_trace_hash'),
                metrics=record['metrics'], model_hashes=record.get('model_hashes'),
                model_counts=record.get('model_counts', record.get('counts')),
                complete_episode=record.get('complete_episode', True), seconds=record['seconds'],
                training_gs=record.get('training_gs'), rows=[step_record(row) for row in record['rows']])


def study_job(root):
    compact = root/'compact'
    job = {k:read_if_present(root/f'{k}.json') for k in ('initialization', 'completion', 'physical_budget', 'stopped')}
    job['training'] = [receipt(p) for pattern in ('DS.base.*.json', 'T.bounded.json') for p in sorted(compact.glob(pattern))]
    job['evaluation'] = [receipt(p) for pattern in ('validation.*.json', 'holdout.200.json') for p in sorted(compact.glob(pattern))]
    if job['completion']:
        job['checkpoints'] = {path.stem:dict(bytes=path.stat().st_size, sha256=core.sha(path))
                              for path in (root/'models/best.pt', root/'models/last.pt') if path.is_file()}
        assert job['checkpoints']['last']['sha256']==job['completion']['model_sha256']
    return job


def holdout(job):
    return next((r for r in job['evaluation'] if r['job']=='holdout.200'), None)


def verify_pair(control, pressure):
    if not control['completion'] or not pressure['completion']:
        return
    assert control['initialization']['hashes']==pressure['initialization']['hashes']
    assert len(control['training'])==len(pressure['training'])==5
    for a, b in zip(control['training'], pressure['training'], strict=True):
        assert (a['case'], a['request_identity'])==(b['case'], b['request_identity'])
        if a['job'].startswith('DS.'):
            assert a['rows']==b['rows']
    a, b = holdout(control), holdout(pressure)
    assert a['case']==b['case'] and a['request_identity']==b['request_identity']
    assert a['model_hashes']['D']==b['model_hashes']['D']
    assert a['model_hashes']['S_online']==b['model_hashes']['S_online']


def training_plot(jobs):
    fig, axes = plt.subplots(3, 1, figsize=(10.3, 7.2), sharex=True, layout='constrained')
    for ax, job, label, color in zip(axes, jobs, LABELS, COLORS, strict=True):
        offset = 0
        for episode in job['training']:
            rows = episode['rows']
            ax.plot([offset+r['period'] for r in rows], [r['reward'] for r in rows],
                    '.-', color=color, lw=.85, ms=2.6)
            offset += len(rows)
            ax.axvline(offset + .5, lw=.65, color='#b5bac0', ls=':')
        ax.set(title=label, ylabel='Raw reward')
        ax.grid(axis='y', alpha=.2)
    axes[-1].set_xlabel('Physical training GS (line stops at each episode boundary)')
    fig.savefig(ROOT/'training_raw_reward.png', dpi=165)
    plt.close(fig)


def paired_plot(development, control, pressure):
    pairs = []
    if development:
        pairs.append(('Seen stress world\nFrozen EXP117 weights', development['control'], development['pressure']))
    final_control, final_prior = holdout(control), holdout(pressure)
    if final_control and final_prior:
        pairs.append(('Independent world\nTraining GS200', final_control['metrics'], final_prior['metrics']))
    if not pairs:
        return
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 6.3), layout='constrained')
    headings = (('reward_sum', 'Original reward sum', 1, 1),
                ('task_e2e', 'Completed-request mean E2E (ms)', 1_000, 1),
                ('censored', 'Requests censored at scoring cutoffs', 1, 0),
                ('severe', 'Windows with reward ≤ −20', 1, 0))
    positions = np.arange(len(pairs))
    for ax, (key, title, scale, precision) in zip(axes.flat, headings, strict=True):
        for i, (color, name) in enumerate(zip(COLORS[:2], LABELS[:2], strict=True)):
            heights = [pair[i+1][key]*scale for pair in pairs]
            bars = ax.bar(positions+(i-.5)*.32, heights, width=.30, color=color, label=name, zorder=2)
            ax.bar_label(bars, labels=[f'{v:,.{precision}f}' for v in heights], fontsize=8, padding=3)
        ax.set(title=title, xticks=positions, xticklabels=[pair[0] for pair in pairs])
        ax.margins(y=.19)
        ax.grid(axis='y', alpha=.26, zorder=0)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside upper center', ncols=2, frameon=False)
    fig.savefig(ROOT/'paired_evaluation.png', dpi=165)
    plt.close(fig)


def report():
    plan = core.read(ROOT/'protocol.json')
    jobs = [study_job(ROOT/name) for name in JOBS]
    development = read_if_present(ROOT/'development/paired.json')
    verify_pair(jobs[0], jobs[1])
    evidence = dict(experiment=plan['experiment'], source_commit=plan['source_commit'],
                    protocol=core.fp(plan), development=development,
                    admission=read_if_present(ROOT/'admission.json'), jobs=dict(zip(JOBS, jobs, strict=True)))
    core.write(ROOT/'lightweight_evidence.json', evidence)
    if any(job['training'] for job in jobs):
        training_plot(jobs)
    paired_plot(development, jobs[0], jobs[1])


if __name__=='__main__':
    report()
