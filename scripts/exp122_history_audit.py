"""EXP122 zero-GS historical attribution. Reads only; never invokes a simulator."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import gzip
import json
from pathlib import Path
import subprocess

import numpy as np
import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[1]
SEEDS = (20261113, 20261117)
CONSUMED: dict[str, str] = {}


def sha(path):
    path = Path(path)
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def consume(path):
    path = ROOT / path
    CONSUMED[path.relative_to(ROOT).as_posix()] = sha(path)
    return path


def read(path):
    return json.loads(consume(path).read_text(encoding='utf-8'))


def stats(a):
    a = np.asarray(a, dtype=float)
    return dict(n=len(a), mean=float(a.mean()), minimum=float(a.min()),
                median=float(np.median(a)), p90=float(np.quantile(a, .9)), maximum=float(a.max())) if len(a) else dict(n=0)


def selected_metrics(d):
    m = d['metrics']
    return {k: m.get(k) for k in ('requests', 'task_e2e', 'task_penalized', 'completed_p95',
        'completed_p99', 'p99', 'reward', 'reward_sum', 'holding', 'initial', 'switch', 'total',
        'changes', 'redeploy', 'keep', 'censored', 'severe', 'worst_reward', 'cpu_peak', 'link_peak', 'utility_eval1')}


class TimingNetwork(nn.Module):
    """Exact read-only structural copy, independent of experiment module ROOT globals."""
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(74, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU())
        self.value = nn.Linear(16, 1)
        self.advantage = nn.Linear(16, 2)

    def forward(self, x):
        z = self.encoder(x)
        a = self.advantage(z)
        return self.value(z) + a - a.mean(-1, keepdim=True)


def training_audit(seed, series):
    base = Path(f'runs/results/EXP115/multi/seed{seed}')
    completion = read(base / 'completion.json')
    phases = {}
    for group, pattern in [('DS.base', 'DS.base.*.json'), ('DS.alt', 'DS.alt.*.json')]:
        files = sorted((ROOT / base / 'compact').glob(pattern))
        counts, actions, samples, terminals, changed, gradients = Counter(), Counter(), 0, 0, Counter(), []
        for f in files:
            d = read(f.relative_to(ROOT))
            counts.update(d['updates'])
            terminals += bool(d['true_terminal'])
            for k in d['before']:
                changed[k] += d['before'][k] != d['after'][k]
            for row in d['rows']:
                actions[row['action']] += 1
                samples += row.get('d_logp') is not None
            series.append(dict(seed=seed, label=d['run'], train=True, kind='DS',
                rows=[{k: row.get(k) for k in ('period', 'gs', 'reward_raw', 'e2e_completed',
                    'e2e_penalized', 'holding_cost', 'switch_cost', 'active_replicas', 'censored',
                    'p99', 'backlog_out', 's_updates_at_decision')} for row in d['rows']]))
        phases[group] = dict(episodes=len(files), physical_gs=sum(actions.values()),
            action_counts=dict(actions), actual_D_samples=samples, gradients=dict(counts),
            true_terminals=terminals, model_hash_changed_episodes=dict(changed))
    timing = []
    for f in sorted((ROOT / base / 'updates').glob('T.*.jsonl')):
        rows = [json.loads(x) for x in consume(f.relative_to(ROOT)).read_text().splitlines() if x.strip()]
        comp = read(base / 'compact' / (f.stem + '.json'))
        cross = sum(any(v != r['ds_version'] for v in r['sampled_versions']) for r in rows)
        timing.append(dict(label=f.stem, physical_gs=len(comp['rows']), transitions=len(comp['rows'])-1,
            updates=len(rows), source_ds_version=comp['ds_version'], full_DS_state_frozen=comp['full_DS_state_frozen'],
            first_update_period=rows[0]['period'], first_eligible=rows[0]['eligible_unique_transitions'],
            first_total_pool=rows[0]['pool_size'], updates_with_less_than_64_eligible=sum(r['eligible_unique_transitions'] < 64 for r in rows),
            eligible=stats([r['eligible_unique_transitions'] for r in rows]),
            batch_unique=stats([r['batch_unique_transitions'] for r in rows]),
            gradient=stats([r['gradient'] for r in rows]), td_mae=stats([r['td_mae'] for r in rows]),
            mixed_version_updates=cross, with_replacement=all(r['sampling_with_replacement'] for r in rows)))
        series.append(dict(seed=seed, label=comp['run'], train=True, kind='T',
            rows=[{k: row.get(k) for k in ('period', 'gs', 'reward_raw', 'e2e_completed',
                'e2e_penalized', 'holding_cost', 'switch_cost', 'active_replicas', 'censored',
                'p99', 'backlog_out', 'T_updates_at_action')} for row in comp['rows']]))
    scales = read(base / 'sealed_scales.json')
    assert sum(x['updates'] for x in timing) == completion['counts']['T'] == 3214
    assert sum(x['physical_gs'] for x in phases.values()) + sum(x['physical_gs'] for x in timing) == 7056
    return dict(seed=seed, completion=completion, DS=phases, T=timing,
        scales={k: v for k, v in scales.items() if k != 'source_hashes'},
        physical_budget_includes_validation_and_tests=read(base / 'physical_budget.json'))


def timing_evaluation(seed, series):
    base = Path(f'runs/results/EXP115/multi/seed{seed}')
    checkpoint = torch.load(consume(base / 'models/last.pt'), map_location='cpu', weights_only=False)
    t = checkpoint['state']['t']
    online, target = TimingNetwork().eval(), TimingNetwork().eval()
    online.load_state_dict(t['online']); target.load_state_dict(t['target'])
    pairs, audits = [], []
    selected_opening = None
    for i in range(4):
        a = read(base / f'compact/test.{i}.last.json')
        b = read(base / f'compact/test.{i}.2h.json')
        same_ds = all(a['model_hashes'][k] == b['model_hashes'][k] for k in ('D', 'S_online', 'S_target'))
        same_external = a['user_trace_hash'] == b['user_trace_hash'] and a['external_step_hashes'] == b['external_step_hashes']
        assert same_ds and same_external
        ma, mb = selected_metrics(a), selected_metrics(b)
        pairs.append(dict(seed=seed, case=a['case'], user_trace_hash=a['user_trace_hash'],
            exact_external_step_hashes=same_external, same_DS_weights=same_ds, autonomous=ma, every2h=mb,
            autonomous_minus_every2h={k: ma[k]-mb[k] for k in ma if ma[k] is not None and mb[k] is not None}))
        rows = a['rows'][1:]
        if i == 0:
            eligible = [r for r in rows if 5 <= r['period'] <= 8 and r['old_matrix'] != r['candidate_matrix']]
            chosen = min(eligible, key=lambda r: abs(r['q_centered'][1]-r['q_centered'][0]))
            selected_opening = dict(rule='p5..8, old!=candidate, minimum abs online Q gap; no outcome selection',
                case=a['case'], source=(base/'compact/test.0.last.json').as_posix(),
                old_matrix=chosen['old_matrix'], candidate_matrix=chosen['candidate_matrix'],
                period=chosen['period'], q_centered=chosen['q_centered'], original_action=chosen['t_action'],
                eligible_period_gaps=[[r['period'],abs(r['q_centered'][1]-r['q_centered'][0])] for r in eligible],
                historical_168GS_seconds=a['seconds'])
        x = torch.tensor([[*r['timing_observation'], (169-r['period'])/167] for r in rows], dtype=torch.float32)
        with torch.no_grad():
            q, qt = online(x).numpy(), target(x).numpy()
        logged = np.array([r['q_centered'] for r in rows])
        gap = q[:, 1]-q[:, 0]
        audits.append(dict(seed=seed, case=i, n=len(rows),
            log_replay_max_abs_error=float(np.max(np.abs(q-logged))),
            online_target_argmax_disagree=int(np.sum(q.argmax(1) != qt.argmax(1))),
            online_target_abs_error=stats(np.abs(q-qt).ravel()), absolute_gap=stats(abs(gap)),
            gap_abs_below_1e3=int(np.sum(abs(gap) < 1e-3)),
            online_argmax_matches_executed=bool(np.array_equal(q.argmax(1), [r['t_action'] for r in rows])),
            periods=[dict(period=r['period'], action=r['t_action'], q=q[j].tolist(), target_q=qt[j].tolist(),
                candidate=r['candidate_matrix'], old=r['old_matrix'], age=r['timing_audit']['age'],
                drift=r['timing_audit']['drift'], holding_old=r['timing_audit']['holding_old'],
                holding_new=r['timing_audit']['holding_new']) for j,r in enumerate(rows)]))
        for label, d in [('last', a), ('2h', b)]:
            series.append(dict(seed=seed, label=f'test.{i}.{label}', train=False, kind='evaluation',
                rows=[{k: r.get(k) for k in ('period','reward_raw','e2e_completed','e2e_penalized',
                    'holding_cost','switch_cost','active_replicas','censored','p99','backlog_out')} for r in d['rows']]))
    versions = Counter(r['ds_version'] for r in t['replay'])
    return dict(seed=seed, source_sha256=CONSUMED[(base/'models/last.pt').as_posix()],
        network_parameters=sum(p.numel() for p in online.parameters()),
        replay_versions=dict(versions), current_eligible=versions[t['versioning']['current']],
        replay_total=len(t['replay']), holdout_policy_pairs=pairs, online_target_audit=audits,
        predecision_only_T_opening=selected_opening,
        available_keep_evaluations=[f.name for f in (ROOT/base/'compact').glob('*keep*')])


def formal_comparisons(seed):
    base = Path('runs/results/comparison_evaluation')
    ds = {p: read(base/f'eight_scenarios/jobs/baseline.{name}.{seed}/summary.json')
          for p,name in [('P1','proposed'),('P3','deterministic')]}
    ds['P4'] = read(base/f'static_placement/jobs/seed{seed}/summary.json')
    solution_path = base/f'static_placement/solutions/baseline/seed{seed}/solution.json'
    solution = read(solution_path)
    assert ds['P4']['matrix'] == solution['matrix']
    assert len({d['request_identity'] for d in ds.values()}) == 1
    assert len({d['source_sha256'] for d in ds.values()}) == 1
    assert all(d['physical_gs'] == 168 and d['tail_seconds'] == 8 and d['new_gradients'] == 0 for d in ds.values())
    request_files = [base/f'eight_scenarios/jobs/baseline.{name}.{seed}/request_identity.json.gz'
        for name in ('proposed','deterministic')]
    request_files.append(base/f'static_placement/jobs/seed{seed}/request_identity.json.gz')
    ledgers=[]
    for path in request_files:
        with gzip.open(consume(path),'rt',encoding='utf-8') as f:
            ledger=json.load(f)
        identity=hashlib.sha256(json.dumps(ledger,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        assert identity==ds['P1']['request_identity']
        ledgers.append(ledger)
    assert ledgers[0]==ledgers[1]==ledgers[2]
    rows = ds['P1']['rows']
    out = dict(seed=seed, exact_request_identity=ds['P1']['request_identity'],
        requests=ds['P1']['requests'], source_sha256=ds['P1']['source_sha256'],
        raw_request_ledgers_equal=True,
        historical_seconds={p:d['seconds'] for p,d in ds.items()},
        metrics={p:selected_metrics(d) for p,d in ds.items()},
        P1_P3_different_T_commands=sum(x['action']!=y['action'] for x,y in zip(rows,ds['P3']['rows'])),
        P1_P3_different_active_matrices=sum(x['active_matrix']!=y['active_matrix'] for x,y in zip(rows,ds['P3']['rows'])),
        average_replicas={p:float(np.mean([sum(int(c, 16).bit_count() for c in r['active_matrix'])
            for r in d['rows']])) for p,d in ds.items()},
        P4_matrix_path=solution_path.as_posix(), P4_matrix=solution['matrix'],
        P1_initial_matrix_hex=rows[0]['active_matrix'],
        P1_initial_matrix_source=(base/f'eight_scenarios/jobs/baseline.proposed.{seed}/summary.json').as_posix())
    out['differences_vs_P1']={p:{k:out['metrics'][p][k]-out['metrics']['P1'][k]
        for k in out['metrics'][p] if out['metrics'][p][k] is not None and out['metrics']['P1'][k] is not None} for p in ('P3','P4')}
    return out


def historical_negative():
    d = read('runs/results/EXP117/lightweight_evidence.json')
    pairs = []
    for seed in (20261205, 20261206):
        a,b = d[f'control.{seed}'], d[f'aligned.{seed}']
        ea = next(e for e in a['evaluations'] if e['name']=='holdout.200')
        eb = next(e for e in b['evaluations'] if e['name']=='holdout.200')
        pairs.append(dict(seed=seed, control=selected_metrics(ea), aligned=selected_metrics(eb),
            identity_equal=ea['request_identity']==eb['request_identity'], request_identity=ea['request_identity'],
            control_completion=a['completion'], aligned_completion=b['completion']))
    old = read('runs/results/EXP119/paired.json')
    probes={p:dict(state=x['state'],arms={arm:{k:v for k,v in a.items() if k in ('request_identity','horizons')}
        for arm,a in x['arms'].items()}) for p,x in old['opened'].items()}
    return dict(EXP117=pairs, EXP119=dict(source_models=old['source_models'], source_commit=old['source_commit'],
        physical_gs=old['physical_gs'], probes=probes), interpretation='Previously seen, historical negative/support evidence only; not independent EXP122 generalization.')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',default='runs/results/EXP122/history_audit.json');args=parser.parse_args()
    torch.set_num_threads(1)
    series=[]
    report=dict(experiment='EXP122', created_utc=datetime.now(timezone.utc).isoformat(),
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        physical_gs=0, new_gradients=0,
        training=[training_audit(s,series) for s in SEEDS],
        timing=[timing_evaluation(s,series) for s in SEEDS],
        formal=[formal_comparisons(s) for s in SEEDS], historical=historical_negative())
    for name in ['scripts/exp122_history_audit.py','scripts/exp115_train.py','edge_joint/matched_service.py',
        'edge_joint/lifecycle_learning.py','edge_joint/constrained_timing.py','edge_joint/versioned_timing.py',
        'edge_joint/continuous_timing.py','scripts/exp106_physics.py','scripts/exp107_engine.py',
        'scripts/exp088_run.py','scripts/exp085_run.py','scripts/exp084_run.py','edge_d/user_lifecycle.py']:
        consume(name)
    report['consumed_sha256']=CONSUMED
    out=ROOT/args.output
    assert out.resolve().is_relative_to((ROOT/'runs/results/EXP122').resolve())
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    out.with_name('historical_raw_series.json').write_text(json.dumps(series,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(dict(output=out.relative_to(ROOT).as_posix(),sha256=sha(out),consumed_files=len(CONSUMED),
        physical_gs=0,new_gradients=0,series=len(series))))


if __name__=='__main__':
    main()
