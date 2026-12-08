"""Read-only audit of D/T recorded learning and physical actions; no simulation."""
import json
import statistics as st
from pathlib import Path
from collections import Counter

ROOT = Path('runs/results/DST_cold_v2_4400/training/workers/paired')
OUT = Path('runs/results/DST_COLD_PLATEAU_AUDIT/credit_audit.json')

def read_lines(path):
    return [json.loads(line) for line in path.read_text(encoding='utf8').splitlines() if line.strip()]

def average(seq):
    seq = [x for x in seq if x is not None]
    return st.mean(seq) if seq else None

def summary(rows):
    d = {}
    d['n'] = len(rows)
    d['actions'] = dict(Counter(r['action'] for r in rows))
    d['candidate_equals_old'] = sum(r.get('candidate_matrix') == r.get('old_matrix') for r in rows)
    d['actual_changes_excluding_bootstrap'] = sum(r['action'] != 'BOOTSTRAP' and r['active_matrix'] != r['old_matrix'] for r in rows)
    d['distinct_candidates'] = len({r['candidate_matrix'] for r in rows if 'candidate_matrix' in r})
    d['distinct_active'] = len({r['active_matrix'] for r in rows})
    d['mean_active_replicas'] = average(sum(int(ch,16).bit_count() for ch in r['active_matrix']) for r in rows)
    d['mean_reward'] = average(r['reward_raw'] for r in rows)
    d['mean_holding'] = average(r['holding_cost'] for r in rows)
    return d

def pair_summary(rows):
    gains = [(r['arms'][1]['reward_sum']-r['arms'][0]['reward_sum'])/2 for r in rows]
    return dict(n=len(rows), positive_gain=sum(g>0 for g in gains), mean_gain=average(gains),
        mean_abs_gain=average(map(abs,gains)), median_abs_gain=st.median(map(abs,gains)) if gains else None,
        adoption_probability_mean=average(r['probability'] for r in rows),
        adoption_floor=sum(abs(r['probability']-.025)<1e-7 for r in rows),
        gain_above_0_01=sum(g>.01 for g in gains), gain_above_0_1=sum(g>.1 for g in gains))

result = {}
for seed in range(20261113,20261118):
    folder = ROOT / str(seed)
    all_direct = read_lines(folder/'online_deployment.jsonl')
    all_probes = read_lines(folder/'direct_deployment_pairs.jsonl')
    all_timing = read_lines(folder/'online_timing.jsonl')
    all_updates = read_lines(folder/'updates.jsonl')
    all_cycles = {int(p.stem.split('.')[1]): read_lines(p) for p in folder.glob('timing.*.jsonl')}
    all_pairs = {int(p.stem.split('.')[1]): read_lines(p) for p in folder.glob('pairs.*.jsonl')}
    direct = [r for r in all_direct if r['gs'] <= 2384]
    complete_direct_keys = {(r['cycle'], r['period']) for r in direct}
    probes = [r for r in all_probes if (r['cycle'],r['period']) in complete_direct_keys]
    timing = [r for r in all_timing if r['cycle'] <= 6]
    updates = [r for r in all_updates if r['cycle'] <= 6]
    cycles = {c:rows for c,rows in all_cycles.items() if c <= 6}
    pairs = {c:rows for c,rows in all_pairs.items() if c <= 6}
    native = [r['native_update'] for r in updates if r['native_update'] is not None]
    def ds(items):
        diffs=[abs(x) for r in items for c in r['raw_reward_delta'] for x in c]
        return dict(n=len(items), gs=[r['gs'] for r in items], mean_score_step=average(r['score_change_rms'] for r in items),
                    mean_abs_probe_return_delta=average(diffs), median_abs_probe_return_delta=st.median(diffs),
                    changed_hash=sum(r['D_before'] != r['D_after'] for r in items))
    gradients=[r['d_gradient'] for r in native if r.get('d_gradient') is not None]
    result[str(seed)] = dict(
        scope='Primary totals stop at completed checkpoint 2384 GS; timing cycles 0 through 6. Eight D/S preparation episodes excluded from native_update gradient statistics.',
        excluded_tail=dict(timing_rows=sum(len(rows) for c,rows in all_cycles.items() if c>6),
                           update_blocks=len(all_updates)-len(updates),
                           direct_updates=len(all_direct)-len(direct),
                           direct_probe_rows_not_in_completed_updates=len(all_probes)-len(probes)),
        direct_early=ds(direct[:3]), direct_late=ds(direct[-3:]),
        direct_updates=len(direct), auxiliary_physical_windows=sum(r['auxiliary_physical_windows'] for r in direct),
        pair_count=len(probes), same_plus_minus_matrices=sum(r['plus']['matrix']==r['minus']['matrix'] for r in probes),
        probe_nonzero_rewards=sum(r['reward_delta']!=0 for r in probes),
        cycles={str(c):summary(rows) for c,rows in sorted(cycles.items())},
        paired_by_cycle={str(c):pair_summary(rows) for c,rows in sorted(pairs.items())},
        timing_refits=[dict(cycle=r['cycle'],period=r['period'],**r['fit']) for r in timing if r['fit']['refit']],
        timing_pairs_seen=timing[-1]['fit']['seen'],
        native_updates=len(native), native_gradient_n=len(gradients), gradient_above_clip=sum(g>5 for g in gradients),
        native_gradient_first5=gradients[:5],native_gradient_last5=gradients[-5:],
        native_anchor_zero=sum(r.get('d_anchor_changed_bits') == 0 for r in native),
        native_anchor_available=sum(r.get('d_anchor_changed_bits') is not None for r in native),
        native_anchor_bits_first20=[r.get('d_anchor_changed_bits') for r in native[:20]],
        native_anchor_bits_last20=[r.get('d_anchor_changed_bits') for r in native[-20:]],
        native_anchor_zero_last20=sum(r.get('d_anchor_changed_bits') == 0 for r in native[-20:]),
        native_anchor_mean_bits_first20=average(r.get('d_anchor_changed_bits') for r in native[:20]),
        native_anchor_mean_bits_last20=average(r.get('d_anchor_changed_bits') for r in native[-20:]),
        native_change_first5=[r.get('d_change') for r in native[:5]],native_change_last5=[r.get('d_change') for r in native[-5:]],
        native_aux_loss_first5=[r.get('d_auxiliary_loss') for r in native[:5]],native_aux_loss_last5=[r.get('d_auxiliary_loss') for r in native[-5:]],
        last_counts=updates[-1]['counts'])
OUT.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
for seed,r in result.items():
    print(seed,json.dumps({k:r[k] for k in ['direct_updates','auxiliary_physical_windows','pair_count','same_plus_minus_matrices','native_updates','gradient_above_clip','native_gradient_last5','native_change_last5','native_aux_loss_last5','last_counts']}))
    print('direct',r['direct_early'],r['direct_late'])
    print('cycles',r['cycles'])
    print('paired',r['paired_by_cycle'])
