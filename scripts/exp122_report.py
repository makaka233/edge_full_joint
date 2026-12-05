"""Read-only EXP122 physical pairing, attribution and unsmoothed figure generation.

No simulator or learner modules are imported. Missing jobs stay incomplete.
python -B -m scripts.exp122_report [--require-complete] [--no-plots]
python -B -m scripts.exp122_report --self-test
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import re

import numpy as np

ROOT = Path('runs/results/EXP122')
SEEDS = (20261113, 20261117)
FULL_MODES = ('D0_KEEP_S', 'P1_REPLAY_P3', 'P4_KEEP_P3')
STRATA = ('highlink', 'highCPU', 'shared', 'mid', 'low')
METRICS = ('requests', 'completed', 'task_e2e', 'task_penalized', 'p95', 'p99',
           'completed_p95', 'completed_p99', 'reward', 'reward_sum', 'penalized_sum',
           'holding', 'initial', 'switch', 'total', 'changes', 'redeploy', 'keep',
           'censored', 'terminal', 'severe', 'worst_reward', 'cpu_peak', 'link_peak',
           'cpu_end', 'link_end')
INPUTS = {}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def identity(trace):
    """Exact current physical identity contract: compact JSON WITHOUT newline."""
    return hashlib.sha256(json.dumps(trace, ensure_ascii=False, allow_nan=False,
                                     separators=(',', ':')).encode('utf8')).hexdigest()


def read(path):
    path = Path(path)
    data = path.read_bytes()
    INPUTS[path.as_posix()] = hashlib.sha256(data).hexdigest()
    return json.loads(gzip.decompress(data) if path.suffix == '.gz' else data)


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':')), encoding='utf8')
    tmp.replace(path)


def close(a, b, label, atol=1e-7):
    if a is None or b is None:
        assert a is b, (label, a, b)
    else:
        assert np.isclose(float(a), float(b), atol=atol, rtol=1e-10), (label, a, b)


def trace_from_full(record):
    if 'request_trace' in record:
        return record['request_trace']
    arrivals = {}
    for row in record['rows']:
        for user, access, service, time in row['arriving_users']:
            key = (time, service, access)
            assert key not in arrivals, 'Ambiguous exogenous request identity'
            arrivals[key] = user
    return [[r['id'], arrivals[(r['arrival'], r['service'], r['access'])],
             r['arrival'], r['service'], r['access']] for r in record['ledger']]


def verify_trace(record):
    trace = record['request_trace']
    assert trace and len({r[0] for r in trace}) == len(trace)
    assert all(len(r) == 5 for r in trace)
    digest = identity(trace)
    assert digest == record['request_identity'], 'Exogenous identity hash mismatch'
    by_id = {r[0]: r for r in trace}
    for row in record['ledger']:
        expected = by_id[row['id']]
        assert [row['arrival'], row['service'], row['access']] == expected[2:]
        if 'user' in row:
            assert row['user'] == expected[1]
    return dict(requests_in_trace=len(trace), recomputed_sha256=digest,
                ledger_entries_checked=len(record['ledger']))


def verify_result(record, full=False):
    trace_audit = verify_trace(record)
    rows, metrics = record['rows'], record['metrics']
    assert rows and metrics and len({r['period'] for r in rows}) == len(rows)
    assert sum(r['requests'] for r in rows) == metrics['requests']
    assert len(record['ledger']) == metrics['requests']
    for row in rows:
        expected = -10 * (row['e2e_penalized'] or 0.) - row['holding_cost'] - row['switch_cost']
        close(row['reward_raw'], expected, f"raw Reward p{row['period']}")
    close(metrics['reward_sum'], sum(r['reward_raw'] for r in rows), 'Reward sum')
    close(metrics['reward'], np.mean([r['reward_raw'] for r in rows]), 'Reward mean')
    close(metrics['holding'], sum(r['holding_cost'] for r in rows), 'Holding sum')
    close(metrics['total'], sum(r['holding_cost']+r['switch_cost'] for r in rows), 'Total cost sum')
    close(metrics['total'], metrics['holding']+metrics['initial']+metrics['switch'], 'Cost decomposition')
    assert metrics['censored'] == sum(r['censored'] for r in rows)
    if full:
        assert [r['period'] for r in rows] == list(range(1, 169)), 'Incomplete full trajectory'
        assert record.get('complete', record.get('complete_episode', record.get('true_terminal', False)))
        assert len(record['request_trace']) == metrics['requests']
    if 'new_gradients' in record:
        assert record['new_gradients'] == 0
    if 'learning_before' in record and 'learning_after' in record:
        assert record['learning_before'] == record['learning_after'], 'Frozen learning state changed'
    return dict(**trace_audit, reward_and_cost_reconciled=True, complete_168=full)


def pair_check(left, right, *, same_layout=False, fork=False):
    assert left['request_identity'] == right['request_identity'], 'Request hash differs across arms'
    assert left['request_trace'] == right['request_trace'], 'Exact request identities differ across arms'
    assert [r['period'] for r in left['rows']] == [r['period'] for r in right['rows']]
    assert left.get('source_sha256') and left['source_sha256'] == right.get('source_sha256'), 'Mature source model differs or absent'
    if same_layout:
        assert [r['active_matrix'] for r in left['rows']] == [r['active_matrix'] for r in right['rows']], 'Controlled layouts differ'
    if fork:
        assert left.get('opening_fingerprint') and left['opening_fingerprint'] == right.get('opening_fingerprint'), 'Fork opening differs'
        assert left.get('snapshot_sha256') and left['snapshot_sha256'] == right.get('snapshot_sha256'), 'Fork snapshot differs'
        assert left['observed_until'] == right['observed_until'], 'Different observation endpoints'
        assert left['period'] == right['period'] and left['kind'] == right['kind']
    return dict(exact_request_items_equal=True, request_sha256=left['request_identity'],
                request_count=len(left['request_trace']), mature_source_sha256=left['source_sha256'],
                identical_layout_trajectory_required=same_layout,
                identical_opening_required=fork,
                opening_fingerprint=left.get('opening_fingerprint') if fork else None,
                snapshot_sha256=left.get('snapshot_sha256') if fork else None)


def delta(left, right):
    return {k: (float(right[k])-float(left[k]) if left.get(k) is not None and right.get(k) is not None else None)
            for k in METRICS if k in left or k in right}


def brief(record):
    return {k: record['metrics'].get(k) for k in METRICS}


def ledger_penalties(record, penalty):
    rows = record['rows']
    values = {}
    for req in record['ledger']:
        row = next(r for r in rows if r['start'] <= req['arrival'] < r['end'])
        deadline = row['score_deadline']
        finish = req['finish']
        values[req['id']] = finish-req['arrival'] if finish is not None and finish <= deadline else deadline-req['arrival']+penalty
    close(sum(values.values()), record['metrics']['penalized_sum'], 'Affected ledger penalty sum', atol=1e-6)
    return values


def dispatch_matrix(row):
    raw=np.asarray(row['dispatch_stage_node'],dtype=np.int64)
    if raw.shape==(28,32):
        result=raw
    else:
        result=np.zeros((28,32),dtype=np.int64)
        assert raw.ndim==2 and raw.shape[1]==3,'Unknown stage-node dispatch format'
        for stage,node,count in raw:
            result[stage,node]+=count
    assert (result>=0).all()
    return result


def replica_evidence(keep,delete,stage,node):
    """Observed dispatch/use and inventory only; removing a copy does not free CPU."""
    tables=read('runs/results/EXP114/resource_tables.json')
    spec=np.asarray([[v['ram'],v['ssd']] for v in tables['stages']])
    capacity=np.asarray([[v['available_ram'],v['available_ssd']] for v in tables['nodes']])
    def matrix(record):
        return np.unpackbits(np.frombuffer(bytes.fromhex(record['layout']),dtype=np.uint8)).reshape(28,32).astype(bool)
    old,new=matrix(keep),matrix(delete)
    assert old[stage,node] and not new[stage,node]
    assert np.count_nonzero(old!=new)==1 and new.any(1).all()
    assert np.all(old.T@spec<=capacity+1e-7) and np.all(new.T@spec<=capacity+1e-7)
    inventory=[]
    for record,layout in ((keep,old),(delete,new)):
        assert all(r['active_matrix']==record['layout'] for r in record['rows'])
        used=layout.T@spec
        inventory.append(dict(arm=record['arm'],node_RAM_SSD_GiB=used[node].tolist(),
                              node_RAM_SSD_utilization=(used[node]/capacity[node]).tolist(),
                              total_RAM_SSD_GiB=used.sum(0).tolist(),
                              stage_copies=int(layout[stage].sum())))
    horizons={}
    for h in keep['horizons']:
        count=int(h);arms={}
        for record in (keep,delete):
            rows=record['rows'][:count]
            assert len(rows)==count
            dispatch=sum((dispatch_matrix(r) for r in rows),start=np.zeros((28,32),dtype=np.int64))
            peak=[r.get('cpu_distinct_stage_peak_at_dispatch') for r in rows]
            present=all(x is not None and len(x)==32 for x in peak)
            final=rows[-1]
            arms[record['arm']]=dict(
                target_copy_dispatches=int(dispatch[stage,node]),
                same_node_other_stage_dispatches=int(dispatch[:,node].sum()-dispatch[stage,node]),
                same_node_dispatches_by_stage=dispatch[:,node].tolist(),
                target_stage_dispatches_all_nodes=int(dispatch[stage].sum()),
                observed_distinct_stage_peak_before_S_dispatch=int(max(x[node] for x in peak)) if present else None,
                shared_CPU_peak_available=present,
                boundary_period=final['period'],boundary_time=final['end'],
                boundary_target_node_CPU_work_pending=float(final['cpu'][node]['work_pending']),
                boundary_all_CPU_work_pending=float(sum(v['work_pending'] for v in final['cpu'])),
                boundary_wired_total_work_pending=float(sum(v['work_pending'] for v in final['wired'])),
                per_window=[dict(period=r['period'],target_copy_dispatches=int(dispatch_matrix(r)[stage,node]),
                    same_node_other_stage_dispatches=int(dispatch_matrix(r)[:,node].sum()-dispatch_matrix(r)[stage,node]),
                    observed_distinct_stage_peak_before_S_dispatch=(r['cpu_distinct_stage_peak_at_dispatch'][node]
                        if r.get('cpu_distinct_stage_peak_at_dispatch') is not None else None),
                    node_CPU_pending=float(r['cpu'][node]['work_pending']),
                    wired_total_pending=float(sum(v['work_pending'] for v in r['wired']))) for r in rows])
        assert arms['delete']['target_copy_dispatches']==0,'Deleted copy was newly dispatched to'
        horizons[h]=dict(keep=arms['keep'],delete=arms['delete'],
            interpretation='Counts cover the H ordinary action windows, and boundary work is at the Hth window end. H+1 is only for original cohort completion/penalty settlement.')
    used_difference=(new.T@spec-old.T@spec)[node]
    assert np.allclose(used_difference,-spec[stage])
    return dict(stage=stage,node=node,indexing='zero-based',horizons=horizons,inventory=inventory,
                delete_minus_keep_node_RAM_SSD_GiB=used_difference.tolist(),
                physical_CPU_capacity_change=0,
                retained_inflight_jobs_not_removed=True,
                CPU_peak_scope='Distinct stages present immediately before recorded S dispatches; not a continuous event-time maximum or finish_pf concurrency optimum.',
                mechanism='A deployed copy holds RAM/SSD only. Deleting it does not directly release CPU capacity or erase existing CPU/link jobs. Any CPU/backlog/E2E change occurs through subsequent legal dispatch choices and real queue evolution.',
                selection_limit='Copy selected using prior historical dynamic-P1 usage; reported here is actual use in the new static-layout fork, not a presumption of uselessness.')


def schedule_sign_diagnostics(focal,others,total,reward,tol=1e-10):
    """All deltas are P3 minus learned S; reward alone is larger-is-better."""
    p3_externality=bool(focal < -tol and others > tol)
    s_externality=bool(focal > tol and others < -tol)
    return dict(
        numerical_tolerance_seconds_or_reward=tol,
        delta_orientation='P3 minus learned S; negative latency/penalty delta favors P3, positive raw Reward delta favors P3.',
        current_faster_but_others_slower=p3_externality,
        original_externality_field_direction='current_faster_but_others_slower means P3 focal faster but other requests slower; symmetric S case is separately reported.',
        p3_focal_faster_but_others_slower=p3_externality,
        learned_focal_faster_but_others_slower=s_externality,
        focal_vs_total_penalty_reversal=dict(
            p3_focal_faster_but_total_penalty_worse=bool(focal < -tol and total > tol),
            learned_focal_faster_but_total_penalty_worse=bool(focal > tol and total < -tol)),
        focal_vs_original_reward_reversal=dict(
            p3_focal_faster_but_raw_reward_worse=bool(focal < -tol and reward < -tol),
            learned_focal_faster_but_raw_reward_worse=bool(focal > tol and reward > tol)),
        total_penalty_vs_original_reward_reversal=dict(
            p3_total_penalty_lower_but_raw_reward_worse=bool(total < -tol and reward < -tol),
            learned_total_penalty_lower_but_raw_reward_worse=bool(total > tol and reward > tol)),
        winner_by_total_penalty='p3' if total < -tol else 'learned' if total > tol else 'tie',
        winner_by_original_reward='p3' if reward > tol else 'learned' if reward < -tol else 'tie')


def pair_effect(name, left, right, condition, *, same_layout=False, fork=False, penalty=10.):
    audit = pair_check(left, right, same_layout=same_layout, fork=fork)
    out = dict(name=name, left=left['_label'], right=right['_label'],
               delta_definition='right minus left; lower E2E/cost is better, higher raw Reward is better',
               condition=condition, identity_audit=audit, left_metrics=brief(left),
               right_metrics=brief(right), difference=delta(left['metrics'], right['metrics']))
    if fork:
        assert set(left['horizons']) == set(right['horizons'])
        assert set(left['affected_horizons']) == set(right['affected_horizons'])
        out['horizons'] = {h: dict(left=left['horizons'][h], right=right['horizons'][h],
                                    difference=delta(left['horizons'][h],right['horizons'][h])) for h in left['horizons']}
        out['affected_horizons'] = {h: dict(left=left['affected_horizons'][h],right=right['affected_horizons'][h],
                                            difference=delta(left['affected_horizons'][h],right['affected_horizons'][h])) for h in left['affected_horizons']}
        out['horizon_semantics'] = 'Saved online at H+1 ordinary-window end; no retrospective completion leakage from final long branch. Penalties remain original cohort deadline. Not full long-term optimal Q.'
        out['executed_cost'] = dict(left=left['executed_cost'],right=right['executed_cost'],
                                   difference=right['executed_cost']-left['executed_cost'],
                                   includes_extra_ordinary_settlement_window=True)
        if left['kind'] == 'schedule':
            assert left['focal']['id'] == right['focal']['id']
            assert left.get('forced_count') == right.get('forced_count') == 1
            la, ra = left['affected'], right['affected']
            assert la['request_trace'] == ra['request_trace']
            lp, rp = ledger_penalties(la,penalty), ledger_penalties(ra,penalty)
            assert lp.keys() == rp.keys()
            focal_id = left['focal']['id']
            focal_in_affected = focal_id in lp
            focal_delta = right['focal']['penalized']-left['focal']['penalized']
            if focal_in_affected:
                close(left['focal']['penalized'],lp[focal_id],'Left focal penalty')
                close(right['focal']['penalized'],rp[focal_id],'Right focal penalty')
            all_delta = sum(rp.values())-sum(lp.values())
            others_delta=all_delta-focal_delta if focal_in_affected else all_delta
            raw_reward_delta=ra['metrics']['reward_sum']-la['metrics']['reward_sum']
            out['schedule_externality'] = dict(
                focal_request_id=focal_id, focal_penalized_delta_seconds=focal_delta,
                focal_in_affected_scoring_cohorts=focal_in_affected,
                other_requests_penalized_delta_seconds=others_delta,
                total_penalized_delta_seconds=all_delta, affected_requests=len(lp),
                affected_original_reward_sum_delta=raw_reward_delta,
                focal_left=left['focal'],focal_right=right['focal'],
                any_other_request_changed=sum(abs(rp[k]-lp[k])>1e-10 for k in lp if k!=focal_id),
                **schedule_sign_diagnostics(focal_delta,others_delta,all_delta,raw_reward_delta))
    return out


def load_formal(seed, method):
    if method in ('P1','P3'):
        code = 'proposed' if method == 'P1' else 'deterministic'
        folder = Path(f'runs/results/comparison_evaluation/eight_scenarios/jobs/baseline.{code}.{seed}')
        meta = read(folder/'summary.json')
        full = read(folder/'complete_result.json.gz')
        trace = read(folder/'request_identity.json.gz')
        for key in ('task_e2e','reward_sum','total','requests','censored'):
            close(meta['metrics'][key],full['metrics'][key],f'{method} formal full/summary {key}')
        full.update({k:meta[k] for k in ('source_sha256','request_identity','complete','new_gradients','learning_before','learning_after')})
        assert trace_from_full(full) == trace
        full['request_trace'] = trace
    else:
        folder = Path(f'runs/results/comparison_evaluation/static_placement/jobs/seed{seed}')
        full = read(folder/'complete_result.json.gz')
        full['request_trace'] = trace_from_full(full)
    full['_label'] = f'{method}_formal.{seed}'
    full['_source'] = (folder/'complete_result.json.gz').as_posix()
    full['_seed'] = seed
    full['_audit'] = verify_result(full,full=True)
    return full


def row_series(record):
    out = []
    cumulative_changes=cumulative_redeploy=0
    for r in record['rows']:
        cpu = sum(v['work_pending'] for v in r['cpu']) if 'cpu' in r else r.get('cpu_work')
        link = sum(v['work_pending'] for v in r['wired']) if 'wired' in r else r.get('wired_work')
        copies = r.get('active_replicas')
        if isinstance(copies,list):
            copies=sum(copies)
        if copies is None:
            copies = sum(r['stage_replicas']) if 'stage_replicas' in r else int(np.unpackbits(np.frombuffer(bytes.fromhex(r['active_matrix']),dtype=np.uint8)).sum())
        changed = r.get('action') != 'BOOTSTRAP' and r.get('old_matrix',r['active_matrix']) != r['active_matrix']
        cumulative_changes += int(changed)
        cumulative_redeploy += int(r.get('action') == 'REDEPLOY')
        out.append(dict(period=r['period'],raw_reward=r['reward_raw'],
            completed_e2e=r['e2e_completed'],penalized_e2e=r['e2e_penalized'],p99=r.get('p99'),
            censored=r['censored'],holding=r['holding_cost'],switch=r['switch_cost'],
            period_cost=r['holding_cost']+r['switch_cost'],replicas=copies,
            cpu_pending=cpu,link_pending=link,requests=r['requests'],
            actual_change=int(changed),actual_changes_cumulative=cumulative_changes,
            redeploy_commands_cumulative=cumulative_redeploy))
    return out


def deployment_accounting(records, cost):
    """Exact frozen resource-cost decomposition; no new world or simulation."""
    tables=read('runs/results/EXP114/resource_tables.json')
    assert tables['cost']==cost
    assert [v['id'] for v in tables['nodes']]==list(range(32))
    assert [v['id'] for v in tables['stages']]==list(range(28))
    capacity=np.asarray([[v['available_ram'],v['available_ssd']] for v in tables['nodes']])
    spec=np.asarray([[v['ram'],v['ssd']] for v in tables['stages']])
    coefficient=cost['holding_weight']*cost['resource_normalizer']/32
    per_copy_components=coefficient*spec[:,None,:]/capacity[None,:,:]
    comparisons=[]
    for seed in SEEDS:
        names=[f'D0_KEEP_S.{seed}',f'P4_formal.{seed}']
        if not all(name in records for name in names):continue
        details=[];parts=[]
        for name in names:
            rec=records[name];codes=[row['active_matrix'] for row in rec['rows']]
            assert len(codes)==168 and len(set(codes))==1,'Static accounting requires fixed layout'
            matrix=np.unpackbits(np.frombuffer(bytes.fromhex(codes[0]),dtype=np.uint8)).reshape(28,32).astype(bool)
            used=matrix.T@spec
            assert matrix.any(1).all() and np.all(used<=capacity+1e-7)
            components=matrix[:,:,None]*per_copy_components
            cells=components.sum(2)
            holding=float(cells.sum())
            for row in rec['rows']:close(holding,row['holding_cost'],'Static reconstructed holding cost')
            close(holding*168,rec['metrics']['holding'],'Static168 holding cost')
            parts.append(components)
            details.append(dict(label=name,matrix_hex=codes[0],replicas=int(matrix.sum()),
                stage_replicas=matrix.sum(1).tolist(),node_replicas=matrix.sum(0).tolist(),
                total_RAM_SSD_GiB=used.sum(0).tolist(),node_RAM_SSD_GiB=used.tolist(),
                node_RAM_SSD_utilization=(used/capacity).tolist(),
                holding_per_GS=holding,holding168=holding*168,
                holding_RAM_SSD168=(components.sum((0,1))*168).tolist(),
                stage_holding168=(cells.sum(1)*168).tolist(),node_holding168=(cells.sum(0)*168).tolist(),
                stage_node_holding168=(cells*168).tolist(),
                average_holding_per_copy_per_GS=holding/int(matrix.sum())))
        diff=(parts[0]-parts[1])*168
        stages=diff.sum((1,2));nodes=diff.sum((0,2));cells=diff.sum(2)
        def stage_entry(k):
            return dict(stage=int(k),service=tables['stages'][k]['service'],function=tables['stages'][k]['function'],
                        stage_RAM_SSD_GiB=spec[k].tolist(),D0_minus_P4_holding168=float(stages[k]),
                        RAM_SSD_cost_delta168=diff[k].sum(0).tolist(),
                        D0_replicas=details[0]['stage_replicas'][k],P4_replicas=details[1]['stage_replicas'][k])
        def node_entry(n):
            return dict(node=int(n),available_RAM_SSD_GiB=capacity[n].tolist(),
                        D0_minus_P4_holding168=float(nodes[n]),RAM_SSD_cost_delta168=diff[:,n].sum(0).tolist(),
                        D0_replicas=details[0]['node_replicas'][n],P4_replicas=details[1]['node_replicas'][n])
        positive_pairs=sorted(zip(*np.where(cells>0)),key=lambda kn:-cells[kn])[:10]
        negative_pairs=sorted(zip(*np.where(cells<0)),key=lambda kn:cells[kn])[:10]
        comparisons.append(dict(seed=seed,layouts=details,
            D0_minus_P4_holding168=float(diff.sum()),RAM_SSD_cost_delta168=diff.sum((0,1)).tolist(),
            stage_cost_delta168=stages.tolist(),node_cost_delta168=nodes.tolist(),
            largest_positive_stage_differences=[stage_entry(int(k)) for k in np.argsort(-stages)[:5] if stages[k]>0],
            largest_negative_stage_differences=[stage_entry(int(k)) for k in np.argsort(stages)[:5] if stages[k]<0],
            largest_positive_node_differences=[node_entry(int(n)) for n in np.argsort(-nodes)[:5] if nodes[n]>0],
            largest_negative_node_differences=[node_entry(int(n)) for n in np.argsort(nodes)[:5] if nodes[n]<0],
            largest_positive_stage_node_differences=[dict(stage=int(k),node=int(n),holding168=float(cells[k,n])) for k,n in positive_pairs],
            largest_negative_stage_node_differences=[dict(stage=int(k),node=int(n),holding168=float(cells[k,n])) for k,n in negative_pairs]))
    return dict(physical_GS=0,worlds_created=0,source='edge_joint/adaptive_physics.py:14 footprint and :71 holding_cost',
        formula='Per-GS C_kn = holding_weight * resource_normalizer / N * M_kn * (RAM_k/RAMcap_n + SSD_k/SSDcap_n). Sum all k,n. Static168 multiplies by168.',
        units='Original normalized resource cost, not currency or energy; RAM/SSD input GiB.',
        interpretation='Exact accounting attribution only. Stage and node totals are alternative partitions of the same cost difference, not separate causes to add. Does not measure marginal E2E value.',
        comparisons=comparisons)


def expected_jobs(root, selections):
    expected = [f'{mode}.{seed}' for mode in FULL_MODES for seed in SEEDS]
    protocol_path = root/'physical_protocol.json'
    protocol = read(protocol_path) if protocol_path.exists() else None
    periods = protocol.get('timing_periods',{}) if protocol else {}
    for seed in SEEDS:
        expected.append(f'prefix.{seed}')
        if str(seed) in periods:
            expected.extend(f'timing.{seed}.p{periods[str(seed)]}.{arm}' for arm in ('keep','redeploy'))
        for period in (33,113):
            expected.extend(f'replica.{seed}.p{period}.{arm}' for arm in ('keep','delete'))
    for selected in selections:
        expected.extend(f"schedule.{selected['seed']}.{selected['category']}.{arm}" for arm in ('learned','p3'))
    return expected, protocol


def resolve_protocol_jobs(original, protocol):
    """Resolve only explicit reviewed aliases/skips; never infer a retry or cancellation."""
    protocol=protocol or {}
    aliases=protocol.get('job_aliases',{})
    skipped=protocol.get('skipped_jobs',{})
    aborted=protocol.get('aborted_jobs',{})
    assert isinstance(aliases,dict) and isinstance(skipped,dict) and isinstance(aborted,dict)
    assert set(aliases).issubset(original) and set(skipped).issubset(original)
    assert not set(aliases)&set(skipped), 'A required alias cannot simultaneously be skipped'
    assert len(set(aliases.values()))==len(aliases), 'Retries cannot satisfy multiple jobs'
    assert all(k!=v and v not in original for k,v in aliases.items()), 'Ambiguous retry identity'
    assert all(int(v['attempted_gs'])>=0 for v in aborted.values())
    required=[aliases.get(name,name) for name in original if name not in skipped]
    return dict(required_jobs=required,original_jobs=list(original),job_aliases=aliases,
                skipped_jobs=skipped,aborted_jobs=aborted,
                declared_aborted_attempted_gs=sum(int(v['attempted_gs']) for v in aborted.values()),
                revised=bool(aliases or skipped or aborted))


def completion_state(resolution, records, protocol, budget, errors, found):
    missing=[name for name in resolution['required_jobs'] if name not in records]
    original_missing=[name for name in resolution['original_jobs'] if name not in records]
    unsettled=None if budget is None else budget['attempted']-budget['completed']
    accounted=bool(budget is not None and 0<=unsettled<=resolution['declared_aborted_attempted_gs'])
    complete=bool(protocol and found and not missing and not errors and accounted)
    original_complete=bool(complete and not resolution['revised'] and not original_missing and unsettled==0)
    return dict(complete=complete,original_protocol_complete=original_complete,
                status=('revised_protocol_complete' if resolution['revised'] else 'complete') if complete else 'incomplete_or_invalid',
                missing_or_invalid_jobs=missing,original_protocol_missing_jobs=original_missing,
                budget_attempted_minus_completed=unsettled,
                completion_scope='Only current explicitly revised required jobs. Skipped effects remain unverified and aborted physical GS remain charged.' if resolution['revised'] else 'Original registered required jobs.')


def discover(root):
    return {p.parent.name:p for p in sorted((root/'jobs').glob('*/summary.json'))}


def make_plots(root, records, pairs):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figures=[]
    fields = [('raw_reward','Original Reward'),('completed_e2e','Scored completed E2E (s)'),
        ('penalized_e2e','Penalized E2E (s)'),('p99','Request P99, penalized (s)'),
        ('holding','Holding cost'),('switch','Initial/switch cost'),('replicas','Replicas'),
        ('censored','Censored requests'),('cpu_pending','CPU pending (CU)'),
        ('link_pending','Wired pending (Mbit)'),('period_cost','Total period cost'),('requests','Arriving requests')]
    def plot_group(group, filename, title):
        fig, axes = plt.subplots(4,3,figsize=(16,13),constrained_layout=True)
        for rec in group:
            rs=row_series(rec)
            for ax,(field,ylabel) in zip(axes.flat,fields):
                ax.plot([r['period'] for r in rs],[r[field] for r in rs],linewidth=.8,marker='.' if len(rs)<20 else None,label=rec['_label'])
                ax.set(xlabel='Actual physical period',ylabel=ylabel)
        axes[0,0].legend(fontsize=7);fig.suptitle(title+' | raw, unsmoothed; separate trajectories')
        path=root/'figures'/filename;path.parent.mkdir(parents=True,exist_ok=True)
        fig.savefig(path,dpi=150);plt.close(fig);figures.append(path.as_posix())
    for seed in SEEDS:
        full=[r for r in records.values() if r['_seed']==seed and len(r['rows'])==168]
        if full:
            plot_group(full,f'physical_full_seed{seed}.png',f'Seed {seed}: frozen full trajectories')
            fig,axes=plt.subplots(1,3,figsize=(15,4),constrained_layout=True)
            for rec in full:
                rs=row_series(rec)
                for ax,field,label in zip(axes,('replicas','actual_changes_cumulative','redeploy_commands_cumulative'),
                                          ('Replicas','Cumulative actual changes','Cumulative REDEPLOY commands')):
                    ax.plot([r['period'] for r in rs],[r[field] for r in rs],linewidth=.8,label=rec['_label'])
                    ax.set(xlabel='Actual physical period',ylabel=label)
            axes[0].legend(fontsize=7);fig.suptitle(f'Seed {seed}: recorded layout and command counts')
            path=root/'figures'/f'physical_deployment_counts_seed{seed}.png'
            fig.savefig(path,dpi=150);plt.close(fig);figures.append(path.as_posix())
    for pair in pairs:
        if not pair['identity_audit']['identical_opening_required']:
            continue
        group=[records[pair[k]] for k in ('left','right')]
        name=re.sub('[^A-Za-z0-9_.-]','_',pair['name'])
        plot_group(group,f'physical_{name}.png',pair['name'])
    return figures


def build(root=ROOT,plots=True):
    INPUTS.clear()
    found=discover(root)
    selection_path=root/'schedule_selection.jsonl'
    selections=[]
    if selection_path.exists():
        INPUTS[selection_path.as_posix()]=sha(selection_path)
        selections=[json.loads(line) for line in selection_path.read_text(encoding='utf8').splitlines() if line.strip()]
        assert len({(r['seed'],r['category']) for r in selections})==len(selections),'Duplicate selected stratum'
    original_expected,protocol=expected_jobs(root,selections)
    resolution=resolve_protocol_jobs(original_expected,protocol)
    aliases=resolution['job_aliases'];skipped=resolution['skipped_jobs']
    records={};errors=[];warnings=[];pairs=[]
    unverified=[]
    for seed in SEEDS:
        for method in ('P1','P3','P4'):
            try:
                rec=load_formal(seed,method);records[rec['_label']]=rec
            except Exception as exc:
                errors.append(dict(input=f'{method}_formal.{seed}',error=repr(exc)))
    for name,path in found.items():
        try:
            rec=read(path);rec['_label']=name;rec['_source']=path.as_posix()
            seed=next(s for s in SEEDS if str(s) in name);rec['_seed']=seed
            rec['_audit']=verify_result(rec,full=name.startswith(FULL_MODES))
            records[name]=rec
        except Exception as exc:
            errors.append(dict(input=name,error=repr(exc)))
    penalty_cfg=read('configs/experiment.json')
    assert penalty_cfg['cpu_allocator']=='finish_pf' and penalty_cfg['cost_model']['delay_weight']==10
    penalty=penalty_cfg['failure_penalty_seconds']
    accounting=deployment_accounting(records,penalty_cfg['cost_model'])

    def add(name,left,right,condition,**kw):
        excluded=[x for x in (left,right) if x in skipped]
        if excluded:
            unverified.append(dict(effect=name,status='unverified_not_executed',
                                   excluded_jobs={x:skipped[x] for x in excluded},condition=condition))
            return
        left,right=aliases.get(left,left),aliases.get(right,right)
        if left not in records or right not in records:
            return
        try:
            effect=pair_effect(name,records[left],records[right],condition,penalty=penalty,**kw)
            if records[left].get('kind')=='replica':
                stage,node=protocol['replicas'][str(records[left]['_seed'])]
                effect['replica_use_and_resource_evidence']=replica_evidence(records[left],records[right],stage,node)
            pairs.append(effect)
        except Exception as exc:
            errors.append(dict(pair=name,error=repr(exc)))

    for seed in SEEDS:
        p1,p3,p4=(f'{m}_formal.{seed}' for m in ('P1','P3','P4'))
        add(f'formal_P3_total_effect.{seed}',p1,p3,'Full P3 substitution under autonomous mature D/T: includes altered queues and downstream deployment feedback.')
        add(f'P1_layout_fixed_S_effect.{seed}',p1,f'P1_REPLAY_P3.{seed}','Replay the exact realized P1 layout/command trajectory; replace only scheduler with P3. Conditional effect on this trajectory.',same_layout=True)
        add(f'S_feedback_path_residual.{seed}',f'P1_REPLAY_P3.{seed}',p3,'Same P3 scheduler; autonomous D/T feedback versus clamped realized P1 deployment path. Path-dependent residual, not an independent additive D/T contribution.')
        add(f'static_matrix_quality.{seed}',f'D0_KEEP_S.{seed}',p4,'Mature initial D versus registered P4 matrix, both static168 with same mature S. Only these two matrices, not the best reachable D.')
        add(f'P1_deployment_regime_effect.{seed}',f'D0_KEEP_S.{seed}',p1,'Autonomous mature D/T deployment regime versus initial D kept throughout, with same S. Includes candidate replacement and timing interaction; not pure T value.')
        add(f'P4_fixed_S_effect.{seed}',p4,f'P4_KEEP_P3.{seed}','Same registered P4 matrix fixed168; replace only S by P3.',same_layout=True)
        for period in (33,113):
            prefix=f'replica.{seed}.p{period}'
            add(prefix,prefix+'.keep',prefix+'.delete','Same static-D physical opening and future exogenous flow; delete one registered legal copy, then KEEP. Finite conditional marginal value.',fork=True)
        tperiod=(protocol or {}).get('timing_periods',{}).get(str(seed))
        if tperiod is not None:
            prefix=f'timing.{seed}.p{tperiod}'
            add(prefix,prefix+'.keep',prefix+'.redeploy','Same real P1 opening, KEEP versus accept same-state mature D candidate; then KEEP both arms. Finite held-layout consequence, not full autonomous optimal Q.',fork=True)
        for chosen in selections:
            if chosen['seed']!=seed:continue
            prefix=f"schedule.{seed}.{chosen['category']}"
            add(prefix,prefix+'.learned',prefix+'.p3','One actual request-stage disagreement forced once; same subsequent mature S and static-D layout. First observed registered stratum; not random or representative of all decisions.',same_layout=True,fork=True)
    paths=[]
    for seed in SEEDS:
        by={p['name']:p for p in pairs}
        names=[f'formal_P3_total_effect.{seed}',f'P1_layout_fixed_S_effect.{seed}',f'S_feedback_path_residual.{seed}']
        if all(k in by for k in names):
            total,direct,residual=[by[k]['difference'] for k in names]
            checked={k:abs(total[k]-direct[k]-residual[k]) for k in total if total[k] is not None and direct.get(k) is not None and residual.get(k) is not None}
            assert all(v<1e-7 for v in checked.values())
            paths.append(dict(seed=seed,total_effect=total,layout_clamped_S_effect=direct,
                feedback_path_residual=residual,algebra_max_error=max(checked.values()),
                limitation='An arithmetic telescoping identity for this ordered intervention path; not universal independent module effects, not additive causal main effects.'))
    scheduling=[p for p in pairs if 'schedule_externality' in p]
    schedule_summary=[]
    for seed in (*SEEDS,'pooled_selected_cases'):
        sample=[p for p in scheduling if seed=='pooled_selected_cases' or records[p['left']]['_seed']==seed]
        counts={k:sum(p['schedule_externality']['winner_by_total_penalty']==k for p in sample) for k in ('p3','learned','tie')}
        reward_counts={k:sum(p['schedule_externality']['winner_by_original_reward']==k for p in sample) for k in ('p3','learned','tie')}
        matching_selections=[r for r in selections if seed=='pooled_selected_cases' or r['seed']==seed]
        schedule_summary.append(dict(seed=seed,pairs=len(sample),winner_counts=counts,
            winner_fractions={k:(v/len(sample) if sample else None) for k,v in counts.items()},
            raw_reward_winner_counts=reward_counts,
            raw_reward_winner_fractions={k:(v/len(sample) if sample else None) for k,v in reward_counts.items()},
            externality_counts={k:sum(p['schedule_externality'][k] for p in sample) for k in
                ('p3_focal_faster_but_others_slower','learned_focal_faster_but_others_slower')},
            reversal_counts={group:{key:sum(p['schedule_externality'][group][key] for p in sample)
                for key in (sample[0]['schedule_externality'][group] if sample else {})} for group in
                ('focal_vs_total_penalty_reversal','focal_vs_original_reward_reversal','total_penalty_vs_original_reward_reversal')},
            categories_observed=[dict(seed=r['seed'],category=r['category']) for r in matching_selections],
            categories_not_observed=[dict(seed=s,category=c) for s in SEEDS if seed=='pooled_selected_cases' or s==seed
                                     for c in STRATA if not any(r['seed']==s and r['category']==c for r in selections)],
            numerical_tolerance=1e-10,
            limitation='Conditional first-disagreement strata on D0_KEEP_S p2..16, at most one per seed/stratum; pooled counts are descriptive, not independent random samples or a population win rate. No general optimality claim.'))
    if protocol is None:warnings.append('No sealed physical protocol found; cannot declare experiment complete.')
    budget=read(root/'physical_budget.json') if (root/'physical_budget.json').exists() else None
    if budget:
        assert budget['attempted']<=((protocol or {}).get('hard_cap_gs',1200))
        assert all(budget.get(k,0)==0 for k in ('D','S','T'))
        for job,aborted in resolution['aborted_jobs'].items():
            assert budget['jobs'].get(job)==int(aborted['attempted_gs']), 'Aborted physical attempts must remain charged'
    failures=[]
    if (root/'failures.jsonl').exists():
        f=root/'failures.jsonl';INPUTS[f.as_posix()]=sha(f)
        failures=[json.loads(line) for line in f.read_text(encoding='utf8').splitlines() if line.strip()]
    completion=completion_state(resolution,records,protocol,budget,errors,found)
    execution_receipts={p.name:read(p) for p in sorted(root.glob('run_source*.json'))}
    figures=make_plots(root,records,pairs) if plots else []
    series={name:dict(source=rec['_source'],seed=rec['_seed'],rows=row_series(rec)) for name,rec in records.items()}
    analysis=dict(experiment='EXP122',created_utc=datetime.now(timezone.utc).isoformat(),
        **completion,
        new_physics_executed_by_report=0,new_gradients_by_report=0,
        jobs_discovered=len(found),expected_jobs=resolution['required_jobs'],protocol_job_resolution=resolution,
        unverified_effects=unverified,execution_source_receipts=execution_receipts,
        aborted_budget_disclosure=dict(attempted_gs=resolution['declared_aborted_attempted_gs'],
                                      already_included_in_total_physical_budget=True,
                                      outcomes_not_reconstructed_or_imputed=True),
        errors=errors,warnings=warnings,physical_budget=budget,retained_engineering_failures=failures,
        records={name:dict(source=r['_source'],metrics=brief(r),audit=r['_audit'],source_sha256=r.get('source_sha256'),
                          actual_job=r.get('job',name),logical_job=r.get('logical_job'),
                          execution_source=r.get('execution_source'),
                          execution_source_unrecorded_in_summary='execution_source' not in r,
                          observed_until=r.get('observed_until'),physical_next_period=r.get('physical_next_period'),
                          scored_periods=[x['period'] for x in r['rows']],
                          scoring_note='Fork plots contain settled original cohorts only. The extra ordinary settlement window is physical work but its own not-yet-settled Reward is unknown; its incurred cost is included in executed_cost.') for name,r in records.items()},
        pair_effects=pairs,conditional_path_decompositions=paths,schedule_stratified_results=schedule_summary,
        static_resource_cost_accounting=accounting,
        figures=figures,inputs=INPUTS.copy(),script_sha256=sha(__file__))
    write(root/'physical_raw_series.json',series)
    write(root/'physical_analysis.json',analysis)
    write(root/'physical_light_evidence.json',analysis)
    return analysis


def selftest():
    trace=[[0,123,0.1,2,4]]
    minimal=dict(request_trace=trace,request_identity=identity(trace),
        ledger=[dict(id=0,user=123,arrival=.1,service=2,access=4,finish=.3)],
        rows=[dict(period=1,active_matrix='aa')],source_sha256='model',
        opening_fingerprint='physical',snapshot_sha256='snapshot',observed_until=48.,period=1,kind='schedule')
    verify_trace(minimal)
    pair_check(minimal,deepcopy(minimal),same_layout=True,fork=True)
    rejected=[]
    for name,mutate in (
        ('request_hash',lambda x:x.update(request_identity='bad')),
        ('request_item',lambda x:x['request_trace'][0].__setitem__(1,999)),
        ('opening',lambda x:x.update(opening_fingerprint='other')),
        ('model',lambda x:x.update(source_sha256='other')),
        ('layout',lambda x:x['rows'][0].update(active_matrix='bb'))):
        changed=deepcopy(minimal);mutate(changed)
        try:pair_check(minimal,changed,same_layout=True,fork=True)
        except AssertionError:rejected.append(name)
    assert len(rejected)==5
    assert discover(Path('runs/results/EXP122/__nonexistent_report_test__'))=={}
    assert delta({'task_e2e':.4,'reward':-4.},{'task_e2e':.3,'reward':-3.})=={'task_e2e':-.10000000000000003,'reward':1.}
    amendment=dict(job_aliases={'required':'required.r2'},skipped_jobs={'secondary':'budget compensation, unverified'},
                   aborted_jobs={'required':dict(attempted_gs=135,reason='I/O failure')})
    resolution=resolve_protocol_jobs(['required','secondary'],amendment)
    assert resolution['required_jobs']==['required.r2'] and resolution['declared_aborted_attempted_gs']==135
    status=completion_state(resolution,{'required.r2':{}},amendment,dict(attempted=303,completed=303),[],{'required.r2':'fixture'})
    assert status['complete'] and not status['original_protocol_complete']
    assert set(status['original_protocol_missing_jobs'])=={'required','secondary'}
    assert not completion_state(resolution,{},amendment,dict(attempted=135,completed=135),[],{})['complete']
    p3= schedule_sign_diagnostics(-.1,.2,.1,-.01)
    learned= schedule_sign_diagnostics(.1,-.2,-.1,.01)
    tiny= schedule_sign_diagnostics(-7e-15,7e-15,0.,7e-15)
    assert p3['current_faster_but_others_slower'] and p3['focal_vs_total_penalty_reversal']['p3_focal_faster_but_total_penalty_worse']
    assert learned['learned_focal_faster_but_others_slower'] and learned['focal_vs_original_reward_reversal']['learned_focal_faster_but_raw_reward_worse']
    assert not tiny['current_faster_but_others_slower'] and not tiny['learned_focal_faster_but_others_slower']
    assert tiny['winner_by_total_penalty']==tiny['winner_by_original_reward']=='tie'
    out=dict(physical_GS=0,new_gradients=0,synthetic_unit_checks_only=True,
             mismatches_rejected=rejected,empty_discovery_is_not_complete=True,
             identity_contract='compact JSON no newline',not_physical_experiment_success=True,
             explicit_retry_alias_resolved=True,skipped_secondary_remains_unverified=True,
             original_protocol_complete_stays_false=True,aborted135GS_retained=True,
             symmetric_externality_and_reversal_checks=True,floating_noise_7e_15_ignored=True)
    write(ROOT/'report_zero_tests.json',out)
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test',action='store_true')
    parser.add_argument('--no-plots',action='store_true')
    parser.add_argument('--require-complete',action='store_true')
    args=parser.parse_args()
    if args.self_test:
        print(json.dumps(selftest()));return
    report=build(plots=not args.no_plots)
    print(json.dumps({k:report[k] for k in ('complete','original_protocol_complete','status','jobs_discovered','missing_or_invalid_jobs','unverified_effects','errors','warnings')},ensure_ascii=False))
    if report['errors']:raise SystemExit(3)
    if args.require_complete and not report['complete']:raise SystemExit(2)


if __name__=='__main__':main()
