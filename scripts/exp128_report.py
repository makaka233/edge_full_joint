"""Summarize only executed EXP128 windows and render unfiltered curves."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


FIELDS = ('pilot_GS','phase','reward_raw','e2e_completed','e2e_penalized','p95','p99','requests',
          'completed','censored','drops','severe_reward','holding_cost','switch_cost','t_action',
          't_eps','t_explored','t_adoption_propensity','candidate_executed','actual_deployment_change',
          'feedback_source_GS','D_credited_sample','policy_versions','execution_credit_D','execution_credit_T',
          's_decisions','s_policy_version','exogenous_sha256','pilot_seconds','conservation_error','capacity_error')


def read_lines(p):
    if not p.is_file():
        return []
    return [json.loads(line) for line in p.read_text('utf-8').splitlines()]


def arm_report(path, result):
    raw = read_lines(path/'raw.jsonl')
    attempts = read_lines(path/'attempts.jsonl')
    updates = read_lines(path/'updates.jsonl')
    trace = []
    adoption = []
    for row in raw:
        item = {k: row[k] for k in FIELDS if k in row}
        item.update(replicas=sum(row['active_replicas']), cpu_work_pending=sum(n['work_pending'] for n in row['cpu']),
                    wired_work_pending=sum(n['work_pending'] for n in row['wired']),
                    phase_deployment_changed=row['active_matrix']!=row['old_matrix'])
        old=np.unpackbits(np.frombuffer(bytes.fromhex(row['old_matrix']), dtype=np.uint8)).reshape(28,32)>0
        active=np.unpackbits(np.frombuffer(bytes.fromhex(row['active_matrix']), dtype=np.uint8)).reshape(28,32)>0
        counts=np.asarray(row['dispatch_counts_by_stage_node'])
        assert not counts[~active].any(), f'Unexpected illegal dispatch at GS {row["pilot_GS"]}'
        if row.get('t_action')==1:
            installed=active & ~old
            adopt_trace=dict(gs=row['pilot_GS'], explored=row['t_explored'],q=row['t_q'],
                installed_positions=int(installed.sum()), used_installed_positions=int((installed & (counts>0)).sum()),
                dispatches_to_installed=int(counts[installed].sum()))
            adoption.append(adopt_trace)
        trace.append(item)
    metrics = None
    if raw:
        requests=sum(r['requests'] for r in raw)
        completed=sum(r['completed'] for r in raw)
        scores=[r['reward_raw'] for r in raw]
        metrics=dict(scored_GS=len(raw),requests=requests,completed=completed,mean_reward=statistics.mean(scores),
            reward_sum=sum(scores),minimum_reward=min(scores),median_physical_seconds=statistics.median(
                r['pilot_seconds'] for r in raw),
            mean_completed_E2E=sum(r['completed']*(r['e2e_completed'] or 0.) for r in raw)/max(1,completed),
            mean_penalized_E2E=sum(r['requests']*(r['e2e_penalized'] or 0.) for r in raw)/max(1,requests),
            max_window_p99=max(r['p99'] for r in raw if r['p99'] is not None),
            holding=sum(r['holding_cost'] for r in raw),switch=sum(r['switch_cost'] for r in raw),
            censored=sum(r['censored'] for r in raw),drops=sum(r['drops'] for r in raw),severe=sum(r['severe_reward'] for r in raw),
            deployment_changes=sum(r['active_matrix'] != r['old_matrix'] for r in raw),
            train_action_counts=dict(Counter('T_KEEP' if r.get('t_action')==0 else 'T_REDEPLOY' if r.get('t_action')==1
                                              else 'no_T_decision' for r in raw)),
            max_cpu_pending=max(x['cpu_work_pending'] for x in trace),
            max_wired_pending=max(x['wired_work_pending'] for x in trace),
            max_capacity_error=max(r['capacity_error'] for r in raw),
            max_conservation_error=max(r['conservation_error'] for r in raw))
        metrics['strata']={}
        for lo,hi in ((1,8),(9,32),(25,32)):
            part=[r for r in raw if lo<=r['pilot_GS']<=hi]
            if not part:
                continue
            metrics['strata'][f'{lo}-{hi}']=dict(GS=len(part),mean_reward=statistics.mean(r['reward_raw'] for r in part),
                completed_e2e=sum(r['completed']*(r['e2e_completed'] or 0.) for r in part)/
                              max(1,sum(r['completed'] for r in part)),
                total_cost=sum(r['holding_cost']+r['switch_cost'] for r in part))
    return dict(raw_path=(path/'raw.jsonl').as_posix(),attempts_path=(path/'attempts.jsonl').as_posix(),
                updates_path=(path/'updates.jsonl').as_posix(),starts=sum(r['state']=='started' for r in attempts),
                physics_executed=sum(r['state']=='executed' for r in attempts),metrics=metrics,rows=trace,
                executed_T_adoptions=adoption,
                result=result,updates=updates)


def plots(data, root):
    fields = [('reward_raw','Raw reward'),('e2e_completed','Mean completed E2E (ms)'),
              ('e2e_penalized','Mean penalized E2E (ms)'),('holding_cost','Holding cost'),
              ('p99','Penalized E2E P99 (ms)'),('censored','Censored requests')]
    fig, axes=plt.subplots(3,2,figsize=(11.6,8.8),layout='constrained')
    for ax,(key,label) in zip(axes.flat,fields,strict=True):
        for arm,color in (('EXP116','#526072'),('EXP128','#bb4b23')):
            rows=data[arm]['rows']
            # Baseline period 8 ends a physical episode.
            splits=[[r for r in rows if r['pilot_GS']<=8],[r for r in rows if r['pilot_GS']>8]] if arm=='EXP116' else [rows]
            factor=1000 if key in ('e2e_completed','e2e_penalized','p99') else 1
            for i,segment in enumerate(splits):
                ax.plot([r['pilot_GS'] for r in segment],
                        [factor*r[key] if r.get(key) is not None else None for r in segment],
                        marker='.',lw=1.1,color=color,label=arm if i==0 else None)
        ax.axvline(8.5,color='#a0a1a6',ls=':',lw=1)
        ax.set(title=label,xlabel='Training GS')
        ax.grid(alpha=.16)
    axes[0,0].legend()
    fig.suptitle('EXP128 paired training cohort scores · raw values · seed 20360128')
    fig.savefig(root/'raw_reward_e2e_cost.png',dpi=160)
    plt.close(fig)


def verify_exogenous(protocol, root, original, joint):
    """Read the saved exogenous plan only. No simulator or optimizer is created."""
    from edge_joint import matched_service as ms
    from scripts.exp128_run import flow

    case=protocol['case']
    ms.ROOT=root/'exogenous_verification'

    def segment(config, length):
        e=ms._world(config,protocol['candidate'])
        observations=[]
        for step in range(length):
            begin=step*24.
            e.w.t=begin
            arrivals=e.w.arrivals(begin,begin+24.,np.random.default_rng(0))
            row=dict(start=begin,arriving_users=[[a.user,a.access,a.service,a.time] for a in arrivals])
            observations.append((flow(row),[(a.user,a.access,a.service,a.time-begin) for a in arrivals]))
            e.w.advance()
        return observations

    a=segment(case,8)+segment(dict(case,demand_offset=8),24)
    b=segment(case,32)
    comparisons=[]
    for gs,((ha,aa),(hb,bb)) in enumerate(zip(a,b,strict=True),1):
        same=len(aa)==len(bb) and all(x[:3]==y[:3] for x,y in zip(aa,bb))
        error=max((abs(x[3]-y[3]) for x,y in zip(aa,bb)),default=0.) if same else None
        comparisons.append(dict(gs=gs,base_digest_reproduced=gs in original and ha==original[gs],
                                joint_digest_reproduced=gs in joint and hb==joint[gs],
                                ordered_request_identity_equal=same,relative_time_max_error_seconds=error,
                                rounded_digest_equal=ha==hb))
    return comparisons


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('runs/results/EXP128/registered'))
    args=parser.parse_args()
    result=json.loads((args.root/'results.json').read_text('utf-8'))
    data={arm:arm_report(args.root/arm,value) for arm,value in result.items()}
    from116={r['pilot_GS']:r['exogenous_sha256'] for r in data['EXP116']['rows']}
    from128={r['pilot_GS']:r['exogenous_sha256'] for r in data['EXP128']['rows']}
    joined=sorted(set(from116)&set(from128))
    mismatch=[gs for gs in joined if from116[gs]!=from128[gs]]
    evidence={a:{name:hashlib.sha256((args.root/a/name).read_bytes()).hexdigest()
                 for name in ('raw.jsonl','updates.jsonl','attempts.jsonl','failure.json')
                 if (args.root/a/name).is_file()} for a in data}
    protocol=json.loads((args.root/'protocol.json').read_text('utf-8'))
    exogenous=verify_exogenous(protocol,args.root,from116,from128)
    report=dict(arms=data,trace_pairing=dict(shared_GS=joined,raw_digest_mismatch=mismatch,
                                           zero_GS_exogenous_reconstruction=exogenous),
                protocol=protocol,raw_SHA256=evidence,
                protected_sha256=json.loads((args.root/'protected_sha256.json').read_text('utf-8')))
    path=args.root/'report.json'
    path.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n','utf-8')
    plots(data,args.root)
    print(json.dumps(dict(arms={a:v['metrics'] for a,v in data.items()},paired_GS=len(joined),mismatch=mismatch)))


if __name__=='__main__':
    main()
