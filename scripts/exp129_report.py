"""Rebuild EXP129 summaries and scientific figures from the unfiltered logs."""
import argparse
from collections import Counter
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from scripts.exp128_report import read_lines
from scripts.exp128_run import read, sha, write


TRAIN=('A','B')
EVAL=('initial','eval_A','eval_B')
COLORS=dict(A='#3b6680',B='#b84a38',initial='#6b6b6b',eval_A='#3b6680',eval_B='#b84a38')
LABELS=dict(A='A · accepted IPW',B='B · all proposals',initial='Shared initial',
            eval_A='A · final frozen',eval_B='B · final frozen')
ROW_FIELDS=('pilot_GS','reward_raw','e2e_completed','e2e_penalized','p99','requests','completed','censored','drops',
            'severe_reward','holding_cost','switch_cost','t_action','t_eps','t_q','t_explored','t_adoption_propensity',
            'candidate_executed','actual_deployment_change','D_credited_sample','policy_versions','execution_credit_D',
            'execution_credit_T','d_logp','s_decisions','s_policy_version','pilot_seconds','conservation_error',
            'capacity_error','exogenous_sha256')


def bitmatrix(value):
    return np.unpackbits(np.frombuffer(bytes.fromhex(value),dtype=np.uint8)).reshape(28,32)>0


def gather(path,result):
    raw=read_lines(path/'raw.jsonl')
    updates=read_lines(path/'updates.jsonl')
    attempts=read_lines(path/'attempts.jsonl')
    scores=read_lines(path/'request_scores.jsonl')
    assert all(row['pilot_GS']==i for i,row in enumerate(raw,1))
    trace=[]
    for row in raw:
        active=bitmatrix(row['active_matrix'])
        old=bitmatrix(row['old_matrix'])
        counts=np.array(row['dispatch_counts_by_stage_node'])
        assert not counts[~active].any() and counts.sum()==row['s_decisions']
        matrix_expected=row['candidate_matrix'] if row['candidate_executed'] else row['old_matrix']
        assert row['active_matrix']==matrix_expected
        current={k:row[k] for k in ROW_FIELDS if k in row}
        current.update(replicas=int(active.sum()),stage_nodes_used=int((counts>0).sum()),
                       picks_in_new_positions=int(counts[active & ~old].sum()),
                       total_cpu_pending=sum(n['work_pending'] for n in row['cpu']),
                       total_wire_pending=sum(n['work_pending'] for n in row['wired']))
        trace.append(current)
    metrics=None
    bottleneck=None
    if trace:
        completed=sum(z['completed'] for z in trace)
        requests=sum(z['requests'] for z in trace)
        pooled=[x for cohort in scores for x in cohort['penalized_delays']]
        assert not scores or len(pooled)==requests
        assert not scores or len([x for cohort in scores for x in cohort['completed_delays']])==completed
        switches=[r for r in trace if r['t_action']==1]
        metrics=dict(scored_GS=len(trace),requests=requests,completed=completed,
            mean_reward=statistics.mean(z['reward_raw'] for z in trace),
            min_reward=min(z['reward_raw'] for z in trace),
            mean_completed_E2E=sum(z['completed']*(z['e2e_completed'] or 0.) for z in trace)/max(1,completed),
            mean_penalized_E2E=sum(z['requests']*(z['e2e_penalized'] or 0.) for z in trace)/max(1,requests),
            pooled_penalized_P99=float(np.quantile(pooled,.99)) if pooled else None,
            max_window_P99=max((z['p99'] for z in trace if z['p99'] is not None),default=None),
            holding=sum(z['holding_cost'] for z in trace),switch=sum(z['switch_cost'] for z in trace),
            cost=sum(z['holding_cost']+z['switch_cost'] for z in trace),
            censored=sum(z['censored'] for z in trace),drops=sum(z['drops'] for z in trace),
            severe=sum(z['severe_reward'] for z in trace),deployed=sum(z['candidate_executed'] for z in trace),
            keep=sum(z['t_action']==0 for z in trace),t_redeploy=len(switches),
            t_redeploy_explored=sum(z['t_explored'] for z in switches),
            real_T_changes=sum(z['actual_deployment_change'] for z in switches),
            max_cpu_pending=max(z['total_cpu_pending'] for z in trace),
            max_wire_pending=max(z['total_wire_pending'] for z in trace),
            max_conservation=max(z['conservation_error'] for z in trace),
            max_capacity_error=max(z['capacity_error'] for z in trace),
            median_GS_seconds=statistics.median(z['pilot_seconds'] for z in trace))
        metrics['strata']={}
        for lo,hi in ((1,8),(9,32),(33,64),(9,64),(49,64)):
            part=[z for z in trace if lo<=z['pilot_GS']<=hi]
            if part:
                metrics['strata'][f'{lo}-{hi}']=dict(n=len(part),reward=statistics.mean(z['reward_raw'] for z in part),
                    e2e=sum(z['completed']*(z['e2e_completed'] or 0.) for z in part)/max(1,sum(z['completed'] for z in part)),
                    cost=sum(z['holding_cost']+z['switch_cost'] for z in part))
        first_severe=next((z for z in raw if z['severe_reward']),None)
        if first_severe is not None:
            last=raw[-1]
            node=max(range(len(last['cpu'])),key=lambda n:last['cpu'][n]['work_pending'])
            suffix=[z for z in raw if z['pilot_GS']>=first_severe['pilot_GS']]
            loads=np.sum([np.asarray(z['dispatch_CPU_work'])[:,node] for z in suffix],axis=0)
            stage=int(loads.argmax())
            bottleneck=dict(first_severe_GS=first_severe['pilot_GS'],
                first_censored_GS=next((z['pilot_GS'] for z in raw if z['censored']>0),None),
                node=node,stage=stage,stage_legal_nodes=np.flatnonzero(bitmatrix(first_severe['active_matrix'])[stage]).tolist(),
                onset_stage_work=first_severe['dispatch_CPU_work'][stage][node],
                onset_node_work=first_severe['cpu'][node]['work_injected'],
                onset_node_pending=first_severe['cpu'][node]['work_pending'],
                final_node_cpu=last['cpu'][node],
                onset_t_Q=first_severe['t_q'],
                candidate_stage_alternatives_at_onset=np.flatnonzero(
                    bitmatrix(first_severe['candidate_matrix'])[stage]).tolist())
    files=(path/name for name in ('raw.jsonl','request_scores.jsonl','attempts.jsonl','updates.jsonl','failure.json'))
    hashes={f.name:sha(f) for f in files if f.exists()}
    return dict(raw=trace,updates=updates,metrics=metrics,bottleneck=bottleneck,result=result,raw_sha256=hashes,
                attempted=sum(t['state']=='started' for t in attempts),
                executed=sum(t['state']=='executed' for t in attempts)),raw


def fairness(a,b,initial,eval_a,eval_b):
    first_keys=('d_latent','t_q','t_action','active_matrix','candidate_matrix','reward_raw','e2e_completed',
                'e2e_penalized','holding_cost','switch_cost','dispatch_counts_by_stage_node')
    first8=[x['pilot_GS'] for x,y in zip(a[:8],b[:8]) if all(x[k]==y[k] for k in first_keys)]
    series=lambda r:[x['exogenous_sha256'] for x in r]
    return dict(identical_before_first_d_update_GS=first8,
                train_requests_same=len(a)==len(b)==64 and series(a)==series(b),
                evaluation_requests_same=len(initial)==len(eval_a)==len(eval_b)==32 and
                series(initial)==series(eval_a)==series(eval_b),
                frozen_exploration_disabled=all(x['epsilon']==x['t_eps']==0. for r in (initial,eval_a,eval_b) for x in r))


def gate(arms,checks):
    if (set(arms)!=set(TRAIN+EVAL) or any('error' in a['result'] for a in arms.values())
            or any(arms[a]['executed']!=(64 if a in TRAIN else 32) for a in arms)):
        return dict(passed=False,conditions=dict(engineering_complete=False))
    initial,a,b=(arms[name]['metrics'] for name in EVAL)
    rules=dict(engineering_complete=True,
               training_pair=checks['train_requests_same'] and len(checks['identical_before_first_d_update_GS'])==8,
               frozen_isolation=checks['evaluation_requests_same'] and checks['frozen_exploration_disabled'] and
                    all(arms[n]['result']['frozen_state_unchanged'] for n in EVAL),
               reward_better_than_A_and_initial=b['mean_reward']>max(a['mean_reward'],initial['mean_reward']),
               completion_latency=b['mean_completed_E2E']<=min(1.01*a['mean_completed_E2E'],initial['mean_completed_E2E']),
               cost=b['cost']<=1.1*a['cost'],
               p99=b['pooled_penalized_P99']<=1.1*a['pooled_penalized_P99'],
               failures=all(b[k]<=min(a[k],initial[k]) for k in ('censored','drops','severe')),
               adaptive_T=b['real_T_changes']>0 and b['keep']>0)
    return dict(passed=all(rules.values()),conditions=rules)


def raw_figure(path, arms, labels, fields, title):
    fig,axes=plt.subplots(3,2,figsize=(11.1,8.3),layout='constrained')
    for ax,(key,label) in zip(axes.flat,fields,strict=True):
        for name in labels:
            if name not in arms:
                continue
            rows=arms[name]['raw']
            mul=1000. if key in ('e2e_completed','e2e_penalized','p99') else 1.
            if key=='t_action':
                ax.scatter([r['pilot_GS'] for r in rows if r.get(key) is not None],
                           [r[key] for r in rows if r.get(key) is not None],
                           s=10,color=COLORS[name],alpha=.72,label=LABELS[name])
                ax.set_yticks([0,1],['KEEP','REDEPLOY'])
            else:
                ax.plot([r['pilot_GS'] for r in rows],[mul*r[key] if r.get(key) is not None else None for r in rows],
                        color=COLORS[name],marker='.',lw=1.0,label=LABELS[name])
        ax.set(title=label,xlabel='Evaluation GS' if labels==EVAL else 'Training GS')
        ax.grid(alpha=.18)
    if arms:axes[0,0].legend()
    fig.suptitle(title)
    fig.savefig(path,dpi=155)
    plt.close(fig)


def gradients(path,arms):
    fig,axes=plt.subplots(2,2,figsize=(11.1,6.4),layout='constrained')
    for label in TRAIN:
        if label not in arms:continue
        rows=arms[label]['updates'];gs=[r['gs'] for r in rows]
        for ax,(selector,title) in zip(axes.flat,(
            (lambda d:d.get('d_gradient'),'D gradient before clip'),
            (lambda d:d.get('d_gradient_after_clip'),'D gradient after clip'),
            (lambda d:d['d_samples'],'Effective policy terms / 8 proposals'),
            (lambda d:d['candidate_gradient_audit']['groups']['KEEP']['gradient_norm'],'KEEP component norm before clip')),
            strict=True):
            ax.plot(gs,[selector(r['D']) for r in rows],'.-',color=COLORS[label],label=LABELS[label])
            ax.set(xlabel='Training update GS',title=title)
            ax.grid(alpha=.18)
    if arms:axes[0,0].legend()
    axes[0,1].set_ylim(0.,5.3)
    axes[0,1].axhline(5.,color='#888888',ls=':',lw=.8)
    for ax in axes.flat:
        ax.set_xticks(np.arange(8,65,8))
    fig.suptitle('EXP129 · original clipping and executed candidate credit')
    fig.savefig(path,dpi=155)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('runs/results/EXP129/registered'))
    args=parser.parse_args()
    root=args.root
    results=read(root/'results.json')
    data={name:gather(root/name,result) for name,result in results.items()}
    arms={k:v[0] for k,v in data.items()}
    checks=fairness(*(data.get(n,({},[]))[1] for n in TRAIN+EVAL))
    verdict=gate(arms,checks)
    meta=read(root/'preflight.json')
    write(root/'report.json',dict(arms=arms,fairness=checks,gate=verdict,preflight=meta,
                                 protected_sha256=read(root/'protected_sha256.json')))
    raw_figure(root/'train_raw.png',arms,TRAIN,(('reward_raw','Original Reward'),('e2e_completed','Completed E2E (ms)'),
        ('e2e_penalized','Penalized E2E (ms)'),('holding_cost','Holding cost'),('switch_cost','Switch cost'),
        ('t_action','Actual T decision')), 'EXP129 · continuous training · seed 20360129')
    raw_figure(root/'independent_raw.png',arms,EVAL,(('reward_raw','Original Reward'),('e2e_completed','Completed E2E (ms)'),
        ('e2e_penalized','Penalized E2E (ms)'),('p99','Per-window P99 (ms)'),('holding_cost','Holding cost'),
        ('switch_cost','Switch cost')), 'EXP129 · independent demand · policies frozen')
    gradients(root/'d_gradient_raw.png',arms)
    print(json.dumps(dict(fairness=checks,gate=verdict,metrics={k:a['metrics'] for k,a in arms.items()})))


if __name__=='__main__':
    main()
