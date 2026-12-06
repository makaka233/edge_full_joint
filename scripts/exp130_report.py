"""Analyze the sealed EXP130 forks without advancing the physical engine."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from scripts.exp128_run import read, sha, write
from scripts.exp130_run import END, FORK, MODELS, lines


ARMS=('KEEP','REDEPLOY')
COLORS=dict(KEEP='#425e78',REDEPLOY='#b64931')
IDENTITY=('id','arrival','user','service','access','arrival_GS','deadline')


def group_scores(requests):
    penalties=[r['penalized_E2E'] for r in requests]
    done=[r['penalized_E2E'] for r in requests if r['completed']]
    return dict(requests=len(requests),completed=len(done),censored=len(penalties)-len(done),
        mean_completed=float(np.mean(done)) if done else None,
        mean_penalized=float(np.mean(penalties)) if penalties else None,
        p95=float(np.quantile(penalties,.95)) if penalties else None,
        p99=float(np.quantile(penalties,.99)) if penalties else None)


def paired(keep, redeploy):
    if len(keep)!=len(redeploy) or any(tuple(a[k] for k in IDENTITY)!=tuple(b[k] for k in IDENTITY)
                                       for a,b in zip(keep,redeploy)):
        raise ValueError('Branch request identity or scoring deadline differs')
    result={}
    for name, select in (('new',lambda r:r['arrival_GS']>=FORK),('carried',lambda r:r['arrival_GS']<FORK)):
        a=[r for r in keep if select(r)]
        b=[r for r in redeploy if select(r)]
        k,r=group_scores(a),group_scores(b)
        effect=[y['penalized_E2E']-x['penalized_E2E'] for x,y in zip(a,b,strict=True)]
        result[name]=dict(KEEP=k,REDEPLOY=r,
            delta_penalty_seconds=float(np.mean(effect)) if effect else None,
            improved=sum(v<0. for v in effect),worse=sum(v>0. for v in effect),
            equal=sum(v==0. for v in effect),pairs=len(effect))
    return result


def collect(folder, model, result):
    raw={a:lines(folder/f'{a}.raw.jsonl') for a in ARMS}
    requests={a:lines(folder/f'{a}.requests.jsonl') for a in ARMS}
    paired_results=paired(**dict(keep=requests['KEEP'],redeploy=requests['REDEPLOY']))
    for a in ARMS:
        if sha(folder/f'{a}.raw.jsonl')!=result[a]['raw_sha256'] or sha(folder/f'{a}.requests.jsonl')!=result[a]['request_sha256']:
            raise ValueError('Branch output changed after execution')
    arms={}
    for arm,rows in raw.items():
        assert [r['period'] for r in rows]==list(range(FORK,END+1))
        assert all(r['t_eps']==r['epsilon']==0. for r in rows)
        per_gs=[]
        for r in rows:
            p=r['period']
            original=[q for q in requests[arm] if q['arrival_GS']==p]
            s=group_scores(original)
            assert s['requests']==r['requests'] and s['completed']==r['completed'] and s['censored']==r['censored']
            assert s['mean_penalized']==r['e2e_penalized']
            per_gs.append(dict(gs=p,reward=r['reward_raw'],completed_e2e=r['e2e_completed'],
                penalized_e2e=r['e2e_penalized'],p95=r['p95'],p99=r['p99'],
                completed=r['completed'],censored=r['censored'],drops=r['drops'],requests=r['requests'],
                severe=r['severe_reward'],hold=r['holding_cost'],switch=r['switch_cost'],
                node20=r['cpu'][20],total_cpu_pending=sum(n['work_pending'] for n in r['cpu']),
                total_link_pending=sum(n['work_pending'] for n in r['wired']),
                stage12_counts=r['stage12_dispatch'],stage12_CU=r['dispatch_CPU_work'][12],
                dispatches_to_added=r['dispatch_to_added'],old=r['old_matrix'],active=r['active_matrix'],
                conservation_error=r['conservation_error'],per_resource_error=r['per_resource_error'],
                capacity_error=r['capacity_error'],exogenous_sha256=r['exogenous_sha256'],
                original_trace_sha256=r['trace_sha256'],fork_wall_seconds=r['fork_wall_seconds']))
        arms[arm]=dict(per_gs=per_gs,reward_sum=sum(r['reward'] for r in per_gs),
            minimum_reward=min(r['reward'] for r in per_gs),hold_sum=sum(r['hold'] for r in per_gs),
            switch_sum=sum(r['switch'] for r in per_gs),severe_windows=sum(r['severe'] for r in per_gs),
            total_drops=sum(r['drops'] for r in per_gs),decisions_on_new_positions=sum(r['dispatches_to_added'] for r in per_gs),
            stage12_CU_total=np.sum([r['stage12_CU'] for r in per_gs],axis=0).tolist(),
            **result[arm])
    for k in ('exogenous_sha256','original_trace_sha256'):
        if [r[k] for r in arms['KEEP']['per_gs']]!=[r[k] for r in arms['REDEPLOY']['per_gs']]:
            raise ValueError('Demand trace hash differs between branches')
    if arms['KEEP']['restored_fingerprint']!=arms['REDEPLOY']['restored_fingerprint']:
        raise ValueError('Branch opening fingerprint differs')
    k,r=(arms[a] for a in ARMS)
    expect=sum(y['reward']-x['reward'] for x,y in zip(k['per_gs'],r['per_gs'],strict=True))
    delta=float(paired_results['new']['delta_penalty_seconds'])*1000.
    prefix=lines(folder/'prefix_scored.jsonl')+[read(folder/'KEEP.pre_fork_GS18.json')]
    display_prefix=[dict(gs=x['period'],reward=x['reward_raw'],completed_e2e=x['e2e_completed'],
        penalized_e2e=x['e2e_penalized'],node20=x['cpu'][20],p99=x['p99'],censored=x['censored'])
        for x in prefix]
    pre_fork_18={a:{k:v for k,v in read(folder/f'{a}.pre_fork_GS18.json').items()
                    if k in ('reward_raw','score_deadline','e2e_penalized','completed','censored')}
                 for a in ARMS}
    return dict(model=model,opening=result['opening'],arms=arms,request_groups=paired_results,
        prefix=display_prefix,pre_fork_GS18=pre_fork_18,paired_sources_verified=True,
        delta_REDEPLOY_minus_KEEP=dict(penalized_ms=delta,reward_sum=expect,
            completed_ms=1000.*(paired_results['new']['REDEPLOY']['mean_completed']
                                -paired_results['new']['KEEP']['mean_completed']),
            censored=paired_results['new']['REDEPLOY']['censored']-paired_results['new']['KEEP']['censored'],
            holding=r['hold_sum']-k['hold_sum'],switch=r['switch_sum']-k['switch_sum']),
        keep_weakly_noninferior_vs_single_redeploy={str(t):(-delta<=t) for t in (0,5,10)})


def trajectory(path, data):
    fields=(('reward','Original Reward',1),('completed_e2e','Completed E2E (ms)',1000),
            ('penalized_e2e','Penalized E2E (ms)',1000),('cpu20','Node 20 pending CPU (CU)',1),
            ('p99','Penalized E2E P99 (ms)',1000),('censored','Censored requests',1))
    fig,axes=plt.subplots(len(fields),2,figsize=(11.,14.5),layout='constrained')
    for j,m in enumerate(MODELS):
        if m not in data:continue
        info=data[m]
        for i,(field,label,mul) in enumerate(fields):
            ax=axes[i,j]
            def values(rows):
                return [mul*(r['node20']['work_pending'] if field=='cpu20' else r[field]) for r in rows]
            prefix=info['prefix'][-3:]
            ax.plot([r['gs'] for r in prefix],values(prefix),'.-',lw=1.1,color='#777777',
                    label='Prefix (GS18 scored under KEEP)')
            for a,color in COLORS.items():
                rows=info['arms'][a]['per_gs']
                ax.plot([r['gs'] for r in rows],values(rows),'.-',lw=1.25,color=color,label=a)
            ax.axvline(18.5,color='#999999',ls=':',lw=1)
            ax.set(title=f'{m} · {label}',xlabel='Evaluation GS',xticks=np.arange(16,23))
            ax.grid(alpha=.16)
        axes[0,j].legend(fontsize=8)
    fig.suptitle('EXP130 · exact opening, then single GS19 intervention · raw values')
    fig.savefig(path,dpi=150)
    plt.close(fig)


def work_and_fees(path, data):
    fig,axes=plt.subplots(2,2,figsize=(10.9,6.9),layout='constrained')
    for j,m in enumerate(MODELS):
        if m not in data:continue
        info=data[m]
        loads=[np.array(info['arms'][a]['stage12_CU_total']) for a in ARMS]
        nodes=np.flatnonzero(np.any(np.array(loads)>0,axis=0))
        axis=np.arange(len(nodes))
        for i,a in enumerate(ARMS):
            offset=(-.2,.2)[i]
            axes[0,j].bar(axis+offset,loads[i][nodes],width=.4,color=COLORS[a],label=a)
            r=info['arms'][a]
            axes[1,j].bar(np.arange(2)+offset,[r['hold_sum'],r['switch_sum']],width=.4,color=COLORS[a],label=a)
        axes[0,j].set(title=f'{m} · Stage 12 dispatched work',xlabel='Execution node (zero based)',
                      ylabel='Committed CPU (CU)',xticks=axis,xticklabels=nodes)
        axes[1,j].set(title=f'{m} · Original deployment fees',ylabel='Original cost',
                      xticks=[0,1],xticklabels=['Holding','Switch'])
        for ax in axes[:,j]:
            ax.grid(axis='y',alpha=.16)
            ax.legend()
    fig.suptitle('EXP130 · GS19–22 ordinary windows · dispatch and cost components')
    fig.savefig(path,dpi=150)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('runs/results/EXP130/registered'))
    args=parser.parse_args()
    root=args.root
    original=read(root/'results.json')
    data={m:collect(root/m,m,vals) for m,vals in original['models'].items() if all(a in vals for a in ARMS)}
    attempts=lines(root/'attempts.jsonl')
    evidence=dict(spec=read(root/'protocol.json'),total_attempts=original['attempted'],
        completed=sum(x['status']=='completed' for x in attempts),elapsed=original['elapsed'],
        protected_sha256=read(root/'protected_sha256.json'),models=data,
        failure=read(root/'failure.json') if (root/'failure.json').exists() else None)
    write(root/'report.json',evidence)
    if data:
        trajectory(root/'raw_comparison.png',data)
        work_and_fees(root/'stage12_costs.png',data)
    print(json.dumps({m:dict(delta=v['delta_REDEPLOY_minus_KEEP'],groups=v['request_groups'],
                       sensitivity=v['keep_weakly_noninferior_vs_single_redeploy']) for m,v in data.items()}))


if __name__=='__main__':
    main()
