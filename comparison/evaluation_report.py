"""Summarize real read-only results; never fill missing runs or pending scores."""
from pathlib import Path
import json
import shutil
from .evaluate import read, write, sha, REPO, DEFAULT


LABELS = {'proposed': 'Learned S (frozen D/S/T)',
          'deterministic': 'MECTF structure / shared-resource adaptation'}


def report(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    p=read(root/'protocol.json');summaries=[];pairs=[]
    public=root/'public';public.mkdir(exist_ok=True)
    for method in p['methods']:
        for seed in p['seeds']:
            job=root/f'jobs/{method}.{seed}'
            if not (job/'receipt.json').exists():
                raise RuntimeError(f'No complete verified result: {job.name}')
            receipt=read(job/'receipt.json')
            assert receipt['summary_sha256']==sha(job/'summary.json')
            z=read(job/'summary.json');summaries.append(z)
            for f in ('summary.json','receipt.json','attempts.jsonl','failure.json','publication_recovery.json','console.log'):
                if (job/f).exists():shutil.copyfile(job/f,public/f'{job.name}.{f}')
    for seed in p['seeds']:
        if set(p['methods'])!={'proposed','deterministic'}:continue
        a=root/f'jobs/proposed.{seed}';b=root/f'jobs/deterministic.{seed}'
        ta=read(a/'request_identity.json');tb=read(b/'request_identity.json')
        assert ta==tb, 'External request identities diverged'
        def choices(path):
            return {(z['request'],z['stage_index']):z['node']
                    for z in (json.loads(line) for line in path.read_text().splitlines())}
        ca=choices(a/'scheduling.jsonl');cb=choices(b/'scheduling.jsonl');common=ca.keys()&cb.keys()
        za=read(a/'summary.json');zb=read(b/'summary.json')
        assert za['plan']==zb['plan']
        pairs.append(dict(seed=seed,exact_request_identity=True,plan_identity=za['plan'],
            request_trace_sha256=za['trace_hash'],arrived=len(ta),
            common_request_stages=len(common),different_nodes=sum(ca[k]!=cb[k] for k in common),
            only_proposed_scheduled=len(ca.keys()-cb.keys()),only_deterministic_scheduled=len(cb.keys()-ca.keys()),
            note='Same external requests, not identical later queues/states/candidates'))
    attempts=sum(sum(json.loads(line)['start'] for line in f.read_text().splitlines())
                 for f in (root/'jobs').glob('*/attempts.jsonl'))
    assert attempts<=p['hard_limit']
    protection=read(root/'protected_after.json') if (root/'protected_after.json').exists() else None
    aggregate=dict(physical_attempts=attempts,completed_gs=sum(z['finished'] for z in summaries),
        planned_gs=p['planned_gs'],hard_limit=p['hard_limit'],new_gradients=sum(z['new_gradients'] for z in summaries),
        pairing=pairs,protection=protection,formal_performance_comparison=False,
        results=[{k:v for k,v in z.items() if k not in ('rows','prefix_behavior')} for z in summaries])
    write(root/'summary.json',aggregate);write(public/'summary.json',aggregate)
    for f in ('protocol.json','protocol.zero_gs_revision0.json','protocol.before_publication_fix.json',
              'zero_gs.json','protected_after.json'):
        if (root/f).exists():shutil.copyfile(root/f,public/f)
    protection_file=root/'protected_before.json'
    if not protection_file.exists():protection_file=DEFAULT/'protected_before.json'
    protected=read(protection_file)
    # Full protected SHA list, but no actual historical data/models are copied.
    write(public/'protected_files.json',protected)
    for seed in p['seeds']:
        if (root/f'baseline.{seed}.json').exists():shutil.copyfile(root/f'baseline.{seed}.json',public/f'baseline.{seed}.json')
    data=[]
    fig,axes=plt.subplots(len(p['seeds']),3,figsize=(15,4*len(p['seeds'])),squeeze=False)
    for i,seed in enumerate(p['seeds']):
        for method in p['methods']:
            z=next(z for z in summaries if z['seed']==seed and z['method']==method)
            result=read(root/f'jobs/{method}.{seed}/episodes/{method}.{seed}.json')
            rows=result['rows'];x=[r['period'] for r in rows]
            completed=[]
            for r in rows:
                delays=[q['finish']-q['arrival'] for q in result['ledger']
                        if r['start']<=q['arrival']<r['end'] and q['finish'] is not None]
                value=float(np.mean(delays)) if delays else None
                completed.append(np.nan if value is None else 1000*value)
                data.append(dict(seed=seed,method=method,period=r['period'],requests=r['requests'],
                    completed_count=len(delays),completed_delay_sum=sum(delays),
                    penalized_delay_sum=sum(r['penalized_delays']),completed_e2e=value,
                    penalized_e2e=r['e2e_penalized'],reward_raw=r['reward_raw'],
                    censored=r['censored'],drops=r['drops'],score_deadline=r['score_deadline']))
            axes[i,0].plot(x,[r['reward_raw'] for r in rows],'.-',label=LABELS[method])
            axes[i,1].plot(x,completed,'.-',label=LABELS[method]+' completed')
            axes[i,2].plot(x,[1000*r['e2e_penalized'] for r in rows],'.-',label=LABELS[method]+' penalty')
        for j,title in enumerate(('Raw environment Reward','Completed E2E (ms)','Penalty E2E (ms)')):
            axes[i,j].set_title(f'Seed {seed}: {title}');axes[i,j].set_xlabel('Arrival cohort / physical GS')
            axes[i,j].grid(alpha=.2);axes[i,j].legend(fontsize=6)
            if p['periods']==8:
                axes[i,j].axvspan(7.5,8.5,color='gray',alpha=.12)
                axes[i,j].text(8,axes[i,j].get_ylim()[0],'pending',ha='center',va='bottom',fontsize=7)
    fig.suptitle('Raw points, separate continuous prefixes; no smoothing, clipping or synthetic terminal scores')
    fig.tight_layout();fig.savefig(public/'raw_reward_e2e.png',dpi=160);plt.close(fig)
    write(public/'raw_scored_cohorts.json',data)
    fig,axes=plt.subplots(len(p['seeds']),2,figsize=(12,4*len(p['seeds'])),squeeze=False)
    for i,seed in enumerate(p['seeds']):
        for method in p['methods']:
            r=read(root/f'jobs/{method}.{seed}/episodes/{method}.{seed}.json')
            rows=r['rows']+([r['unsettled_last_row']] if r['unsettled_last_row'] else [])
            x=[v['period'] for v in rows]
            axes[i,0].plot(x,[sum(n['work_pending'] for n in v['cpu']) for v in rows],'.-',label=LABELS[method])
            axes[i,1].plot(x,[v['backlog_out'] for v in rows],'.-',label=LABELS[method])
            write(public/f'physical_windows.{method}.{seed}.json',[
                {k:v[k] for k in ('period','start','end','action','active_matrix','candidate_matrix','t_action','q_centered',
                                  'demand_rate','cpu','wired','wireless','backlog_out','holding_cost','switch_cost',
                                  'ram_ssd_used','dispatch_stage_node','stage_replicas','lifecycle','conservation_error','capacity_error')}
                for v in rows])
        for j,title in enumerate(('CPU unfinished work','In-flight requests (not terminal failures)')):
            axes[i,j].set_title(f'Seed {seed}: {title}');axes[i,j].set_xlabel('Physical GS')
            axes[i,j].grid(alpha=.2);axes[i,j].legend(fontsize=7)
    fig.tight_layout();fig.savefig(public/'physical_prefix.png',dpi=160);plt.close(fig)
    print('Report data:',public,'physical attempts:',attempts,'new gradients:',aggregate['new_gradients'])
