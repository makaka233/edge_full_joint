"""EXP125R1 preregistered CPU audit. Reads history; never advances physics."""
import gzip
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from edge_joint.core_deployment import FoundationPlacementPolicy,CoordinatedPlacementPolicy,foundation_cpu_inputs
from edge_joint.joint_action_design import (cpu_load_certificate,workload_area_proxy,
    evaluate_capacity_layout,diagnose_legal_cpu_opportunity)

ROOT=Path('runs/results/EXP125R1/capacity')
PROTOCOL=Path('research/EXP125R1/CPU_PROTOCOL.json')


def arr(x):return x.detach().cpu().numpy() if isinstance(x,torch.Tensor) else np.asarray(x)
def serial(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,dict):return {k:serial(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [serial(v) for v in x]
    return x
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def decomposition(layout,action,state,*,fine=False):
    x=layout.matrix;d,cpu,b=foundation_cpu_inputs(state);w=arr(state['stage'])[:,0]*2
    score=arr(action['score']);score-=score.mean(1,keepdims=True)
    m=arr(action['marginal']);curve=arr(action['curvature']);count=x.sum(1)
    count_utility=m*count-curve*count*(count-1)/2
    proxy=evaluate_capacity_layout(x,d,cpu,w,committed_work=b)
    cert=cpu_load_certificate(x,d,cpu,b)
    output=dict(matrix=x.astype(int),copies=int(x.sum()),stage_copies=count,
        position_utility=float((score*x).sum()),stage_position_utility=(score*x).sum(1),
        count_utility=count_utility,utility=float((score*x).sum()+count_utility.sum()),
        old_overload_cost=float(layout.overload.sum()),solver_objective=layout.objective,
        solver_flow=layout.expected_flow,solver_node_work_rate=layout.expected_flow.sum(0),
        minmax_certificate=cert,arrival_only_rho=cpu_load_certificate(x,d,cpu)['rho'],
        cpu_capacity=cpu,stage_work_rate=d,committed_work=b,
        resources=layout.resource_used,solve_seconds=layout.solve_seconds,mip_gap=layout.mip_gap,
        proxy=proxy)
    output['old_objective_at_recorded_flow']=output['utility']-output['old_overload_cost']
    output['new_objective_at_best_proxy_flow']=output['utility']-proxy['cost']
    if fine:
        dense=workload_area_proxy(proxy['flow'],d,cpu,b,w,quadrature_points=2400)
        output['quadrature_check']=dict(coarse_cost=proxy['cost'],fine_cost_same_flow=dense['cost'],
            absolute_error=abs(proxy['cost']-dense['cost']),fine_points=2400,
            interpretation='Same fixed flow; quadrature error only, not a separately optimized strategy.')
    return output


def main():
    torch.set_num_threads(1);ROOT.mkdir(parents=True,exist_ok=True)
    if (ROOT/'panel.jsonl').exists():raise FileExistsError('Refusing to overwrite prior capacity evidence')
    protocol=json.loads(PROTOCOL.read_text('utf8'));sources={str(PROTOCOL):sha(PROTOCOL)}
    started=time.time();entries=[];opportunities={};known=[]
    panel_path=ROOT/'panel.jsonl'
    for panel_key in ('original_panel','held_out_cpu_panel'):
        panel=protocol[panel_key]
        for arm in panel['arms']:
            for seed in panel['policy_seeds']:
                path=Path(f'runs/results/EXP124/macro_experience/train.{arm}.{seed}.jsonl.gz')
                sources[str(path)]=sha(path)
                with gzip.open(path,'rt',encoding='utf8') as f:rows={i:json.loads(s) for i,s in enumerate(f) if i in panel['row_indices']}
                old=FoundationPlacementPolicy(seed);new=CoordinatedPlacementPolicy(seed)
                for index in panel['row_indices']:
                    row=rows[index];state={k:torch.tensor(v,dtype=torch.long if k.endswith('_index') else torch.float32) for k,v in row['before'].items()}
                    d,cpu,b=foundation_cpu_inputs(state)
                    for draw in panel['action_seeds']:
                        entry=dict(panel=panel_key,arm=arm,seed=seed,index=index,global_gs=row['global_gs'],draw=draw)
                        try:
                            action=old.sample(state,np.random.default_rng(draw));same=new.sample(state,np.random.default_rng(draw))
                            torch.testing.assert_close(action['latent'],same['latent'],rtol=0,atol=0)
                            torch.testing.assert_close(action['log_prob'],same['log_prob'],rtol=0,atol=0)
                            old_layout=old.decode(action,state);new_layout=new.decode(same,state)
                            is_known=arm=='B' and seed==20320112 and index==167 and draw in (12501,12502)
                            entry.update(old=decomposition(old_layout,action,state,fine=is_known),
                                new=decomposition(new_layout,same,state,fine=is_known),same_policy_distribution=True,
                                matrix_hamming=int((old_layout.matrix!=new_layout.matrix).sum()),
                                stage_hamming=(old_layout.matrix!=new_layout.matrix).sum(1),success=True)
                            entry['new_overloaded']=bool(new_layout.cpu_rho>1+1e-6)
                            if entry['new_overloaded'] or is_known:
                                key=f'{arm}.{seed}.{index}'
                                if key not in opportunities:
                                    opportunities[key]=diagnose_legal_cpu_opportunity(arr(state['stage_spec']),arr(state['capacity']),d,cpu,committed_work=b)
                                entry['opportunity_key']=key
                                opt=opportunities[key]
                                entry['avoidable_overload']=bool(entry['new_overloaded'] and opt.get('success') and opt['rho']<=1+1e-6)
                                entry['cpu_opportunity_unresolved']=not opt.get('success',False)
                            else:entry['avoidable_overload']=False
                            if is_known:
                                safe=diagnose_legal_cpu_opportunity(arr(state['stage_spec']),arr(state['capacity']),d,cpu,committed_work=b,
                                    scores=arr(action['score']),marginal=arr(action['marginal']),curvature=arr(action['curvature']),max_rho=1.)
                                entry['old_best_cpu_safe_utility']=safe
                                if safe.get('success'):
                                    entry['original_objective_safe_gap']=entry['old']['solver_objective']-safe['utility']
                                    entry['safe_stage_changes']=(old_layout.matrix!=safe['matrix']).sum(1)
                                known.append(entry)
                        except Exception as exc:
                            entry.update(success=False,error=type(exc).__name__+': '+str(exc))
                        entry=serial(entry);entries.append(entry)
                        with panel_path.open('a',encoding='utf8') as f:f.write(json.dumps(entry,ensure_ascii=False)+'\n')
                        print(json.dumps({k:entry[k] for k in ('panel','arm','seed','index','draw','success')}|dict(
                            rho=entry.get('new',{}).get('minmax_certificate',{}).get('rho'),error=entry.get('error'))),flush=True)
    good=[e for e in entries if e['success']];bad=[e for e in entries if not e['success'] or e.get('avoidable_overload') or e.get('cpu_opportunity_unresolved')]
    overloaded=[e for e in good if e['new_overloaded']]
    summary=dict(experiment='EXP125R1',new_physical_GS=0,protocol_sha256=sha(PROTOCOL),sources=sources,
        samples=len(entries),successful_solves=len(good),failures=bad,overloaded=overloaded,
        max_rho=max((e['new']['minmax_certificate']['rho'] for e in good),default=None),
        copy_range=[min((e['new']['copies'] for e in good),default=None),max((e['new']['copies'] for e in good),default=None)],
        max_solve_seconds=max((e['new']['solve_seconds'] for e in good),default=None),
        known_failures_fixed=len(known)==2 and all(e['new']['minmax_certificate']['rho']<=1+1e-6 for e in known),
        passed_capacity_panel=not bad and not overloaded and len(entries)==sum(len(protocol[name]['arms'])*len(protocol[name]['policy_seeds'])*len(protocol[name]['row_indices'])*len(protocol[name]['action_seeds']) for name in ('original_panel','held_out_cpu_panel')),
        all_legal_actions_retained='Unbounded finite epigraphs; analytical proof and exhaustive unit test, not inferred from finite samples.',
        uncertainty='Fixed historical panel, correlated states; zero observed failures is not a distribution-free future guarantee.',
        seconds=time.time()-started)
    (ROOT/'summary.json').write_text(json.dumps(serial(summary),ensure_ascii=False,indent=2),encoding='utf8')
    (ROOT/'opportunities.json').write_text(json.dumps(serial(opportunities),ensure_ascii=False,indent=2),encoding='utf8')
    (ROOT/'known_negative_cases.json').write_text(json.dumps(serial(known),ensure_ascii=False,indent=2),encoding='utf8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,1,figsize=(13,10),sharex=True)
    for name,color in [('old','tab:red'),('new','tab:blue')]:
        axes[0].plot([e[name]['minmax_certificate']['rho'] for e in good],'.-',label=name,color=color)
        axes[1].plot([e[name]['copies'] for e in good],'.-',label=name,color=color)
        axes[2].plot([e[name]['solve_seconds'] for e in good],'.-',label=name,color=color)
    axes[0].axhline(1,color='black',ls='--');axes[0].set_ylabel('Ideal CPU minmax rho')
    axes[1].set_ylabel('Copies');axes[2].set_ylabel('MILP seconds');axes[2].set_xlabel('Fixed paired historical sample (not physical time)')
    for ax in axes:ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(ROOT/'capacity_raw.png',dpi=150);plt.close(fig)
    print(json.dumps({k:summary[k] for k in ('samples','successful_solves','max_rho','copy_range','max_solve_seconds','known_failures_fixed','passed_capacity_panel','seconds')}))


def verify_saved_panel():
    """Derive the panel decision from enumerated identities, never a hand flag."""
    protocol=json.loads(PROTOCOL.read_text('utf8'))
    entries=[json.loads(line) for line in (ROOT/'panel.jsonl').read_text('utf8').splitlines()]
    expected={(name,arm,seed,index,draw) for name in ('original_panel','held_out_cpu_panel')
        for arm in protocol[name]['arms'] for seed in protocol[name]['policy_seeds']
        for index in protocol[name]['row_indices'] for draw in protocol[name]['action_seeds']}
    actual=[tuple(e[k] for k in ('panel','arm','seed','index','draw')) for e in entries]
    solved=all(e.get('success',False) for e in entries)
    covered=all(np.asarray(e['new']['matrix']).any(1).all() for e in entries if e.get('success'))
    source_cache={};legal=True
    for entry in entries:
        if not entry.get('success'):legal=False;continue
        key=(entry['arm'],entry['seed'])
        if key not in source_cache:
            with gzip.open(f'runs/results/EXP124/macro_experience/train.{key[0]}.{key[1]}.jsonl.gz','rt',encoding='utf8') as f:
                source_cache[key]=[json.loads(line) for line in f]
        before=source_cache[key][entry['index']]['before'];x=np.asarray(entry['new']['matrix'])
        legal=legal and np.isin(x,(0,1)).all() and x.any(1).all() and np.all(x.T@np.asarray(before['stage_spec'])<=np.asarray(before['capacity'])+1e-7)
    no_overload=solved and all(e['new']['minmax_certificate']['rho']<=1+1e-6 for e in entries)
    identity_match=set(actual)==expected and len(actual)==len(expected)
    results=dict(experiment='EXP125R1',new_physical_GS=0,expected_samples=len(expected),actual_samples=len(entries),
        identity_match=identity_match,solved=solved,covered=bool(covered),original_resource_legality=bool(legal),no_overload=no_overload,
        passed_capacity_panel=bool(identity_match and solved and covered and legal and no_overload),
        protocol_sha256=sha(PROTOCOL),raw_panel_sha256=sha(ROOT/'panel.jsonl'),
        original_run_summary_sha256=sha(ROOT/'summary.json'),
        arithmetic_erratum='research/EXP125R1/CPU_PROTOCOL_ERRATUM.json',
        original_summary_preserved=True,
        zero_failure_nominal_binomial_upper95_total=1-.05**(1/len(entries)),
        zero_failure_nominal_binomial_upper95_holdout=1-.05**(1/sum(e['panel']=='held_out_cpu_panel' for e in entries)),
        uncertainty='Binomial numbers are illustrative only: fixed historical correlated panel is not an IID sample from future operational states.')
    (ROOT/'verification.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(results,ensure_ascii=False))


def analyse_saved_panel():
    """Only algebra and plots of saved fixed flows. No solver/physical rerun."""
    entries=[json.loads(line) for line in (ROOT/'panel.jsonl').read_text('utf8').splitlines()]
    cache={};quad=[]
    for entry in entries:
        if not entry.get('success'):continue
        key=(entry['arm'],entry['seed'])
        if key not in cache:
            with gzip.open(f'runs/results/EXP124/macro_experience/train.{key[0]}.{key[1]}.jsonl.gz','rt',encoding='utf8') as f:cache[key]=[json.loads(line) for line in f]
        w=np.asarray(cache[key][entry['index']]['before']['stage'])[:,0]*2.
        for name in ('old','new'):
            e=entry[name];flow=np.asarray(e['proxy']['flow']);d=np.asarray(e['stage_work_rate']);cpu=np.asarray(e['cpu_capacity']);b=np.asarray(e['committed_work'])
            coarse=workload_area_proxy(flow,d,cpu,b,w);fine=workload_area_proxy(flow,d,cpu,b,w,quadrature_points=2400)
            quad.append(dict(panel=entry['panel'],arm=entry['arm'],seed=entry['seed'],index=entry['index'],draw=entry['draw'],decoder=name,
                cost24=coarse['cost'],cost2400=fine['cost'],exact_fixed_flow_cost=10*coarse['exact_seconds'],
                absolute_cost_error=10*coarse['exact_seconds']-coarse['cost'],
                proven_cost_error_bound=10*coarse['quadrature_area_error_bound'].sum()/(24*d.sum())))
    output=dict(interpretation='Same saved LP flow and matrix, no new optimizer or selected action; midpoint algebra only.',
        new_physical_GS=0,records=quad,max_absolute_cost_error=max(e['absolute_cost_error'] for e in quad),
        all_error_bounds_hold=all(-1e-8<=e['absolute_cost_error']<=e['proven_cost_error_bound']+1e-8 for e in quad))
    (ROOT/'quadrature_audit.json').write_text(json.dumps(serial(output),ensure_ascii=False,indent=2),encoding='utf8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(4,1,figsize=(14,13),sharex=True)
    good=[e for e in entries if e.get('success')]
    for name,color in [('old','tab:red'),('new','tab:blue')]:
        axes[0].plot([e[name]['minmax_certificate']['rho'] for e in good],'.-',label=name,color=color)
        axes[1].plot([e[name]['copies'] for e in good],'.-',label=name,color=color)
        axes[2].plot([e[name]['utility'] for e in good],'.-',label=name+' learned utility',color=color)
        axes[2].plot([e[name]['proxy']['cost'] for e in good],'.--',label=name+' workload cost',color=color,alpha=.7)
        axes[3].plot([e[name]['solve_seconds'] for e in good],'.-',label=name,color=color)
    axes[0].axhline(1,color='black',ls='--');axes[0].set_ylabel('Ideal CPU minmax rho')
    axes[1].set_ylabel('Copies');axes[2].set_ylabel('Utility / proxy cost');axes[3].set_ylabel('MILP seconds')
    axes[3].set_xlabel('Fixed paired sample (0-23: old panel; 24-47: held-out historical panel)')
    for ax in axes:ax.axvline(23.5,color='gray',ls=':');ax.legend();ax.grid(alpha=.2)
    fig.suptitle('EXP125R1 zero physical GS: raw individual samples, no smoothing')
    fig.tight_layout();fig.savefig(ROOT/'capacity_complete_raw.png',dpi=150);plt.close(fig)
    print(json.dumps({k:output[k] for k in ('new_physical_GS','max_absolute_cost_error','all_error_bounds_hold')}))


def reproduce_saved_panel():
    """Seal current code first; verify prior results without replacing them.

    This closes a first-run source-identity recording omission. These are the
    SAME 48 action/state identities, not new physical or independent samples.
    """
    from datetime import datetime,timezone
    import platform
    import scipy
    torch.set_num_threads(1)
    seal_path=ROOT/'reproduction_seal.json';out_path=ROOT/'reproduction.jsonl'
    if seal_path.exists() or out_path.exists():raise FileExistsError('Refusing to overwrite a provenance run')
    source_paths=[Path('edge_joint/core_deployment.py'),Path('edge_joint/joint_action_design.py'),Path(__file__).resolve()]
    sealed={str(p):sha(p) for p in source_paths}
    seal=dict(experiment='EXP125R1',purpose='Provenance regression of original 48 identities; not fresh evidence or new physics',
        sealed_utc=datetime.now(timezone.utc).isoformat(),source_sha256=sealed,protocol_sha256=sha(PROTOCOL),
        original_panel_sha256=sha(ROOT/'panel.jsonl'),new_physical_GS=0,new_independent_samples=0,
        python=platform.python_version(),torch=torch.__version__,scipy=scipy.__version__,numpy=np.__version__,
        numerical_tolerances=dict(matrix='exact',objective_absolute=1e-6,flow_absolute=1e-6,proxy_absolute=1e-6,rho_absolute=1e-7),
        initial_omission='First panel recorded data/protocol SHA but not source SHA. This later sealed verification must not be described as the initial source seal.')
    seal_path.write_text(json.dumps(seal,ensure_ascii=False,indent=2),encoding='utf8')
    entries=[json.loads(line) for line in (ROOT/'panel.jsonl').read_text('utf8').splitlines()]
    cache={};results=[];started=time.time()
    for entry in entries:
        key=(entry['arm'],entry['seed'])
        if key not in cache:
            wanted={e['index'] for e in entries if (e['arm'],e['seed'])==key}
            with gzip.open(f'runs/results/EXP124/macro_experience/train.{key[0]}.{key[1]}.jsonl.gz','rt',encoding='utf8') as f:
                cache[key]={i:json.loads(line) for i,line in enumerate(f) if i in wanted}
        row=cache[key][entry['index']]
        state={k:torch.tensor(v,dtype=torch.long if k.endswith('_index') else torch.float32) for k,v in row['before'].items()}
        result={k:entry[k] for k in ('panel','arm','seed','index','draw')}
        try:
            actor=CoordinatedPlacementPolicy(entry['seed']);action=actor.sample(state,np.random.default_rng(entry['draw']))
            layout=actor.decode(action,state);prior=entry['new']
            differences=dict(matrix_hamming=int(np.count_nonzero(layout.matrix!=np.asarray(prior['matrix']))),
                objective_abs=abs(layout.objective-prior['solver_objective']),
                solver_flow_max_abs=float(np.max(np.abs(layout.expected_flow-np.asarray(prior['solver_flow'])))),
                proxy_abs=abs(layout.cpu_proxy_cost-prior['proxy']['cost']),
                rho_abs=abs(layout.cpu_rho-prior['minmax_certificate']['rho']))
            result.update(success=True,differences=differences,solve_seconds=layout.solve_seconds,
                matching=differences['matrix_hamming']==0 and differences['objective_abs']<=1e-6 and differences['solver_flow_max_abs']<=1e-6 and differences['proxy_abs']<=1e-6 and differences['rho_abs']<=1e-7)
            if not result['matching']:
                result.update(matrix=layout.matrix.astype(int).tolist(),flow=layout.expected_flow.tolist(),objective=layout.objective,proxy=layout.cpu_proxy_cost,rho=layout.cpu_rho,
                    interpretation='Preserved mismatch, possibly a different optimum. No original result was replaced.')
        except Exception as exc:result.update(success=False,matching=False,error=type(exc).__name__+': '+str(exc))
        results.append(result)
        with out_path.open('a',encoding='utf8') as f:f.write(json.dumps(result,ensure_ascii=False)+'\n')
        print(json.dumps(result,ensure_ascii=False),flush=True)
    unchanged=all(sha(p)==sealed[str(p)] for p in source_paths)
    output=dict(experiment='EXP125R1',new_physical_GS=0,new_independent_samples=0,repeated_identities=len(results),
        source_unchanged=unchanged,passed=unchanged and len(results)==48 and all(r['matching'] for r in results),
        failures=[r for r in results if not r['matching']],seconds=time.time()-started,
        seal_sha256=sha(seal_path),results_sha256=sha(out_path),original_panel_unchanged=sha(ROOT/'panel.jsonl')==seal['original_panel_sha256'])
    (ROOT/'reproduction_verdict.json').write_text(json.dumps(output,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(output,ensure_ascii=False))


if __name__=='__main__':
    import sys
    if '--verify-only' in sys.argv:verify_saved_panel()
    elif '--analyse-only' in sys.argv:analyse_saved_panel()
    elif '--reproduce-only' in sys.argv:reproduce_saved_panel()
    else:main()
