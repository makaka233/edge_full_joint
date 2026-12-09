"""Verify model-swap and actual-state fork evidence without fitting hypotheses."""
import argparse,json,gzip
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from research.ENV_REBUILD_AUDIT.credit_audit import write
from research.ENV_REBUILD_AUDIT.physical import matrix

def main():
    p=argparse.ArgumentParser();p.add_argument('--runtime',type=Path,required=True);p.add_argument('--counter',type=Path,required=True);a=p.parse_args()
    out=Path(__file__).parent/'R2_AGENT_CONTRIBUTIONS';figs=a.runtime/'figures';figs.mkdir(exist_ok=True)
    srows=[];drows=[];decode=[];forks=[];physical_requests=0
    for seed in (20261113,20261117):
        for index in (200,203):
            receipts=list(a.runtime.glob(f'{seed}_{index}_*/receipt.json'));assert len(receipts)==16,(seed,index,len(receipts))
            common=None
            zero=json.loads((a.runtime/f'{seed}_{index}_D0_mean/policy_diagnostics.json').read_bytes())
            zero_m=matrix(json.loads((a.runtime/f'{seed}_{index}_D0_mean/layout.json').read_bytes())['matrix'])
            fig,axes=plt.subplots(1,2,figsize=(13,4),layout='constrained')
            for path in receipts:
                r=json.loads(path.read_bytes());m=r['metrics'];task=r['task'];kind=task['name'].split(f'{index}_')[1]
                if common is None:common=r['external_hashes']
                assert common==r['external_hashes'] and r['weights_frozen'] and r['windows']==16
                physical_requests+=r['requests']
                raw=[json.loads(x) for x in (path.parent/'periods.jsonl').read_text(encoding='utf-8').splitlines()]
                for row in raw:
                    assert abs(row['reward_raw']+10*row['e2e_penalized']+row['holding_cost']+row['switch_cost'])<1e-9
                    assert row['conservation_error']<1e-6 and row['capacity_error']<1e-8
                diag=json.loads((path.parent/'policy_diagnostics.json').read_bytes())
                counts=np.array(diag['dispatch_counts']);shares=counts/counts.sum()
                row=dict(seed=seed,index=index,arm=kind,**{k:v for k,v in m.items() if not isinstance(v,dict)},
                         dispatch_hhi=float(shares@shares),max_dispatch_share=float(shares.max()),source=str(path.parent))
                layout=matrix(json.loads((path.parent/'layout.json').read_bytes())['matrix'])
                if kind.startswith('D'):
                    assert r['hashes']['S_online']==json.loads((a.runtime/f'{seed}_{index}_D704_mean/receipt.json').read_bytes())['hashes']['S_online']
                    drows.append(row)
                    mean=np.array(diag['opening_mean_scores']);initial=np.array(zero['opening_mean_scores']);bias=np.array(diag['cell_bias']).ravel()
                    decode.append(dict(seed=seed,index=index,arm=kind,replicas=int(layout.sum()),changed_from_D0=int(np.sum(layout!=zero_m)),mean_rms_change=float(np.sqrt(np.mean((mean-initial)**2))),bias_score_correlation=float(np.corrcoef(mean,bias)[0,1]),sample_key=diag['sample_key'],stage_replicas=layout.sum(1).tolist(),reward=m['reward'],ms=1000*m['task_penalized']))
                else:
                    srows.append(row)
                    fixed=matrix(json.loads((a.runtime/f'{seed}_{index}_S704/layout.json').read_bytes())['matrix'])
                    assert np.array_equal(layout,fixed)
            for ax,collection,title in ((axes[0],srows,'Same layout: S interventions'),(axes[1],drows,'Same S: D interventions')):
                selected=sorted([r for r in collection if r['seed']==seed and r['index']==index],key=lambda r:r['arm'])
                ax.bar([r['arm'] for r in selected],[1000*r['task_penalized'] for r in selected]);ax.tick_params(axis='x',rotation=45);ax.set_ylabel('Request-weighted penalized E2E (ms)');ax.set_title(title)
            fig.suptitle(f'{seed} | demand {index} | independent 16 periods');fig.savefig(figs/f'ablation_{seed}_{index}.png',dpi=150);plt.close(fig)
            path=a.counter/str(seed)/str(index)
            pairs=json.loads((path/'pairs.json').read_bytes());assert len(pairs)==12
            factual=json.loads((path/'factual.json').read_bytes());physical_requests+=factual['metrics']['requests']
            for r in pairs:
                forks.append(r);physical_requests+=2*r['request_count']
                for arm in (0,1):
                    with gzip.open(path/f'p{r["period"]}_h{r["horizon"]}_a{arm}.json.gz','rt',encoding='utf-8') as f:record=json.load(f)
                    assert len(record['rows'])==r['horizon']
                    assert all(x['conservation_error']<1e-6 and x['capacity_error']<1e-8 for x in record['rows'])
    write(out/'scheduler_ablation.csv',srows);write(out/'deployment_ablation.csv',drows);write(out/'d_policy_decoding_audit.csv',decode);write(out/'timing_counterfactual.csv',forks)
    effects=[]
    for seed in (20261113,20261117):
        for index in (200,203):
            group={r['arm']:r for r in srows if r['seed']==seed and r['index']==index}
            for gs in (32,704):
                for metric,factor in (('task_penalized',1000),('reward',-1)):
                    initial=group['S0_no_prior'][metric]*factor;prior=group['S0'][metric]*factor
                    learned=group[f'S{gs}_matched_temperature'][metric]*factor;actual=group[f'S{gs}'][metric]*factor
                    effects.append(dict(seed=seed,index=index,checkpoint=gs,metric=metric,prior_gain=initial-prior,weight_gain_at_matched_temperature=prior-learned,temperature_exit_gain=learned-actual,total_gain=initial-actual,
                          caveat='Order-specific matched-layout decomposition; interactions and negative gains retained; not a global causal share'))
    write(out/'scheduler_effect_decomposition.csv',effects)
    fig,axes=plt.subplots(1,4,figsize=(15,3.5),layout='constrained')
    for ax,h in zip(axes,(2,8,16,32)):
        part=[r for r in forks if r['horizon']==h]
        ax.scatter([r['q'][1]-r['q'][0] for r in part],[r['causal_delta'] for r in part]);ax.axhline(0,c='gray');ax.axvline(0,c='gray');ax.set_title(f'{h} periods');ax.set_xlabel('Predicted Q(redeploy)-Q(keep)')
    axes[0].set_ylabel('Actual cumulative causal reward gain');fig.savefig(figs/'timing_value.png',dpi=150);plt.close(fig)
    summary=dict(passed=True,ablation_runs=len(srows)+len(drows),counterfactual_states=12,counterfactual_pairs=len(forks),
                 windows=3088,requests=physical_requests,missing='No saved weights immediately around each historical D update; short ablations are 16 periods',
                 outcomes={str(h):{c:sum(r['horizon']==h and r['classification']==c for r in forks) for c in ('correct_redeploy','missed_benefit','wrong_redeploy','correct_keep_or_tie')} for h in (2,8,16,32)})
    (out/'acceptance.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');print(summary)
if __name__=='__main__':main()
