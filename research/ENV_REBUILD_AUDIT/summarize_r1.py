"""Verify and summarize every registered R1 result, including poor layouts."""
import argparse,csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from research.ENV_REBUILD_AUDIT.credit_audit import write

def main():
    p=argparse.ArgumentParser();p.add_argument('--runtime',type=Path,required=True);a=p.parse_args()
    out=Path(__file__).parent/'R1_PLACEMENT_VALUE';figs=a.runtime/'figures';figs.mkdir(exist_ok=True)
    allrows=[];distribution=[];switches=[];pairs=[];variances=[];demands=[];rankings=[];max_error=0.;physical_requests=0
    for seed in (20261113,20261117):
        for index in (200,203):
            paths=sorted(a.runtime.glob(f'{seed}_{index}_*/receipt.json'))
            assert len(paths)==9,(seed,index,len(paths))
            results={p.parent.name:json.loads(p.read_bytes()) for p in paths}
            common=next(iter(results.values()))['external_hashes']
            selection=json.loads((a.runtime/f'selection_{seed}_{index}.json').read_bytes())
            best=results[selection['best_static']]
            best_rows=[json.loads(x) for x in (a.runtime/selection['best_static']/'periods.jsonl').read_text(encoding='utf-8').splitlines()]
            demands.append(dict(seed=seed,index=index,min_users=min(r['lifecycle']['active_users'] for r in best_rows),max_users=max(r['lifecycle']['active_users'] for r in best_rows),hot_region_changes=sum(x['hot_region']!=y['hot_region'] for x,y in zip(best_rows,best_rows[1:])),hot_service_changes=sum(x['hot_service']!=y['hot_service'] for x,y in zip(best_rows,best_rows[1:])),min_offered_cpu=min(r['offered_cpu_load'] for r in best_rows),max_offered_cpu=max(r['offered_cpu_load'] for r in best_rows),first_region_users=best_rows[0]['lifecycle']['region_users'],last_region_users=best_rows[-1]['lifecycle']['region_users']))
            static_blocks={}
            fig,axes=plt.subplots(3,1,figsize=(13,9),sharex=True,layout='constrained')
            for name,r in results.items():
                rows=[json.loads(x) for x in (a.runtime/name/'periods.jsonl').read_text(encoding='utf-8').splitlines()]
                assert r['windows']==168 and len(rows)==168 and r['external_hashes']==common and r['weights_frozen']
                assert [x['period'] for x in rows]==list(range(1,169))
                if name.endswith('_online_current'):
                    assert all(x['active_replicas']==rows[0]['active_replicas'] for x in rows)
                    assert all(abs(x['holding_cost']-rows[0]['holding_cost'])<1e-10 for x in rows)
                for x in rows:
                    assert x['conservation_error']<1e-6 and x['capacity_error']<1e-8
                    err=abs(x['reward_raw']+10*x['e2e_penalized']+x['holding_cost']+x['switch_cost']);max_error=max(max_error,err);assert err<1e-9
                m=r['metrics'];assert abs(sum(x['reward_raw'] for x in rows)-m['reward_sum'])<1e-8
                if '_static_' in name:
                    static_blocks[name]=[sum(x['reward_raw'] for x in rows[start:start+56]) for start in (0,56,112)]
                factual=np.array([x['reward_raw'] for x in rows]);baseline=np.array([x['reward_raw'] for x in best_rows]);delta=factual-baseline
                covariance=float(np.mean((baseline-baseline.mean())*(delta-delta.mean())))
                assert abs(float(factual.var()-baseline.var()-delta.var()-2*covariance))<1e-8
                variances.append(dict(seed=seed,index=index,arm=name,var_policy=float(factual.var()),var_fixed_static=float(baseline.var()),var_difference=float(delta.var()),twice_covariance=2*covariance,note='algebraic decomposition of frozen policies, not historical training causal percentages'))
                physical_requests+=m['requests']
                allrows.append(dict(seed=seed,index=index,arm=name.split(f'{index}_')[1],**{k:v for k,v in m.items() if not isinstance(v,dict)},replicas_first=sum(rows[0]['active_replicas']),source=name))
                for rr,br in zip(rows,best_rows):
                    distribution.append(dict(seed=seed,index=index,arm=name,period=rr['period'],reward=rr['reward_raw'],delta_to_best_static=rr['reward_raw']-br['reward_raw'],e2e_ms=1000*rr['e2e_penalized'],replicas=sum(rr['active_replicas']),cpu_pending=sum(x['work_pending'] for x in rr['cpu']),link_pending=sum(x['work_pending'] for x in rr['wired']),comparison='paired external requests; policy histories may differ'))
                    if rr['period']>1 and rr['changed_bits']:
                        switches.append(dict(seed=seed,index=index,arm=name,period=rr['period'],added=rr['added_replicas'],removed=rr['removed_replicas'],fee=rr['switch_cost'],changed_bits=rr['changed_bits'],payback=None,limitation='local same-state KEEP fork not available for this dynamic-reference change; cannot infer from unpaired windows'))
                for ax,values in zip(axes,([x['reward_raw'] for x in rows],[1000*x['e2e_penalized'] for x in rows],[sum(x['active_replicas']) for x in rows])):
                    ax.plot(range(1,169),values,lw=.9,label=name.split(f'{index}_')[1])
                pairs.append(dict(seed=seed,index=index,arm=name,delta_reward_sum=m['reward_sum']-best['metrics']['reward_sum'],delta_e2e_ms=1000*(m['task_penalized']-best['metrics']['task_penalized']),best_static=selection['best_static']))
            axes[0].set_ylabel('Raw reward');axes[1].set_ylabel('Penalized E2E (ms)');axes[2].set_ylabel('Replicas');axes[2].set_xlabel('Continuous physical period');axes[0].legend(ncol=3,fontsize=8)
            for ax in axes:ax.grid(alpha=.2)
            fig.suptitle(f'{seed} | native demand {index} | all registered outcomes')
            fig.savefig(figs/f'raw_{seed}_{index}.png',dpi=150);plt.close(fig)
            for block in range(3):
                ranking=sorted(static_blocks,key=lambda n:static_blocks[n][block],reverse=True)
                rankings.append(dict(seed=seed,index=index,first_period=1+56*block,last_period=56*(block+1),order=ranking,best=ranking[0],best_reward_sum=static_blocks[ranking[0]][block]))
    write(out/'static_dynamic_comparison.csv',allrows);write(out/'deployment_value_distribution.csv',distribution)
    write(out/'paired_differences.csv',pairs)
    write(out/'frozen_variance_decomposition.csv',variances)
    write(out/'native_demand_dynamics.csv',demands);write(out/'static_block_rankings.csv',rankings)
    write(out/'redeployment_break_even.csv',switches or [dict(status='no_actual_changes',payback=None)])
    result=dict(passed=True,runs=len(allrows),windows=len(allrows)*168,requests=physical_requests,reward_max_error=max_error,request_fingerprints_matched=True,
                limits=['finite offline search, not global optimum','static selection uses evaluated demand','local break-even for dynamic-reference switches unmeasured; R2 registered forks separate'])
    (out/'acceptance.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(result)
if __name__=='__main__':main()
