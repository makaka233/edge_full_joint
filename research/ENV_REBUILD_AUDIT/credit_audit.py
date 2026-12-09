"""Read-only accounting of historical credit; no synthetic training labels."""
import argparse,csv,json
from pathlib import Path
import numpy as np
import torch

def write(path,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
def lines(p):return [json.loads(x) for x in p.read_bytes().splitlines() if x.strip()]
def main():
    cli=argparse.ArgumentParser();cli.add_argument('--history',type=Path,required=True);a=cli.parse_args()
    out=Path(__file__).parent/'R2_AGENT_CONTRIBUTIONS';out.mkdir(exist_ok=True)
    pairs=[];updates=[];directions=[];scheduler=[]
    for seed in range(20261113,20261118):
        w=a.history/f'runs/results/DST_cold_v2_4400/training/workers/paired/{seed}'
        for gs in (0,32,64,96,176,368,704):
            snap=a.history/f'runs/results/DST_cold_v2_4400/snapshots/{seed}/{gs}.pt'
            state=torch.load(snap,map_location='cpu',weights_only=False)['state'];ss=state['s']
            scheduler.append(dict(seed=seed,gs=gs,native_ds_steps=state['steps'],s_updates=ss['updates'],s_version=ss['version'],groups=ss['groups_measured'],measured_alternatives=ss['actions_measured'],source=str(snap)))
        for cycle in (0,1):
            for r in lines(w/f'pairs.{cycle}.jsonl'):
                values=[]
                for arm in r['arms']:
                    rr=[x['reward_raw'] for x in arm['rows']]
                    values.append(np.mean([v-max(0,-20-v) for v in rr]))
                probability=r['probability']
                pairs.append(dict(seed=seed,cycle=cycle,period=r['period'],probability=probability,
                     keep_utility=values[0],redeploy_utility=values[1],difference=values[1]-values[0],
                     auxiliary_advantage=probability*(values[1]-values[0]),horizon=2,
                     version=r['ds_version'],source=str(w/f'pairs.{cycle}.jsonl')))
        for r in lines(w/'updates.jsonl'):
            if r['cycle']>1:continue
            u=r['native_update']
            if u:updates.append(dict(seed=seed,cycle=r['cycle'],period=r['period'],**u))
        for r in lines(w/'online_deployment.jsonl'):
            if r['gs']>704:continue
            directions.append(dict(seed=seed,gs=r['gs'],rms=r['score_change_rms'],physical_windows=r['auxiliary_physical_windows'],
                                   before=r['D_before'],after=r['D_after'],change=r['D_before']!=r['D_after']))
    write(out/'credit_assignment_audit.csv',pairs);write(out/'historical_updates.csv',updates);write(out/'directional_updates.csv',directions)
    write(out/'scheduler_history_counts.csv',scheduler)
    s=dict(paired_samples=len(pairs),positive_pairs=int(sum(r['difference']>0 for r in pairs)),
           observed_native_updates=len(updates),native_gradient_median=float(np.median([r['d_gradient'] for r in updates])),
           native_gradient_max=max(r['d_gradient'] for r in updates),clipped=sum(r['d_gradient']>1 for r in updates),
           directional_updates=len(directions),directional_physical_windows=sum(r['physical_windows'] for r in directions),
           missing='First eight native D optimizer traces per seed not in updates.jsonl; no adjacent checkpoint before/after every optimizer update')
    (out/'credit_summary.json').write_text(json.dumps(s,indent=2),encoding='utf-8');print(s)
if __name__=='__main__':main()
