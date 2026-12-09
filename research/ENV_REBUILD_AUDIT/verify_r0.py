"""Reproducible R0 acceptance checks; does not rewrite historical status."""
import csv,json,gzip
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    output=Path(__file__).parent/'R0_BASELINE'
    runtime=Path.cwd().parent/'R0_BASELINE'
    rows=list(csv.DictReader((output/'reward_ledger.csv').open(encoding='utf-8')))
    assert len(rows)==3520
    for r in rows:
        assert abs(float(r['reward'])+float(r['mean_ms'])/100+float(r['holding'])+float(r['switching']))<1e-8
    table=[]
    for seed in (20261113,20261117):
        runs={x:runtime/'physical'/f'{seed}_{x}' for x in ('fixed','repeat','new_demand','new_layout')}
        receipts={k:json.loads((p/'receipt.json').read_bytes()) for k,p in runs.items()}
        a,b=receipts['fixed'],receipts['repeat']
        assert a['metrics']==b['metrics'] and a['external_hashes']==b['external_hashes']
        with gzip.open(runs['fixed']/'requests.jsonl.gz','rb') as fa,gzip.open(runs['repeat']/'requests.jsonl.gz','rb') as fb:
            assert fa.read()==fb.read()
        assert a['external_hashes']==receipts['new_layout']['external_hashes']
        assert a['external_hashes']!=receipts['new_demand']['external_hashes']
        for name,r in receipts.items():
            table.append(dict(seed=seed,arm=name,windows=r['windows'],requests=r['requests'],reward=r['metrics']['reward'],ms=1000*r['metrics']['task_e2e'],p99_ms=1000*r['metrics']['p99'],cost=r['metrics']['total'],censored=r['metrics']['censored'],terminal=r['metrics']['terminal'],weights_frozen=r['weights_frozen']))
        fig,ax=plt.subplots(2,1,figsize=(10,6),sharex=True)
        for name,path in runs.items():
            rr=[json.loads(x) for x in (path/'periods.jsonl').read_text(encoding='utf-8').splitlines()]
            for a,field in zip(ax,('reward_raw','e2e_penalized')):a.plot([r['period'] for r in rr],[r[field]*(1000 if field=='e2e_penalized' else 1) for r in rr],label=name)
        ax[0].set_ylabel('Raw reward');ax[1].set_ylabel('Penalized E2E (ms)');ax[1].set_xlabel('Physical period');ax[0].legend()
        fig.tight_layout();fig.savefig(runtime/'figures'/f'fixed_controls_{seed}.png',dpi=150);plt.close(fig)
    with (output/'fixed_policy_controls.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=table[0]);w.writeheader();w.writerows(table)
    result=dict(passed=True,recovered_windows=len(rows),physical_windows=sum(x['windows'] for x in table),physical_requests=sum(x['requests'] for x in table),repeat_request_records_identical=True,reward_tolerance=1e-8,new_reward_tolerance=1e-9,historical_metadata_incomplete=True)
    (output/'acceptance.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(result)
if __name__=='__main__':main()
