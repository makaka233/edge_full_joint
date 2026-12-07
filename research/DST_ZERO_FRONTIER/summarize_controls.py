"""Validate completed fixed-D controls and summarize their paired effects with native S/T."""
import argparse
import csv
import gzip
import json
from pathlib import Path
from statistics import mean

import numpy as np


def control(episode, reference):
    receipt = json.loads((episode / 'complete.json').read_bytes())
    old = json.loads((reference / 'metrics.json').read_bytes())
    registration = json.loads((reference / 'registration.json').read_bytes())
    flow = json.loads((episode / 'flows.json').read_bytes())
    if (old != receipt['native'] or receipt['checkpoint_sha256'] != registration['checkpoint']['sha256']
            or flow != json.loads((reference / 'flows.json').read_bytes())):
        raise ValueError('Reference or original operating policy differs')
    with np.load(episode / 'requests.npz') as measured:
        actual = measured['request']
        delays = measured['penalized_seconds']
    with gzip.open(reference / 'requests.jsonl.gz','rt',encoding='utf-8') as stream:
        for arrived,reference_row in zip(actual,stream,strict=True):
            record = json.loads(reference_row)
            if tuple(arrived) != (record['id'],record['service'],record['period']):
                raise ValueError('Actual request identity differs')
    periods = [json.loads(line) for line in (episode / 'periods.jsonl').read_bytes().splitlines()]
    if (len(periods) != 168 or any(r['candidate_matrix'] != receipt['layout'] or
            r['active_matrix'] != receipt['layout'] for r in periods)):
        raise ValueError('Actual deployment changed')
    new = receipt['fixed_d']
    np.testing.assert_allclose([delays.mean(), np.quantile(delays,.99),
        mean(row['reward_raw'] for row in periods),sum(row['holding_cost']+row['switch_cost'] for row in periods)],
        [new['task_penalized'],new['p99'],new['reward'],new['total']],rtol=0,atol=1e-9)
    result = dict(seed=receipt['seed'],gs=receipt['gs'],case=receipt['case'],requests=len(delays))
    for name, key, units in [('mean_ms','task_penalized',1000),('p99_ms','p99',1000),('reward','reward',1),
                             ('fee','total',1),('severe','severe',1),('terminal','terminal',1),
                             ('censored','censored',1),('dropped','dropped',1)]:
        result['native_'+name] = units*old[key]
        result['fixed_'+name] = units*new[key]
        result['delta_'+name] = units*(new[key]-old[key])
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episodes',type=Path,required=True)
    parser.add_argument('--references',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    rows = [control(args.episodes/str(s)/c,args.references/str(s)/c)
            for s in range(20261113,20261118) for c in ('A','B')]
    args.output.parent.mkdir(exist_ok=True,parents=True)
    with args.output.open('w',newline='',encoding='utf-8') as stream:
        table=csv.DictWriter(stream,fieldnames=rows[0])
        table.writeheader()
        table.writerows(rows)
    for case in ('A','B'):
        selected=[r for r in rows if r['case']==case]
        print(case,{k:mean(r[k] for r in selected) for k in rows[0] if k.startswith(('native_','fixed_','delta_'))})
