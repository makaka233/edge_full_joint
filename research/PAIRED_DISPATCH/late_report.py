"""Calculate matched late returns and priority-rule headroom from validated frozen trajectories."""
import argparse
import json
from pathlib import Path
import pandas as pd


def read(path):
    return json.loads(path.read_text())


def late(root,output):
    records=[]
    for case in ('925','926','923','924'):
        ref=read(root/'frozen'/f'cap10.5_20261113_0_{case}'/'summary.json')
        for seed in (20261113,20261117):
            for arm,backend,src in (('cold','native',root/'frozen'),('no_cold','native',root/'no_cold'/'frozen'),
                                    ('paired','candidate',root/'frozen')):
                by_gs={}
                for gs in (32,368,704):
                    row=read(src/f'{backend}_{seed}_{gs}_{case}'/'summary.json')
                    require=('external','trace','requests')
                    if any(row[k]!=ref[k] for k in require):
                        raise ValueError('Mismatched frozen demand')
                    by_gs[gs]=row
                native=read(root/'frozen'/f'native_{seed}_704_{case}'/'summary.json')
                record=dict(case=case,seed=seed,arm=arm)
                for name in ('reward','mean_ms','p99_ms','fee','severe','censored','dropped','terminal'):
                    last=by_gs[704][name]
                    record.update({name:last,
                        name+'_minus_32':last-by_gs[32][name],name+'_minus_368':last-by_gs[368][name],
                        name+'_minus_rule':last-ref[name],name+'_minus_cold':last-native[name]})
                records.append(record)
    frame=pd.DataFrame(records)
    frame.to_csv(output/'late_paired_contrasts.csv',index=False)
    sums=[]
    for arm in ('paired','no_cold'):
        g=frame[(frame.arm==arm)&(frame['case'].isin(('925','926')))]
        beats=(g.reward_minus_cold>0)&(g.mean_ms_minus_cold<0)
        late=(g.reward_minus_368>0)&(g.mean_ms_minus_368<0)
        safe=(g[['severe_minus_cold','censored_minus_cold','dropped_minus_cold']]<=0).all(axis=1)
        sums.append(dict(arm=arm,n=int(len(g)),outperforms_original=int(beats.sum()),
                         improved_after_368=int(late.sum()),safety_matches=int(safe.sum()),
                         promotion=bool((beats&late&safe).all())))
    (output/'pilot_decisions.json').write_text(json.dumps(sums,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    a.output.mkdir(exist_ok=True,parents=True)
    late(a.root,a.output)
