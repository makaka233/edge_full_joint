"""Recalculate spatial coverage, hotspot turnover and layout opportunity from exported counts."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def subset(rows, case):
    return [row for row in rows if row['case']==case]


def validate(out):
    data=json.loads((out/'summary.json').read_bytes())
    hashes=read(out/'request_hashes.csv')
    raw=read(out/'window_access_service.csv')
    geo=read(out/'solo_geography.csv')
    trajectories=read(out/'counts.csv')
    proxy=read(out/'layout_costs.csv')
    result={}
    for case, s in data.items():
        rows=subset(raw,case)
        n=np.asarray([[int(r[f'service_{j}']) for j in range(10)] for r in rows]).reshape(168,32,10)
        reg=np.asarray([int(r['region']) for r in rows]).reshape(168,32)
        assert np.all(reg==reg[0])
        assert all((int(r['period']),int(r['access']))==(i//32+1,i%32) for i,r in enumerate(rows))
        np.testing.assert_array_equal(n.sum(axis=(1,2)),[int(r['requests']) for r in subset(hashes,case)])
        assert n.sum()==s['requests']
        by_region=np.stack([n[:,reg[0]==j].sum(axis=1) for j in range(4)],axis=1)
        for kind, count in [('region_service',by_region),('access_service',n)]:
            blk=count.reshape(21,8,-1).sum(axis=1)
            saved=[int(r['requests']) for r in subset(trajectories,case) if r['grouping']==kind]
            np.testing.assert_array_equal(blk.ravel(),saved)
            percent=blk/blk.sum(axis=1,keepdims=True)
            tv=np.abs(np.diff(percent,axis=0)).sum(axis=1)*.5
            np.testing.assert_allclose(tv.mean(),s[kind]['adjacent_block_tv_mean'],rtol=1e-12)
            top=np.argsort(-blk,axis=1,kind='stable')[:,:blk.shape[1]//5]
            held=percent[1:,top[0]].sum(axis=1).mean()
            np.testing.assert_allclose(held,s[kind]['mean_opening_top_quintile_mass_after_block1'])
        cell_n=n.sum(axis=0).ravel()
        g=subset(geo,case)
        assert all((int(r['access']),int(r['service']))==(i//10,i%10) for i,r in enumerate(g))
        gap=np.array([float(r['rule_solo_ms'])-float(r['all_locations_relaxed_solo_ms']) for r in g])
        local=np.array([int(r['all_chain_stages_in_access_region']) for r in g])
        np.testing.assert_allclose(np.average(gap,weights=cell_n),s['rule_solo_gap_mean_ms'])
        np.testing.assert_allclose(np.average(local,weights=cell_n),s['full_chain_stages_represented_in_access_region'])
        for k,v in s['fraction_within_ms_of_all_locations'].items():
            np.testing.assert_allclose(np.average(gap<=float(k)+1e-9,weights=cell_n),v)
        num=s['observed_feasible_layouts']
        pr=subset(proxy,case)
        assert all((int(r['block']),int(r['layout_id']))==(i//num+1,i%num) for i,r in enumerate(pr))
        costs=np.array([float(r['solo_mean_ms']) for r in pr]).reshape(21,num)
        weights=n.reshape(21,8,-1).sum(axis=(1,2))
        static=np.average(costs,axis=0,weights=weights)
        mixed=np.average(np.min(costs,axis=1),weights=weights)
        np.testing.assert_allclose(static.min()-mixed,s['best_static_minus_dynamic_ms'],atol=1e-11)
        result[case]=dict(windows=168,requests=int(cell_n.sum()),observed_matrices=num,
                          rule_exact_all_node_optimum_fraction=float(np.average(np.abs(gap)<=1e-9,weights=cell_n)),
                          blocks_rule_tied_or_won=int(np.sum(costs[:,0]<=costs.min(axis=1)+1e-9)),
                          blocks_rule_strictly_better_than_other_observed_layouts=int(np.sum(costs[:,0]<costs[:,1:].min(axis=1)-1e-9)))
    (out/'data_verification.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True,type=Path)
    validate(p.parse_args().output)
