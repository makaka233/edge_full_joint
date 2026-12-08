"""Independently check source artifacts and both replacement orders using Python only."""
import argparse
import csv
import hashlib
import json
from math import isclose
from pathlib import Path


def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def verify(root):
    receipt=json.loads((root/'verification.json').read_bytes())
    for name,identity in receipt['manifest'].items():
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==identity,name
    ordered=read(root/'effects.csv'); full=[]
    for case in ('923','924'):
        for seed in (20261113,20261117):
            mean={};flow=None; a_source={}
            for d,s in ((0,0),(64,0),(0,64),(64,64)):
                p=root/f'{case}_{seed}_D{d}_S{s}';m=json.loads((p/'summary.json').read_bytes())
                rows=read(p/'windows.csv')
                assert len(rows)==16 and sum(int(x['requests']) for x in rows)==m['requests']
                same=[(r['period'],r['requests'],r['trace'],r['external']) for r in rows]
                if flow is None:flow=same
                assert flow==same
                mean[d,s]=sum(float(x['mean_ms'])*int(x['requests']) for x in rows)/m['requests']
                assert isclose(mean[d,s],m['mean_ms'],rel_tol=1e-12)
                for metric,value in [('reward',sum(float(x['reward_raw']) for x in rows)/16),('fee',sum(float(x['holding'])+float(x['switch']) for x in rows)),('severe',sum(float(x['reward_raw'])<=-20 for x in rows)),('censored',sum(int(x['censored']) for x in rows))]:
                    assert isclose(m[metric],value,abs_tol=1e-10)
                assert m['temperature']==(.5 if s==0 else 0.)
                assert all(r['matrix']==m['matrix'] for r in rows)
                a_source[d,s]=m
            for d in (0,64):
                assert a_source[d,0]['D_sha256']==a_source[d,64]['D_sha256']
                assert a_source[d,0]['matrix']==a_source[d,64]['matrix']
            for s in (0,64):
                assert a_source[0,s]['S_sha256']==a_source[64,s]['S_sha256']
                assert a_source[0,s]['S_full_state']==a_source[64,s]['S_full_state']
            a,b,h,z=(mean[k] for k in ((0,0),(64,0),(0,64),(64,64)))
            checked={'D_given_S0':a-b,'S_given_D64':b-z,'S_given_D0':a-h,'D_given_S64':h-z,
                     'D_order_average':(a-b+h-z)/2,'S_order_average':(a-h+b-z)/2,'total_gain':a-z}
            summary=next(r for r in ordered if r['case']==case and r['seed']==str(seed) and r['metric']=='mean_ms')
            for k,v in checked.items():
                assert isclose(float(summary[k]),v,rel_tol=1e-10,abs_tol=1e-8)
            full.append(checked)
    return dict(cells=16,windows=256,request_streams=2,matched_seed_workload_pairs=4,
                averages={k:sum(r[k] for r in full)/len(full) for k in full[0]})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path)
    print(json.dumps(verify(p.parse_args().root),indent=2))
