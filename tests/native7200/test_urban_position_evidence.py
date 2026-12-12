"""Verify the published small files without a native simulation or model archive."""
import csv
from hashlib import sha256

import numpy as np
import pytest

from edge_joint.native7200.validation import urban_position as audit

PLAN, RUN = audit.ROOT/'plan', audit.ROOT/'physical'


def table(file):
    with file.open(encoding='utf8') as f:
        return list(csv.DictReader(f))


def test_paired_deployments_match_before_and_after_optimization():
    src,city,receipt,seals = audit.inputs()
    cases = audit.select(PLAN,src,city['hardware'],seals)
    data = audit.read(RUN/'physical.json')
    assert data['plan_sha256']==audit.digest(PLAN/'plan.json')
    assert data['gs']==len(data['rows'])==42 and data['training_updates']==0
    checks = {}
    for row in data['rows']:
        key = row['day'],row['arm']
        assert key not in checks
        checks[key]=row
        if row['arm']!='ref':
            assert row['matrix_sha256']==sha256(cases[key[0]][key[1]]).hexdigest()
        assert row['reward_raw']==pytest.approx(-.01*row['penalized_ms']-row['holding'],abs=1e-8)
        assert row['switch']==row['pending_target']==0
    for d,k in audit.CASES:
        counts,_ = audit.history(city,receipt,d,k)
        paths = audit.Paths(city['hardware'],counts)
        for seed,mode in audit.GROUPS:
            group = audit.read(PLAN/f's{seed}_{d}_{mode}.json')
            q = audit.matrix(group['layouts']['Q'])
            for a,entry in group['layouts'].items():
                x = q.copy()
                for step in entry['steps']:
                    for s,j in step['removed']:
                        assert x[s,j]
                        x[s,j] = False
                    for s,j in step['added']:
                        assert not x[s,j]
                        x[s,j] = True
                    assert sha256(x).hexdigest()==step['matrix_sha256']
                    assert audit.legal(x, city['hardware']) and np.array_equal(x.sum(1),q.sum(1))
                    assert step['end_ms'] <= step['start_ms']+1e-9
                assert np.array_equal(x, cases[d][entry['arm']])
                assert entry['holding']==pytest.approx(checks[d,entry['arm']]['holding'],abs=1e-10)
                for score in audit.MODES:
                    assert entry[score+'_ms']==pytest.approx(paths.score(x[None],score)[0],abs=1e-9)


def test_full_clock_and_per_stage_support():
    data=audit.read(RUN/'physical.json')
    pairs=table(RUN/'pairs.csv')
    assert len(pairs)==56 and len(data['pass_counts'])==14
    for row,original in zip(pairs,audit.pairs(data['rows']),strict=True):
        assert row=={k:str(v) if v is not None else '' for k,v in original.items()}
    services,clocks,stages=[table(RUN/f'{f}.csv') for f in ('by_service','clocks','by_stage')]
    assert (len(services),len(clocks),len(stages))==(420,42,1176)
    for r in data['rows']:
        def same(row):
            return (row['arm']==r['arm'] and int(row['day'])==r['day']
                    and ('key' not in row or int(row['key'])==r['key']))
        group=list(filter(same,services))
        assert sum(int(i['timeouts']) for i in group)==r['timeouts']
        assert sum(int(i['requests']) for i in group)==r['arrived']
        ms=sum(int(i['requests'])*float(i['penalized_ms']) for i in group)/r['arrived']
        assert ms==pytest.approx(r['penalized_ms'],abs=1e-7)
        (clock,)=filter(same,clocks)
        for k in ['cpu','access','inter','wireless']:
            time=float(clock[k+'_timeout'])
            if r['completed']:
                time+=r['completed']/r['arrived']*(float(clock[k+'_idle'])+float(clock[k+'_extra']))
            assert time==pytest.approx(r[k],abs=1e-7)
        x=np.zeros((28,32),bool)
        for item in filter(same,stages):
            i=int(item['stage'])
            x[i,list(map(int,item['nodes'].split()))]=True
            dispatch=np.fromstring(item['by_node'],dtype=int,sep=' ')
            assert not dispatch[~x[i]].any() and dispatch.sum()==int(item['dispatched'])
        assert sha256(x).hexdigest()==r['matrix_sha256']
