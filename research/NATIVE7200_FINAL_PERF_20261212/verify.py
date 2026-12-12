"""Read-only analysis for locally generated, trusted paired checkpoints."""
import argparse
import csv
import json
from pathlib import Path

import torch

from edge_joint.native7200.paths import RESULTS
from edge_joint.native7200.validation.analyze_stability import read_arm, signals, MIB
from edge_joint.native7200.validation.compare_resume import (
    StateComparison, optimizer_bindings, checked_manifest, complete_run, run)

OLD=RESULTS/'NATIVE7200_STABILITY_20261212/paired'


def metrics(folder):
    return [json.loads(line) for line in (folder/'metrics.jsonl').read_text().splitlines()]


def states(a,b,seed,gs,*,same_code=True):
    rel=f'seed{seed}_checkpoints/gs{gs:05d}'
    left,right=[folder/rel for folder in (a,b)]
    m,n=checked_manifest(left),checked_manifest(right)
    assert m['physical_verify']['code']==0 and m['next_period']==gs
    assert m['seed']==seed and m['total_periods']==12
    assert m['files']['physical.bin']==n['files']['physical.bin']
    assert {k:v for k,v in m.items() if k not in ('code_sha256','files')}=={
        k:v for k,v in n.items() if k not in ('code_sha256','files')}
    delta=sorted(k for k in set(m['code_sha256'])|set(n['code_sha256'])
                 if m['code_sha256'].get(k)!=n['code_sha256'].get(k))
    if same_code:
        assert not delta
    else:
        assert set(delta)=={'artifacts/fast_exact.dll','configs/native7200/contract.json',
                            'edge_joint/native7200/native/native_exact.cpp',
                            'edge_joint/native7200/training_records.py',
                            'edge_joint/native7200/training_checkpoint.py'}
    x,y=[torch.load(p/'learner.pt',map_location='cpu',weights_only=False) for p in (left,right)]
    comparison=StateComparison()
    comparison.equal(x,y)
    assert optimizer_bindings(x)==optimizer_bindings(y)
    assert len(y['s'].data)==32768
    return dict(gs=gs,seed=seed,source_delta=delta,hashes=[m['files'],n['files']],
                state_equal=True,counts=dict(comparison.counts),excluded=comparison.excluded,
                replay=len(y['s'].data),position=y['s'].position,bindings=optimizer_bindings(y))


def costs(rows):
    windows=[r for r in rows if r['kind']=='period']
    chunks=[r for r in rows if r['kind']=='chunk']
    end=rows[-1]
    assert end['kind']=='end'
    return dict(gs=len(windows),total=end['wall'],peak_mib=end['peak_ws']/MIB,
                elapsed=sum(w['wall'] for w in windows),forward=sum(r['inference_s'] for r in chunks),
                calls=sum(r['network_calls'] for r in chunks),advance=sum(r['wall'] for r in chunks),
                requests=sum(r['requests'] for r in rows if r['kind']=='traffic' and r['gs']<=12),
                save=[w['save'] for w in windows if 'save' in w],
                save_bytes=[w['save_bytes'] for w in windows if 'save' in w])


def compare(root):
    torch.set_num_threads(1)
    a=root/'serial/13'
    b=root/'resume/13'
    serial=read_arm(a,'13a')[0]
    result={'serial':costs(serial),'baseline':{},'checks':{}}
    for label in ['13a','13b']:
        old=read_arm(OLD/label,label)[0]
        assert signals(old)==signals(serial)
        result['baseline'][label]=costs(old)
        result['checks'][label]=run(OLD/label,a,13)
    for gs in (8,12):
        result['checks'][f'baseline_{gs}']=states(OLD/'13a',a,13,gs,same_code=False)
    parallel=root/'parallel'
    batch=json.loads((parallel/'batch.json').read_text())
    assert list(batch['codes'].values())==[0]*5
    memory=[json.loads(line) for line in (parallel/'memory.jsonl').read_text().splitlines()]
    assert max(len(row['ws']) for row in memory)==5
    batch.update(peak_sample_mib=max(r['sum_ws'] for r in memory)/MIB,
                 min_available_mib=min(r['available'] for r in memory)/MIB)
    result['parallel']=batch
    result['workers']={}
    identity=json.loads((a/'seed13_run_identity.json').read_text())['code_sha256']
    for seed in range(13,18):
        d=parallel/str(seed)
        rows=metrics(d)
        assert [r['kind'] for r in rows]==(['traffic']+['chunk']*24+['period'])*8+['end']
        assert [r['gs'] for r in rows if r['kind']=='period']==list(range(1,9))
        assert [r['until'] for r in rows if r['kind']=='chunk']==[300*i for i in range(1,193)]
        cp=d/f'seed{seed}_checkpoints/gs00008'
        manifest=checked_manifest(cp)
        assert manifest['code_sha256']==identity
        assert manifest['physical_verify']['code']==0 and manifest['physical_time']==57600
        assert json.loads((d/f'seed{seed}_status.json').read_text())['status']=='PAUSED'
        assert rows[-2]['replay']==32768
        with (d/f'seed{seed}_engineering.csv').open(newline='') as f:
            ledger=list(csv.DictReader(f))
        assert [int(k['gs']) for k in ledger]==list(range(8))
        state=torch.load(cp/'learner.pt',map_location='cpu',weights_only=False)
        assert list(state['open_periods'])==[7] and len(state['history'])==7
        assert len(state['s'].data)==32768 and state['next_period']==8
        assert len(state['s'].macro_receipts)==8
        optimizer_bindings(state)
        assert all(k['arrived']==k['completed']+k['timed_out'] for k in state['history'])
        summary=costs(rows)
        assert summary['requests']==sum(int(k['arrivals']) for k in ledger)
        summary.update(pending_gs=8,active=int(ledger[-1]['active_requests']),settled=state['history'])
        result['workers'][seed]=summary
        del state
        if seed in (13,14):
            target=serial if seed==13 else metrics(OLD/'14a')
            assert signals(rows[:-1])==signals(target[:8*26])
            result['checks'][f'parallel_{seed}']=states(
                a if seed==13 else OLD/'14a',d,seed,8,same_code=seed==13)
    result['resume']=costs(metrics(b))
    result['checks']['resume_12']=states(a,b,13,12)
    result['checks']['resumed_ledgers']=run(a,b,13)
    direct,continued=[complete_run(x,13) for x in (a,b)]
    for value in (direct,continued):
        del value['runtime_s']
        value.pop('peak_rss_kib',None)
    assert direct==continued
    # The diagnostic dispatch hash starts fresh on process restart.
    def suffix(r):
        return signals([{**x,'dispatch':None} for x in r])
    assert suffix(serial[8*26:])==suffix(metrics(b))
    result['checks']['restart_suffix_counts_traffic_and_samples']=True
    print(json.dumps(result,indent=2,default=lambda x:x.item()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path,help='Only use trusted local experiment artifacts')
    args=p.parse_args()
    if not __debug__:
        p.error('Enable Python assertions')
    compare(args.root)
