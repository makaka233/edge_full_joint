"""Read-only comparison of trusted local profile_runtime outputs across builds."""
import argparse
import json
from pathlib import Path
from statistics import median

from .compare_resume import (StateComparison, checked_manifest, complete_run,
                             digest, optimizer_bindings, run)


def timings(path):
    return [json.loads(line) for line in (path/'timing.jsonl').read_text().splitlines()]


def compare(root,steps=1):
    import torch
    left, right = root/'baseline', root/'optimized'
    a, b = timings(left), timings(right)
    expected = [(300,13),(300,14)]*3 + [(7200*steps,13)]
    keys = ['traffic','physical_sha256','requests','stats','network_calls','dispatch_hash64']
    if steps==3:
        keys.extend(['nonfinal_count','final_count'])
        for rows in (a,b):
            assert len(rows[-1]['boundaries'])==steps
            assert len(rows[-1]['traffic'])==steps+1
            for row in rows:
                assert row['nonfinal_count']+row['final_count']==row['stats']['decisions']
        for x,y in zip(a[-1]['boundaries'],b[-1]['boundaries'],strict=True):
            for key in ('until','stats','dispatch_hash64','network_calls','nonfinal_count','final_count'):
                assert x[key]==y[key], (x['until'],key)
    for rows in (a,b):
        assert [(r['seconds'],r['seed']) for r in rows] == expected
    for i,(x,y) in enumerate(zip(a,b,strict=True)):
        fields = keys + (['account','rng'] if i<6 else ['rewards','e2e_ms','raw_sha256'])
        for field in fields:
            assert x[field] == y[field], (i,field)
            if i<6:
                assert x[field] == a[i%2][field], (i,'repeat',field)
    if (root/'original').is_dir():
        for i,z in enumerate(timings(root/'original')):
            for field in ['traffic','physical_sha256','requests','stats','account','rng']:
                assert z[field]==a[i][field], ('original',i,field)

    summaries, manifests, states, identities = [], [], [], []
    for arm in (left,right):
        identity = json.loads((arm/'identity.json').read_text())
        identities.append(identity)
        summary = complete_run(arm/'full',13)
        del summary['runtime_s']
        summaries.append(summary)
        cp = arm/f'full/seed13_checkpoints/gs{steps:05d}'
        manifest = checked_manifest(cp)
        assert manifest['code_sha256']==identity['code']
        assert manifest['physical_verify']['code']==0
        assert manifest['files']['physical.bin']==a[-1]['physical_sha256']
        assert digest(arm/'full/seed13_raw.csv')==a[-1]['raw_sha256']
        manifests.append(manifest)
        states.append(torch.load(cp/'learner.pt',map_location='cpu',weights_only=False))
    assert summaries[0]==summaries[1]
    assert identities[0]['profile_script']==identities[1]['profile_script']
    delta = sorted(k for k in identities[0]['code'].keys() | identities[1]['code'].keys()
                   if identities[0]['code'].get(k)!=identities[1]['code'].get(k))
    assert set(delta) <= {'edge_joint/native7200/native/native_exact.cpp',
                          'edge_joint/native7200/formal_demand.py','configs/native7200/contract.json',
                          'artifacts/fast_exact.dll','artifacts/libfast_exact.so'}, delta
    assert optimizer_bindings(states[0])==optimizer_bindings(states[1])
    cmp = StateComparison()
    cmp.equal(*states)
    result = dict(heads=[i['head'] for i in identities],source_delta=delta,
                  ledgers=run(left/'full',right/'full',13),
                  paired_fields=keys,matched_pairs=len(a),physical_sha256=a[-1]['physical_sha256'],
                  checkpoint_files=[m['files'] for m in manifests],
                  learner_fields=list(states[0]),compared_nodes=dict(cmp.counts),
                  excluded=cmp.excluded,bindings=optimizer_bindings(states[0]),
                  short_medians={},full={})
    metrics = ['generate_s','inject_s','inference_s','other_dispatch_s','physical_events_s',
               'pipeline_s','learn_s','save_s','total_s']
    if steps==3:
        metrics.extend(['snapshot_s','heuristic_s','links_s','nonfinal_s','final_s','dispatch_rest_s'])
    for key in metrics:
        x,y = a[-1][key],b[-1][key]
        result['full'][key]=dict(before=x,after=y,speedup=x/y if y else None,
            before_pct=100*x/a[-1]['total_s'],after_pct=100*y/b[-1]['total_s'])
        if key in a[0]:
            for seed in (13,14):
                pair=[median(r[key] for r in rows[:-1] if r['seed']==seed) for rows in (a,b)]
                result['short_medians'].setdefault(seed,{})[key]=pair
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps',type=int,choices=(1,3),default=1)
    parser.add_argument('root', type=Path, help='Trusted local run directory containing learner.pt files')
    args = parser.parse_args()
    if not __debug__:
        parser.error('Enable Python assertions')
    print(json.dumps(compare(args.root,args.steps),indent=2))
