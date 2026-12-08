"""Audit matched training windows, physical work, and frozen scheduling crossovers."""
import argparse
import csv
from collections import Counter
import json
from pathlib import Path

import torch

from .evaluate import SEEDS
from .summarize import native_continuous_gs


def lines(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def check_training(root,seed):
    ws=root/'native'/'training'/'workers'/'paired'/str(seed)
    cand=root/'candidate'/str(seed)
    own={r['training_gs']:r for r in lines(cand/'windows.jsonl')}
    prefix=root/'prefix'/str(seed)
    source=root/'native'/'training'/'episodes'/'paired'/str(seed)/'training'
    ds={r['training_gs']:(j['meta']['case_id'],r) for p in source.glob('*.json')
        for j in [json.loads(p.read_text())] for r in j['rows']}
    if len(own)!=704 or any(i not in own for i in range(1,705)):
        raise ValueError('Candidate did not complete the registered main budget')
    ds_order=sorted(ds)
    for gs in ds_order:
        case,r=ds[gs]
        candidate=own[gs]
        if (candidate['case_id'],candidate['requests'],candidate['period'])!=(case,r['requests'],r['period']):
            raise ValueError(f'Mismatched native DS case at GS {gs}')
        if gs<=64 and (r['raw_reward'],r['penalized_e2e_ms'])!=(candidate['raw_reward'],candidate['penalized_e2e_ms']):
            raise ValueError('Training-prefix outcomes differ')
    # The legacy raw DS worker stream starts after the 32-window initial warmup.
    native_ds=lines(ws/'native.jsonl')
    initial=lines(prefix/'native.jsonl')
    if len(native_ds)!=len(ds_order)-32 or len(initial)!=32:
        raise ValueError('Missing DS trace evidence')
    for i,r in enumerate(native_ds):
        gs=ds_order[32+i]
        other=initial[i] if i<32 else own[gs]
        if r['trace_sha256']!=other['trace_sha256']:
            raise ValueError(f'Different physical training DS requests at GS {gs}')
    for cycle in range(2):
        rows=lines(ws/f'timing.{cycle}.jsonl')
        if len(rows)!=168:
            raise ValueError('Incomplete native timing trajectory')
        for r in rows:
            gs=native_continuous_gs(cycle,r['period'])
            c=own[gs]
            if (c['trace_sha256'],c['period'],c['requests'])!=(r['trace_sha256'],r['period'],r['requests']):
                raise ValueError(f'Different physical T requests at GS {gs}')
    updates=lines(cand/'updates.jsonl')
    n=torch.load(root/'native'/'snapshots'/str(seed)/'704.pt',weights_only=False,map_location='cpu')
    t=torch.load(cand/'snapshots'/'704.pt',weights_only=False,map_location='cpu')
    legacy_pairs=sum(r['physical_gs'] for p in ws.glob('pairs.*.jsonl') for r in lines(p))
    d_physics=lambda paths: sum(r['auxiliary_physical_windows'] for p in paths for r in lines(p))
    return dict(seed=seed, matched_window_case_counts=704, matched_digest_post32=672,
                identical_reward_latency_prefix=64,
                native_704_counts=n['original_counts'],
                native_auxiliary_direction_windows=d_physics([ws/'online_deployment.jsonl']),
                candidate_auxiliary_direction_windows=d_physics([prefix/'online_deployment.jsonl',cand/'online_deployment.jsonl']),
                native_timing_pair_windows=legacy_pairs, candidate_timing_pair_windows=0,
                native_short_label_groups=n['state']['s']['groups_measured'],
                candidate_short_label_groups=t['s']['groups_measured'],
                native_intervention_actions=n['state']['s']['actions_measured'],
                candidate_intervention_actions=t['s']['actions_measured'],
                candidate_last_update=updates[-1],
                candidate_factual_D_credited_spans=dict(Counter(s for r in updates for s in r.get('d_spans',[]))))


def cross_table(root, name, gs):
    result=[]
    for p in sorted((root/name).glob('*.json')):
        r=json.loads(p.read_text())
        if gs is not None and r['gs']!=gs:
            raise ValueError('Unexpected crossover point')
        src=root/'frozen'/f"{r['dt']}_{r['seed']}_{r['gs']}_{r['case']}"/'summary.json'
        ref=json.loads(src.read_text())
        if any(ref[k]!=r[k] for k in ('trace','requests','external')):
            raise ValueError('Crossover request mismatch')
        result.append({k:r[k] for k in ('case','seed','gs','dt','s','reward','mean_ms','p99_ms','fee','severe','censored','redeploy')})
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    a=p.parse_args()
    a.output.mkdir(exist_ok=True,parents=True)
    audits=[check_training(a.root,seed) for seed in SEEDS]
    (a.output/'training_accounting.json').write_text(json.dumps(audits,indent=2))
    crossed=cross_table(a.root,'crossover',704)+cross_table(a.root,'failure176',176)
    if len(crossed)!=15:
        raise ValueError('Expected all 12 prespecified and three diagnostic crossover trajectories')
    residual=cross_table(a.root,'residual',None)
    if len(residual)!=5:
        raise ValueError('Expected five diagnostic residual ablations')
    with (a.output/'residual.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,residual[0]); w.writeheader(); w.writerows(residual)
    with (a.output/'crossovers.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,crossed[0]); w.writeheader(); w.writerows(crossed)
    print('Verified matched training traffic and all 15 frozen crossovers')
