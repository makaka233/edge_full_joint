"""Offline checks of saved D09 actions and admitted demand. Does not run a policy update."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from comparison.d09 import EVAL, SEEDS, Learners, MixDemand, H, key, placement_features
from comparison.env_acceptance import write
from agents.deployment.policy import decode_scores_original
from simulation.topology import CPU, STAGE_SERVICE, WORK


def verify(folder, partial=False):
    root = Path(folder)
    data = json.loads((root/'summary.json').read_bytes())
    manifest = json.loads((root/'manifest.json').read_bytes())
    assert data['sha']==manifest['sha'] and (partial or data['complete'])
    torch.set_num_threads(1)
    models = {s:Learners(s) for s in SEEDS}
    grouped = defaultdict(list)
    for row in data['results']:
        grouped[row['traffic']].append(row)
    if not partial:
        assert len(data['results'])==len(SEEDS)*(1+len(EVAL))
        for s in SEEDS:
            assert sum(r['training'] and r['seed']==s for r in data['results'])==1
            assert all(data['updates'][str(s)][k]==0 for k in ('D','baseline','S','T'))
        for t in EVAL:
            assert set(r['seed'] for r in grouped[t])==set(SEEDS)
    bounds = {}
    checked = 0
    for t, rows in grouped.items():
        d = MixDemand(t)
        previous = {}
        for p in range(max(len(r['steps']) for r in rows)):
            start = p*H
            selected = [r for r in rows if p<len(r['steps'])]
            for r in selected:
                tag, seed = r['tag'], r['seed']
                m = models[seed]
                step = r['steps'][p]
                assert r['before_hash']==r['after_hash']==manifest['initial'][str(seed)]['D']
                assert r['before']==r['after']==0
                old = previous.get(tag, np.zeros((28,32),bool))
                f = placement_features(old,d)
                if r['training']:
                    x, _, draw, mean = m.proposal(f,p,key(seed,'DS',0,'population'),key(seed,'DS',0,'scene'))
                else:
                    mean = draw = m.d(f).detach().numpy()
                    x = decode_scores_original(mean)
                with np.load(root/f'{tag}-{p}.npz') as a:
                    for k,v in dict(layout=x,features=f.numpy(),mean=mean,draw=draw).items():
                        assert np.array_equal(a[k],v)
                assert sha256(x.tobytes()).hexdigest()==step['matrix']
                previous[tag] = x
                checked += 1
            raw = d.read(start, start+H)
            for r in selected:
                step = r['steps'][p]
                assert sha256(raw.tobytes()).hexdigest()==step['source_full_period_sha']
                if not r['severe'] or p+1!=len(r['steps']):
                    continue
                assert r['sustained_s']==30 and r['live']>2500
                assert r['original_return'] is None and r['mean_ms'] is None
                tag = r['tag']
                assert sha256((root/f'{tag}.chk').read_bytes()).hexdigest()==r['snapshot_sha']
                if r['seconds']>start+H:
                    continue
                new = raw[raw['t']<r['seconds']]
                before = r['steps'][p-1]['admitted'] if p else 0
                assert len(new)==r['admitted']-before
                counts = np.bincount(new['svc'],minlength=10)[STAGE_SERVICE]
                available = (r['seconds']-start)*(previous[tag]@CPU)
                deficit = counts-np.floor(available/WORK+1.e-8).astype(int)
                k = int(deficit.argmax())
                # A separate counterfactual bound for the unchanged full-period
                # layout. Even at period end only H seconds of CPU are available
                # to requests that arrived in the first H-30 seconds of this GS.
                early = raw[raw['t']<start+H-30]
                count = np.bincount(early['svc'],minlength=10)[STAGE_SERVICE]
                cap = H*(previous[tag]@CPU)
                gap = count-np.floor(cap/WORK+1.e-8).astype(int)
                j = int(gap.argmax())
                with np.load(root/f'{tag}-{p}.npz') as a:
                    mean_layout = decode_scores_original(a['mean'])
                mean_limit = np.floor(H*(mean_layout@CPU)/WORK+1.e-8).astype(int)
                bounds[tag] = dict(period=p+1,elapsed_s=r['seconds']-start,
                    same_input_no_noise=dict(hosts_j=np.flatnonzero(mean_layout[j]).tolist(),
                        max_by_7200_j=int(mean_limit[j]),
                        largest_lower_bound=max(0,int((count-mean_limit).max()))),
                    fixed_period=dict(stage=j,hosts=np.flatnonzero(previous[tag][j]).tolist(),
                        count_by_7170=int(count[j]),max_by_7200=int(count[j]-gap[j]),
                        min_pending_last_30s=max(0,int(gap[j]))),
                    stage=k,service=int(STAGE_SERVICE[k]),hosts=np.flatnonzero(previous[tag][k]).tolist(),
                    requests=int(counts[k]),stage_work=float(WORK[k]),
                    total_work=float(counts[k]*WORK[k]),available_work=float(available[k]),
                    min_pending=max(0,int(deficit[k])),actual_pending=r['pending'])
            d.advance()
    result = dict(sha=data['sha'],verified_actions=checked,trajectories=len(data['results']),bounds=bounds)
    if not partial:
        write(root/'audit.json',result)
    return result
