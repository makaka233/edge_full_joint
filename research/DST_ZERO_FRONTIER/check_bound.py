"""Independently check solo and disjoint-pair certificates against every completed request."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np


def verify(certificate, reference):
    certified = json.loads(certificate.read_bytes())
    ref = json.loads((reference/'flows.json').read_bytes())
    if certified['request_identity_sha256'] != ref['request_identity_sha256']:
        raise ValueError('Different request stream')
    with gzip.open(reference/'requests.jsonl.gz','rt',encoding='utf-8') as stream:
        rows = (json.loads(line) for line in stream)
        delays = []
        for r in rows:
            if not r['on_time']:
                raise ValueError('The bound test requires a completing reference policy')
            delays.append(r['penalized_e2e_seconds'])
    with np.load(certificate.with_suffix('.npz')) as data:
        residual = np.asarray(delays) - data['solo_seconds']
        a,b = data['pairs'].T
        if len(set(np.r_[a,b].tolist())) != 2*len(a):
            raise ValueError('Requests are double-counted')
        penalty = data['pair_penalty_seconds']
        margin = (residual[a]+residual[b]) - penalty
        summed = penalty.sum()
        group_min = None
        if 'group_members' in data:
            groups = data['group_members']
            members = groups[groups>=0]
            if np.unique(members).size != members.size or np.max(members)>=len(delays):
                raise ValueError('Invalid group partition')
            cost = data['group_penalty_seconds']
            slack = np.sum(np.where(groups>=0,residual[groups],0.),axis=1)-cost
            group_min = float(slack.min()*1000)
            if slack.min() < -1e-7:
                raise AssertionError('A physical group violated its bound')
            summed = cost.sum()
    if residual.min() < -1e-7 or np.min(margin,initial=0.) < -1e-7:
        raise AssertionError('A physical request or pair violated its bound')
    if abs((np.mean(delays)-residual.mean()+summed/len(delays))*1000
           -certified['certified_mean_ms']) > 1e-7:
        raise AssertionError('Aggregate certificate does not reproduce')
    return dict(requests=len(delays),pairs=len(a),minimum_solo_slack_ms=float(1000*residual.min()),
                minimum_pair_slack_ms=None if not len(a) else float(1000*margin.min()),
                minimum_group_slack_ms=group_min)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--certificate',type=Path,required=True)
    p.add_argument('--reference',type=Path,required=True)
    args=p.parse_args()
    print(json.dumps(verify(args.certificate,args.reference),indent=2))
