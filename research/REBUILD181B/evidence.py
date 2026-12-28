"""Validate first 8 paired scenes and cross-version finite arrival semantics.

Run via python -B -m research.REBUILD181B.evidence after both probes and
the capacity01 frozen control. All data stay within runs/results.
"""
import json
from pathlib import Path

import numpy as np

from training.flow181 import digest

ROOT = Path(__file__).resolve().parents[2]/'runs'/'results'


def verify_boundary():
    inputs = []
    for tag in ('REBUILD181', 'REBUILD181B'):
        source = ROOT/tag/'probe01'
        panel = json.loads((source/'summary.json').read_text('utf8'))
        assert panel['complete'] and len(panel['flows']) == 15
        inputs.append((source, panel))
    (a, old), (b, new) = inputs
    assert old['weight'] == new['weight'] and old['temperature'] == new['temperature']
    out = []
    for x, y in zip(old['flows'], new['flows']):
        assert x['mode'] == y['mode'] and x['seed'] == y['seed'] and x['inputs'] == y['inputs']
        q, t = [list(map(json.loads, (folder/flow['path']).read_text('utf8').splitlines()))
                for folder, flow in ((a,x), (b,y))]
        assert q[:-1] == t[:-1] and len(q) == len(t) == 12
        for key in ('mode','seed','draw','frame','network','arrived','pending','x_hex','fingerprint'):
            assert q[-1][key] == t[-1][key]
        out.append(dict(mode=x['mode'], seed=x['seed'], identical_requests_actions_and_boundaries=True,
                        difference_ms=1000*(y['mean_s']-x['mean_s'])))
    print('Matched flows, maximum absolute difference in ms',len(out),
          max(abs(r['difference_ms']) for r in out))
    (b.parent/'probe_pair.json').write_text(json.dumps(out,indent=2),encoding='utf8')


def verify_supported():
    p = ROOT/'REBUILD181B'
    z = json.loads((p/'capacity01'/'summary.json').read_text('utf8'))
    assert z['complete'] and len(z['flows']) == 8 and z['config']['reference']
    proof = {}
    for src in ('G1','L1'):
        rows = [json.loads(l) for l in (p/src/'updates.jsonl').read_text('utf8').splitlines()[:32]]
        agree = 0
        for j, f in enumerate(z['flows']):
            flow = [json.loads(l) for l in (p/'capacity01'/f['path']).read_text('utf8').splitlines()]
            assert len(flow)==12 and flow[-1]['completed']==f['n']
            for off in range(4):
                v = rows[4*j+off]
                assert v['seed']==f['seed']
                with np.load(p/src/v['trace']) as data:
                    st, nd, links, r, alpha, beta, fp, counts = [
                        data[k] for k in ('s_stages','s_nodes','s_links','s_routes','s_alpha','s_beta',
                                          'fingerprint','y_arrived')]
                    for i in range(12):
                        rec = flow[3*off+i%3]
                        assert int(fp[i,0]) == rec['fingerprint'] and int(counts[i]) == rec['arrived']
                        assert digest(nd[i],st[i],alpha[i],beta[i]) == rec['frame']
                        assert digest(links[i].astype(float),r.astype(float)) == rec['network']
                        agree += 1
        proof[src] = dict(matched=agree,over_10k=sum(r['pending_10k'] for r in rows))
        print(src,proof[src])
    (p/'capacity01'/'paired_check.json').write_text(json.dumps(proof,indent=2),encoding='utf8')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions are required')
    verify_boundary()
    verify_supported()
