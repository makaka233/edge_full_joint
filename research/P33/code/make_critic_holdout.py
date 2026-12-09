"""Make UNTOUCHED complete-layout physical value ranking labels from frozen D eval.
Not for fitting critic / actor, only for reporting independent diagnostics.
"""
import argparse,json
from pathlib import Path
import numpy as np

def mask_hex(m):return np.packbits(np.asarray(m,dtype=np.uint8).ravel()).tobytes().hex()

def main(roots,out):
    rows=[]
    for root in roots:
        seed=int(root.name[-2:])+20261100
        bycase={}
        for r in json.loads((root/'result.json').read_text()):
            if not r.get('completed'):continue
            bycase.setdefault(r['case'],{})[r['method']]=r
        for case,arms in bycase.items():
            matrices=np.load(root/f'matrices_H{case}.npz')
            for name in ('P33-trained','P33-position-only-audit','static224'):
                a,b=arms['D0'],arms[name]
                assert a['fingerprint_sha256']==b['fingerprint_sha256']
                rows.append(dict(seed=seed,case=case,windows=a['windows'],base_hex=mask_hex(matrices['D0']),
                    candidate_hex=mask_hex(matrices[name]),gain=b['reward']-a['reward'],
                    net_reward_d0=a['reward'],net_reward_candidate=b['reward'],candidate_arm=name,
                    e2e_d0=a['e2e_ms'],e2e_candidate=b['e2e_ms'],
                    source='P33 untouched full physical evaluation; critic not fitted using these'))
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('w') as f:
        for row in rows:f.write(json.dumps(row)+'\n')
    print('FROZEN_EVAL_PAIRS',len(rows),out)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--roots',nargs='+',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();main(a.roots,a.out)
