"""Import completed P32 *same-count D0* position physical comparisons as training.

These cases (H986/987) were previously seen in P32 diagnostic work and are
NEVER reused as untouched P33 holdouts. Excludes static224/expert layouts.
The 'faster' proposal itself is NOT counted as neural-policy learning.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path

def run(roots,out):
    data=[]
    for seed,root in roots:
        for case in (986,987):
            a=json.loads((root/f'D0-H{case}-raw.json').read_text())
            for kind in ('random','faster','slower'):
                b=json.loads((root/f'D0-{kind}-H{case}-raw.json').read_text())
                assert len(a)==len(b)==8
                assert [z['trace_sha256'] for z in a]==[z['trace_sha256'] for z in b]
                data.append(dict(seed=seed,case=case,windows=8,
                    base_hex=a[0]['active_matrix'],candidate_hex=b[0]['active_matrix'],
                    base_reward=sum(z['reward_raw'] for z in a)/8,
                    candidate_reward=sum(z['reward_raw'] for z in b)/8,
                    gain=(sum(z['reward_raw'] for z in b)-sum(z['reward_raw'] for z in a))/8,
                    source=f'P32/D0-{kind}, physical Reward only; proposal heuristic not oracle'))
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('w') as f:
        for r in data:f.write(json.dumps(r)+'\n')
    print('P32_LOCATION_IMPORT',len(data),str(out))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--seed13',type=Path,required=True);ap.add_argument('--seed17',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args();run([(20261113,a.seed13),(20261117,a.seed17)],a.out)
