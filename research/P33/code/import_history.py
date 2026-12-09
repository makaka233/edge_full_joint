"""Optional older physical evidence importer; original records are not modified.

Use only prior training cases H982/H983; prior reported test cases are deliberately
excluded from training to avoid reusing evaluation labels as training samples.
"""
from __future__ import annotations
import argparse,json,re
from pathlib import Path


def run(roots,out):
    rows=[]
    for root in roots:
        for a in sorted(root.glob('train*base*-H98?-raw.json')):
            case=int(re.search(r'-H(\d+)',a.name).group(1))
            if case not in (982,983):continue
            if '-baseline-' in a.name:
                sibling=a.with_name(a.name.replace('-baseline-','-candidate-'))
            else:
                sibling=a.with_name(a.name.replace('-base-','-swap-'))
            if not sibling.exists():continue
            left=json.loads(a.read_text());right=json.loads(sibling.read_text())
            base=sum(x['reward_raw'] for x in left)/len(left)
            changed=sum(x['reward_raw'] for x in right)/len(right)
            assert [x['trace_sha256'] for x in left]==[x['trace_sha256'] for x in right]
            assert len(left)==len(right)==4
            seed=int(re.search(r'(13|17)$',str(root)).group(1))+20261100
            rows.append(dict(seed=seed,case=case,index=len(rows)+1,windows=4,
                base_hex=left[0]['active_matrix'],candidate_hex=right[0]['active_matrix'],
                base_reward=base,candidate_reward=changed,gain=changed-base,
                origin='P32_completed_physical_training_pair',source_base=str(a.name),source_candidate=str(sibling.name)))
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('w') as f:
        for row in rows:f.write(json.dumps(row)+'\n')
    print('IMPORTED',len(rows),'real completed P32 train-case pairs',out)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--roots',nargs='+',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args();run(args.roots,args.out)
