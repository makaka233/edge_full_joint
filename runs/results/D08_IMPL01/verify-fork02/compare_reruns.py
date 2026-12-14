"""Compare completed earlier trials and archived parameters to the final run."""
from pathlib import Path
import hashlib
import json
import subprocess

import numpy as np

root = Path('runs/results/D08_IMPL01')
new = root/'run05'
checks = []
def compare(x,y,p=''):
    if isinstance(x,dict):
        assert set(x)==set(y)
        return sum(compare(x[k],y[k],p+'/'+k) for k in x)
    if isinstance(x,list):
        assert len(x)==len(y)
        return sum(compare(u,v,p+'/'+str(i)) for i,(u,v) in enumerate(zip(x,y)))
    if x!=y:
        assert p.endswith('/failure_sha') or p.endswith('/snapshot'),(p,x,y)
        return 1
    return 0
for run in ('run01','run02','run03'):
    old = root/run
    names = sorted(set(p.name for p in old.glob('train-*.json')) &
                   set(p.name for p in new.glob('train-*.json')))
    changed = 0
    for name in names:
        changed += compare(json.loads((old/name).read_text()),json.loads((new/name).read_text()))
        with np.load((old/name).with_suffix('.npz')) as a, np.load((new/name).with_suffix('.npz')) as b:
            assert a.files==b.files
            for key in a.files:
                np.testing.assert_array_equal(a[key],b[key])
    weights = sorted(set(p.name for p in old.glob('*-round*.json')) &
                     set(p.name for p in new.glob('*-round*.json')))
    for name in weights:
        a = json.loads((old/name).read_text())
        b = json.loads((new/name).read_text())
        assert a['actors']==b['actors'],name
        for folder,row in ((old,a),(new,b)):
            path=(folder/name).with_suffix('.pt')
            assert hashlib.sha256(path.read_bytes()).hexdigest()==row['sha256']
    checks.append(dict(old=run,new='run05',identical_trajectory_values=len(names),
        identical_checkpoints=len(weights),different_snapshot_fingerprints=changed,
        trajectories=names,checkpoints=weights))
report = dict(review_sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),comparisons=checks)
(root/'verify-fork02'/'reruns.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
print([(c['old'],c['identical_trajectory_values'],c['identical_checkpoints'],c['different_snapshot_fingerprints']) for c in checks])
