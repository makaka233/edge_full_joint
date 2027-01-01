"""Standalone, read-only comparison on both full validation arms from batch 1."""
import argparse
from pathlib import Path
import time
import json
import hashlib
import numpy as np
from training import meter204 as meter


def compare(arm, folder, check_only=False):
    original=meter.ROOT/'D4_s1/b000001/2'
    path=original/f'30_{arm}.npz'
    with np.load(path) as raw:
        seed,tape,x=int(raw['seed']),int(raw['tape']),raw['target']
    stem=folder/f'14400_{arm}'
    digest=hashlib.sha256(meter.LIB.read_bytes()).hexdigest()
    if check_only:
        stamp=json.loads((folder/f'verified_{arm}.json').read_text())
        wall,dt=stamp['wall'],stamp['cpu']
    else:
        if stem.with_suffix('.npz').exists():
            raise FileExistsError(stem)
        cpu=time.thread_time()
        wall=meter.simulate(seed,x,tape,14400,str(stem))
        dt=time.thread_time()-cpu
    ref=original/f'14400_{arm}.npz'
    while not ref.with_suffix('.json').exists():
        time.sleep(20)
    with np.load(stem.with_suffix('.npz')) as test, np.load(ref) as base:
        assert sorted(test.files)==sorted(base.files)
        for key in test.files:
            if key!='wall':
                np.testing.assert_array_equal(test[key],base[key],err_msg=key)
        out=dict(n=int(test['stats'][:,0].sum()),wall=wall,cpu=dt,
                 original_wall=float(base['wall']),arm=arm,identical=True)
        if digest!=hashlib.sha256(meter.LIB.read_bytes()).hexdigest():
            raise RuntimeError('meter changed during validation')
        out['digest']=digest
        print(out,flush=True)
        (folder/f'verified_{arm}.json').write_text(json.dumps(out))


if __name__=='__main__':
    meter.frozen()
    parser=argparse.ArgumentParser()
    parser.add_argument('label')
    parser.add_argument('--check-only',action='store_true')
    args=parser.parse_args()
    folder=meter.ROOT/args.label
    meter.LIB=folder/'fast.dll'
    for arm in (0,1):
        compare(arm,folder,args.check_only)
