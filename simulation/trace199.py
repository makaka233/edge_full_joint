"""Same frozen D, same traffic, compare live egress pricing on local suffixes.
No training. Run from repo root with python -B -m simulation.trace199.
"""
from hashlib import sha256
import numpy as np
from training.physical199 import ROOT, Engine, choose, observation, save
from simulation.products199 import make


def main():
    w=make(1994101,1)
    x=choose('speed',observation(w))
    checkpoint=53260
    captures=[]
    for key,dll in [('delivery','physical199.dll'),('exit','exit199.dll')]:
        path=ROOT/f'{key}_trace.npz'
        if not path.exists():
            h=Engine(w,1994101*29+17,ROOT/dll)
            try:
                r=h.run(x,checkpoint,warm=True)
                np.savez_compressed(path,x=x,**r)
            finally:h.close()
        with np.load(path) as f:
            data={k:f[k] for k in f.files}
        np.testing.assert_array_equal(data['x'],x)
        assert data['meta'][4]==checkpoint
        captures.append(data)
    a,b=captures
    np.testing.assert_array_equal(a['seen'],b['seen'])
    np.testing.assert_array_equal(a['meta'][6:8],b['meta'][6:8])
    np.testing.assert_array_equal(a['stats'][:,[0,3,22,23]],b['stats'][:,[0,3,22,23]])
    result=dict(seed=1994101,second=checkpoint,total=int(a['seen'].sum()),
        x_sha256=sha256(x.tobytes()).hexdigest(),
        digest=a['meta'][6:8].tolist(),pending=[r['meta'][1] for r in captures],
        d_pending=[r['stats'][3,0]-r['stats'][3,1] for r in captures],
        node31_mib=[r['traffic'][31]-r['sent'][31] for r in captures])
    save(ROOT/'trace_comparison.json',result)
    print(result)


if __name__=='__main__':
    main()
