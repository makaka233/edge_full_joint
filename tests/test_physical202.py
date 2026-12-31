from pathlib import Path
import numpy as np
from simulation.usage202 import make
from training.physical199 import Engine,observation,summary
from training.physical200 import decision

def test_nested():
    for s in range(2020101,2020105):
        a,b=make(s,profile="nested"),make(s)
        assert ((b["subscriptions"]>=0)&(b["subscriptions"]<=b["terminals"][:,None])).all()
        np.testing.assert_array_equal(a["demand"],b["demand"][:,:,:8])
        for k in ("bw","cpu","ram","ssd","routes"):
            np.testing.assert_array_equal(a[k],b[k])
        assert (b["demand"].sum(2)>a["demand"].sum(2)).all()
        for k in ("demand","bw","cpu"):
            np.testing.assert_array_equal(b[k],make(s,2)[k][:len(b[k])])


def test_pair():
    seed=2020101
    w=make(seed)
    fingerprints=[]
    for arm in ("packed","shared"):
        x=decision(arm,observation(w))
        h=Engine(w,seed*29+17,Path("runs/results/REBUILD201/physical201.dll"))
        try:
            rec=h.run(x,310,warm=True,drain=True)
            assert summary(rec,310,w)["meta"]["numeric_pass"]
            fingerprints.append(np.r_[rec["meta"][6:8],rec["stats"][:,[0,3,22,23]].ravel()])
        finally:
            h.close()
    np.testing.assert_array_equal(*fingerprints)
