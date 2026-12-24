"""ABI and catalog checks. No training."""
def smoke(lib,seed):
    for toy in [True,False]:
        k=lib.Kernel(seed,toy)
        c=k.catalog()
        n=len(c["caps"])
        s=len(c["need"])
        if not toy:
            assert (s,n,len(c["bandwidth"]))==(22,32,104)
            assert sum(sum(sum(row) for row in src) for src in c["routes"])==3488
        def identity(z,y):
            return [0.] * sum(len(c["subsets"][h][c["options"][j][idx][h]])
                              for h in range(len(c["groups"])) for j,idx in enumerate(y))
        args=([0.,0.],[[0.]*(s*n)]*2,[[0.]*sum(map(len,c["options"]))]*2,identity)
        r=k.call(*args,None,seed,False)
        assert r["x"]==k.call(*args,None,seed,True)["x"]
        assert r["logs"]==k.call(*args,r["x"],seed,False)["logs"]
        assert len(r["jac"])==3 and len(r["x"])==s*n
        print("binding",s,n,"log_pi",r["logs"][0],flush=True)


def run(lib,seed):
    smoke(lib,seed)
