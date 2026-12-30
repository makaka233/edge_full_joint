"""Exact maximal feasible supports and the simple control's regret envelope."""
import argparse
import numpy as np
from simulation.system197 import ROOT,catalogue
from training.run197 import save
from training.audit197 import read
from training.limits197 import lower

def maximal(mem,disk,ram,ssd):
    # At most 2^22, computed exactly by hierarchical vector additions.
    m=np.array([0.])
    d=m
    for x,y in zip(mem,disk):
        m=np.r_[m,m+x];d=np.r_[d,d+y]
    ok=(m<=ram)&(d<=ssd)
    top=ok.copy()
    for i in range(len(mem)):
        a=top.reshape((-1,2,1<<i))
        a[:,0]&=~ok.reshape(a.shape)[:,1]
    ids=np.nonzero(top)[0]
    selected=(ids[:,None]>>np.arange(len(mem)))&1
    always=np.nonzero(selected.min(axis=0))[0].tolist()
    conditional=np.nonzero(selected.ptp(axis=0) if hasattr(selected,'ptp') else np.ptp(selected,axis=0))[0].tolist()
    return dict(maximal=len(ids),feasible=int(ok.sum()),unconditional=always,conditional=conditional,
                maximum_size=int(selected.sum(1).max()),min_size=int(selected.sum(1).min()))

def support(c):
    return {n:maximal(c['mem'],c['disk'],n*4096-4096,n*37500*1e6/1048576-24576) for n in (4,8,16)}

def main(root):
    report=support(catalogue())
    print(report)
    save(root/'supports.json',report)
    d={};summ=np.zeros(4)
    for s in range(197100,197108):
        p=root/'spread'/f'{s}_simple.json'
        if not p.is_file():continue
        v=read(p)
        m=read(root/f'{s}.meta')
        ref=read(next(root.glob(f'{s}_*.json')))
        assert all(v[k]==ref[k] for k in ['N','up_hash','up','src_hash','counts'])
        assert v['complete']==v['N']
        raw=lower(m,v)
        gap=v['ms']-raw['ms']
        assert gap>=-1.e-6
        heavy=sum(x==16 for x in m['size'])
        assert report[4]['maximal']==report[8]['maximal']==1
        assert report[16]['conditional']==[7,11] and report[16]['maximal']==2
        d[s]=dict(n=v['N'],mean=v['ms'],ms_bound=raw['ms'],max_gain=gap,frac=gap/v['ms'],
                  high_nodes=heavy,systems_of_maximal_support=2**heavy-2,
                  max_boundary=v['max_boundary'],drain=v['drain'],delayed=v['delayed'])
        summ+=np.array([1,v['ms'],raw['ms'],gap])*v['N']
    if len(d)==8:
        agg=dict(n=int(summ[0]),mean_ms=summ[1]/summ[0],lower_ms=summ[2]/summ[0],
                 max_gain=summ[3]/summ[0],frac=summ[3]/summ[1])
        print(agg)
        save(root/'ceiling.json',dict(per_system=d,total=agg))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('version')
    main(ROOT/p.parse_args().version)
