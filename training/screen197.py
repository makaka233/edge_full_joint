"""Structural gate before any request simulation. Never select or redraw systems."""
import argparse
import itertools
import json
from collections import Counter
from math import comb
import numpy as np
from simulation.system197 import ROOT,generate,catalogue
from simulation.balance197 import ledger
from training.run197 import save

class Supports:
    """Exact multiplicity-enumeration of all 2^22 subsets, grouped by footprint."""
    def __init__(self,cat):
        pairs=list(zip(cat['mem'],cat['disk']))
        weights=list(dict.fromkeys(pairs))
        freq=Counter(pairs)
        self.groups=np.array([weights.index(w) for w in pairs])
        self.size=np.array([freq[w] for w in weights])
        self.req=np.array(weights)
        choices=np.indices(tuple(self.size+1),dtype=np.int16).reshape(len(weights),-1).T
        self.bits=choices
        self.mult=np.prod([np.array([comb(s,k) for k in range(s+1)])[choices[:,i]]
                           for i,s in enumerate(self.size)],axis=0)
        assert self.mult.sum()==2**22
        self.totals=choices@self.req
        self.step=np.cumprod(np.r_[1,self.size[:0:-1]+1])[::-1]
    def at(self,ram,disk):
        ok=(self.totals[:,0]<=ram)&(self.totals[:,1]<=disk)
        top=ok.copy()
        for i,s in enumerate(self.step):
            z=np.nonzero(top&(self.bits[:,i]<self.size[i]))[0]
            top[z[ok[z+s]]]=False
        f=self.bits[top]
        # Within any group all ways of choosing that many items are counted.
        present=(f.max(0)>0)[self.groups]
        forced=(f.min(0)==self.size)[self.groups]
        return dict(maximal=int(self.mult[top].sum()),feasible=int(self.mult[ok].sum()),
                    always=np.where(forced)[0].tolist(),choice=np.where(present&~forced)[0].tolist(),
                    can_place=np.where(present)[0].tolist())

def screen(folder,seeds,frames):
    root=ROOT/folder
    root.mkdir(parents=True,exist_ok=False)
    cat=catalogue()
    enum=Supports(cat)
    result={}
    for s in seeds:
        m=generate(root/f'{s}.world',s,frames)
        hosts=[enum.at(a,b) for a,b in zip(m['ram_mib'],m['disk_mib'])]
        union=set().union(*(h['can_place'] for h in hosts))
        optional=sorted(set().union(*(h['choice'] for h in hosts)))
        # A necessary veto, not evidence of large latency differences.
        flags=[]
        if len(union)!=22:flags.append('unplaceable')
        if len(optional)<3:flags.append('at most two contested stage identities')
        fluid=ledger(m) if len(union)==22 else None
        if fluid and fluid['fluid_peak_lower']>=1:flags.append('fluid overload even when relaxed')
        if fluid and fluid['lower_ms']>400:flags.append('latency floor exceeds requested range')
        if fluid and min(fluid['host_count'])==0:flags.append('whole chain comparator infeasible')
        result[s]=dict(hosts=hosts,choice=optional,flags=flags,supply=fluid,sha256=m['sha256'],
                       n=m['n'],types=len(set(m['size'])),combinations=len(set(zip(m['size'],m['ram_mib'],m['disk_mib'],m['nic_MBps']))))
        print(s,m["n"],len(optional),sum(x['maximal']>1 for x in hosts),flags,flush=True)
    counts=[a['maximal'] for row in result.values() for a in row['hosts']]
    totals=dict(systems=len(result),hosts=len(counts),unique_max=sum(k==1 for k in counts),
                pair=sum(k==2 for k in counts),larger=sum(k>2 for k in counts),
                rejected=sum(bool(row['flags']) for row in result.values()))
    save(root/'gate.json',dict(totals=totals,systems=result))
    print(totals)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder')
    p.add_argument('--start',type=int,default=197200)
    p.add_argument('--count',type=int,default=16)
    args=p.parse_args()
    screen(args.folder,range(args.start,args.start+args.count),48)
