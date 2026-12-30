"""R1 diagnostic controls. No learned parameters. All choices use pre-arrival information."""
import numpy as np
from simulation.catalog195 import MS
from training.controls195 import _copies, placement


def control(s, family, rank=False, *, flat=False):
    """Policies differ only in the indicated scoring or stopping rule.

    old = 195. extend removes its marginal stopping condition.
    piece lets 195 use residual capacity for R1 groups. R1 bases use the
    original R1 chain score instead of 195 and keep the same residual rule.
    """
    mode = 'flat' if flat else ('rank' if rank else 'pair')
    if family in ('old','extend'):
        return placement(s,mode,exhaust=family=='extend')
    if family not in ('piece','base','r1','joint','open'):
        raise ValueError(family)
    n=s['nodes']
    chains=s['chains']
    ram,ssd=s['ram'].copy(),s['ssd'].copy()
    mem,storage,cap=s['memory'],s['storage'],s['capacity']
    par,data=s['parallelism'],s['incoming']
    business=[b for b,c in enumerate(chains) for _ in c]
    rates=[sum(s['rates'])/8]*8 if flat else s['rates']
    nominal=[v*p/1000 for v,p in zip(sum(MS,[]),par)]
    w=s['work']
    if rank or flat:
        r=[sum(row)/n for row in w]
        c=[sum(col)/sum(r) for col in zip(*w)]
        w=[[v*u for u in c] for v in r]
    x=[[] for _ in range(22)]

    def add(group,hosts):
        for i,j in zip(group,hosts):
            ram[j]-=mem[i]
            ssd[j]-=storage[i]
            x[i].append(j)

    def load():
        h=[0.]*n
        for i,hosts in enumerate(x):
            for j in hosts:
                h[j]+=w[i][j]*rates[business[i]]/len(hosts)
        return h

    def array():
        out=np.zeros((22,n),np.uint8)
        for i,lst in enumerate(x):
            out[i,lst]=1
        return out

    # Both score rules can reach the same two continuation mechanisms.
    if family=='piece':
        init=placement(s,mode,exhaust=True)
        for i,j in zip(*np.nonzero(init)):
            add([int(i)],[int(j)])
    else:
        options=[]
        for b,c in enumerate(chains):
            group_mode='free' if family=='joint' else 'pair'
            for hosts in _copies(np.asarray(c),n,np.asarray(data),group_mode).tolist():
                used={}
                transit=0.
                for k,(i,j) in enumerate(zip(c,hosts)):
                    a=used.setdefault(j,[0,0,0.])
                    a[0]+=mem[i]
                    a[1]+=storage[i]
                    a[2]+=1000*w[i][j]/min(par[i],cap[j])
                    if k and j!=hosts[k-1]:
                        transit+=data[i]*8000/10000+.1
                options.append((b,c,hosts,used,transit))
        size=[sum(mem[i] for i in c) for c in chains]
        offered=[rates[b]*sum(nominal[i] for i in c) for b,c in enumerate(chains)]
        duration=[sum(nominal[i]*1000/par[i] for i in c) for c in chains]
        while True:
            h=load()
            high=-1
            for b,c,hosts,used,score in options:
                if any(ram[j]<v[0] or ssd[j]<v[1] for j,v in used.items()):
                    continue
                if any(j in x[i] for i,j in zip(c,hosts)):
                    continue
                for j,v in used.items():
                    score+=v[2]*(1+h[j]/cap[j])**2
                count=len(x[c[0]])
                gain=(offered[b]/count*duration[b]/score if count
                      else 1e6*size[b]+duration[b]/score)
                if gain>high:
                    high=gain
                    chosen=c,hosts
            if high<0:
                break
            add(*chosen)
    if family=='base':
        return array()

    pieces=[]
    for c in chains:
        if family in ('joint','open'):
            pieces.extend([[i] for i in c])
        elif len(c)==2:
            pieces.append(c)
        else:
            k=min(range(1,len(c)),key=lambda j:data[c[j]])
            pieces.extend([c[:k],c[k:]])
    if family in ('joint','open'):
        for c in chains:
            pieces.extend([c,c[:2],c[1:]] if len(c)==3 else [c])
    while True:
        h=load()
        high=-1
        for g in pieces:
            b=business[g[0]]
            c=chains[b]
            memory=sum(mem[i] for i in g)
            space=sum(storage[i] for i in g)
            for j in range(n):
                if ram[j]<memory or ssd[j]<space or any(j in x[i] for i in g):
                    continue
                score=0.
                for i in g:
                    benefit=0
                    if i>c[0] and (j in x[i-1] or i-1 in g):
                        benefit+=data[i]
                    if i<c[-1] and (j in x[i+1] or i+1 in g):
                        benefit+=data[i+1]
                    k=len(x[i])
                    score+=(nominal[i]*(nominal[i]/w[i][j])**4+.04*benefit)*rates[b]/(k*(k+1))
                score=score/(1+(h[j]/cap[j])**2)/(memory+space/15)**.6
                if score>high:
                    high=score
                    chosen=g,[j]*len(g)
        if high<0:
            break
        add(*chosen)
    return array()
