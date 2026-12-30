"""Reconstruction of the original R1 physical draws for matched diagnostics only."""
from collections import deque
from math import exp

from simulation.catalog195 import draw, MS, MIX


def generator(seed):
    def rand():
        nonlocal seed
        seed=(1664525*seed+1013904223)&0xffffffff
        return (seed+.5)/4294967296
    return rand


def replay(seed,n):
    s=draw(seed,n)
    random=generator(seed)
    def permutation(m):
        out=list(range(m))
        for i in range(m-1,0,-1):
            j=int(random()*(i+1))
            out[i],out[j]=out[j],out[i]
        return out
    s['ram']=[14 if j<3*n/8 else 28 if j<3*n/4 else 56 for j in permutation(n)]
    eff=[[exp(.4*(2*random()-1)) for _ in range(4)] for _ in range(n)]
    for i,(kind,ms,width) in enumerate(zip(''.join(MIX),sum(MS,[]),s['parallelism'])):
        a='GVMS'.index(kind)
        b=(a+1+i%3)%4
        h=[.5,.6,.7,.8][i//3%4]
        s['work'][i]=[ms*width/1000/(1/(h/v[a]+(1-h)/v[b])) for v in eff]
    sites=n//4
    ring=permutation(sites)
    rand=generator(seed+8999999)
    edges=set()
    def connect(i,j):
        if i!=j:
            edges.add((i,j))
            edges.add((j,i))
    for i in range(sites):
        connect(ring[i],ring[(i+1)%sites])
    while len(edges)<2*(12 if sites==6 else int(sites*2.5)):
        connect(int(rand()*sites),int(rand()*sites))
    ids={edge:2*n+k for k,edge in enumerate(sorted(edges))}
    hops=[]
    for a in range(sites):
        row={a:[]}
        pending=deque([a])
        while pending:
            i=pending.popleft()
            for j in range(sites):
                if (i,j) in ids and j not in row:
                    row[j]=row[i]+[ids[i,j]]
                    pending.append(j)
        hops.append(row)
    def switch(i):
        return i//4 if i<n else i-n
    for i,row in enumerate(s['paths']):
        for j in range(n+sites):
            if i!=j:
                row[j]=([i] if i<n else [])+hops[switch(i)][switch(j)]+([j+n] if j<n else [])
    return s
