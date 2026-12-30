"""Exploratory simple control, NOT a learned deployment or a label."""
from pathlib import Path
import json
import shutil
import numpy as np
from simulation.system197 import ROOT
from training.run197 import panel,save,filehash
from training.probe197 import write

def spread(meta,demand,available):
    c=meta['catalogue']
    mem=np.array(c['mem'])
    ssd=np.array(c['disk'])
    r=np.array(meta['ram_mib'])
    d=np.array(meta['disk_mib'])
    compatible=((mem[:,None]<=r)&(ssd[:,None]<=d))
    # In this catalogue only full scan and graph attributes conflict after
    # packing every other eligible replica. Solve for the lowest maximum
    # load of the two, using only aggregate pre-action counts and per-host
    # effective speeds. No geography, no congestion forecast or later input.
    x=compatible.astype(int)
    eligible=np.where(compatible[7]&compatible[11])[0]
    assert np.array_equal(compatible[7],compatible[11])
    assert np.all(mem[7]+mem[11]>r[eligible])
    x[[7,11]]=0
    w=np.array(meta['cpu'])
    lam=np.array(demand).sum(1)
    speed=np.array([np.minimum(51200/(1048576*384*4/1e6),available/w[7]),available/w[11]])
    # Identical core classes are interchangeable in this relaxation. Enumerate
    # the number of each type assigned to each heavy stage via subset DP.
    choices=np.arange(1,2**len(eligible)-1,dtype=np.int64)
    best=np.inf
    for start in range(0,len(choices),65536):
        m=(choices[start:start+65536,None]>>np.arange(len(eligible)))&1
        s1=(m*speed[0,eligible]).sum(1)
        s2=((1-m)*speed[1,eligible]).sum(1)
        z=np.maximum(lam[2]/s1,lam[3]/s2)
        i=np.argmin(z)
        if z[i]<best:best=float(z[i]);y=m[i].copy()
    x[7,eligible]=y
    x[11,eligible]=1-y
    assert (mem@x<=r).all() and (ssd@x<=d).all() and x.sum(1).min()>=1
    return x

def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('folder')
    opt=parser.parse_args()
    root=ROOT/opt.folder
    out=root/'spread';out.mkdir(exist_ok=False)
    shutil.copyfile(root/'engine',out/'engine')
    assert filehash(out/'engine')==filehash(root/'engine')
    jobs=[]
    for seed in range(197100,197108):
        p=root/f'{seed}.world'
        shutil.copyfile(p,out/p.name)
        m=json.loads(p.with_suffix('.meta').read_text())
        header=p.read_text().splitlines()
        begin=1+7+5+22+2+m['n']**2
        history=np.array([np.fromstring(line,sep=' ') for line in header[begin:begin+24]])
        d=history.reshape(24,8,-1).sum(0)/7200
        available=np.fromstring(header[begin+24],sep=' ')
        x=spread(m,d,available)
        write(out/f'{seed}_simple.matrix',[x,x])
        jobs.append((seed,'replay','simple'))
    panel(out,jobs,2)
    results={}
    for s,_,_ in jobs:
        row=json.loads((out/f'{s}_simple.json').read_text())
        assert row['N']==row['complete']
        results[s]={k:row[k] for k in ('N','ms','area','up_hash','src_hash','max_boundary','drain','p99','delayed','wall')}
    save(out/'summary.json',results)

if __name__=='__main__':main()
