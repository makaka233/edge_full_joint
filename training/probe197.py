"""Legal three-factor counterfactual on the first ten minutes, no learner."""
import argparse
import itertools
import json
import numpy as np
from simulation.system197 import ROOT,generate,FIRST
from training.run197 import save, panel, run, filehash

def first_action(p):
    return np.array(json.loads(p.read_text().splitlines()[0])["x"],dtype=int)

def write(p,mats):
    with p.open('x') as f:
        for x in mats:np.savetxt(f,x,fmt='%d')

def flip(meta,x,d):
    # Same count in every stage. Move one replica of each of the three
    # stages to the same ingress, from feasible source sites with low demand.
    # Rank by *pre-action* inter-stage MB/s. Never inspect achieved cost.
    c=meta["catalogue"]
    qty=x.sum(1)
    n=x.shape[1]
    host=np.array([meta["ram_mib"],meta["disk_mib"]])
    req=np.array([c["mem"],c["disk"]])
    order=sorted(range(6),key=lambda b: -sum(d[b])*sum(c["out"][3*b:3*b+2]))
    for b in order:
        idx=list(range(FIRST[b],FIRST[b+1]))
        for j in np.argsort(-np.array(d[b])):
            if x[idx,j].any() or np.any(host[:,j]<(req@x)[:,j]+req[:,idx].sum(1)):continue
            moves=[(i,int(min(np.where(x[i]>0)[0],key=lambda k:d[b][k])),int(j)) for i in idx]
            variants=[]
            for mask in range(8):
                y=x.copy()
                for k,(i,u,v) in enumerate(moves):
                    if (mask>>k)&1:y[i,u],y[i,v]=0,1
                assert (y.sum(1)==qty).all() and (req@y<=host).all()
                variants.append(y)
            return b,moves,variants
    return None

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('folder')
    parser.add_argument('--control',action='store_true')
    opt=parser.parse_args()
    src=ROOT/opt.folder
    law=json.loads((src/'197121.meta').read_text()).get('hardware_law','v3')
    if opt.control:
        path=src/'fabric'
        path.mkdir(exist_ok=False)
        import shutil
        shutil.copyfile(src/'engine',path/'engine')
        assert filehash(path/'engine')==filehash(src/'engine')
        m=generate(path/'197121.world',197121,2,wired=2.,hardware_law=law)
        x=first_action(src/'197121_joint.actions')
        write(path/'197121_double.matrix',[x])
        assert run(path,197121,"replay","double")
        d=json.loads((path/'197121_double.json').read_text())
        base=json.loads((src/'197121_joint.json').read_text())
        assert all(d[k]==base[k] for k in ('N','up_hash','up','src_hash','counts'))
        bad=x.copy();bad[0,:]=0
        write(path/'197121_invalid.matrix',[bad])
        assert not run(path,197121,'replay','invalid')
        assert 'infeasible' in (path/'197121_invalid.run').read_text()
        return
    path=src/'factor'
    path.mkdir(exist_ok=False)
    import shutil
    shutil.copyfile(src/'engine',path/'engine')
    assert filehash(path/'engine')==filehash(src/'engine')
    jobs=[];cases={}
    for seed in range(197100,197108):
        p=src/f'{seed}_price.actions'
        x=first_action(p)
        d=json.loads(p.read_text().splitlines()[0])["demand"]
        m=generate(path/f'{seed}.world',seed,2,hardware_law=law)
        action=flip(m,x,d)
        if action is None:
            cases[seed]=None
            continue
        b,moves,variants=action
        cases[seed]=dict(service=b,moves=moves)
        for mask,y in enumerate(variants):
            write(path/f'{seed}_m{mask}.matrix',[y])
            jobs.append((seed,'replay',f'm{mask}'))
    save(path/'pre.json',cases)
    panel(path,jobs,2)
    for s,val in cases.items():
        if val is None:continue
        v=[json.loads((path/f'{s}_m{k}.json').read_text()) for k in range(8)]
        assert len({(r['N'],r['src_hash'],r['up_hash']) for r in v})==1
        prior=json.loads((src/f'{s}_price.frames').read_text().splitlines()[1])
        assert prior["input_hash"]==v[0]["src_hash"]
        a=np.array([r['ms'] for r in v])
        val.update(ms=a.tolist(),delta3_ms=float(a@[-1,1,1,-1,1,-1,-1,1]),
                   joint_gain_ms=a[0]-a[7],all_three_singles_hurt=bool(np.all(a[[1,2,4]]>a[0])),
                   stable=all(r['max_boundary']<=10000 and r['drain']<=900 for r in v))
    save(path/'effects.json',cases)

if __name__=='__main__':
    main()
