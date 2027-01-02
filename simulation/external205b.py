"""External workload ledger and dual bounds, not a new scoring arm."""
import subprocess,ctypes as ct,os,sys,json
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix
from simulation.replay205b import Engine,ROOT,observe,layout,save,revision

DLL=ROOT/'external205b.dll'
def build():
    cc=Path('runs/results/REBUILD199/compiler/ziglang/zig.exe')
    env=dict(os.environ,ZIG_GLOBAL_CACHE_DIR=str(Path('runs/results/REBUILD200/zig_cache').resolve()),
             ZIG_LOCAL_CACHE_DIR=str((ROOT/'zig').resolve()))
    subprocess.run([str(cc),'c++','-std=c++20','-O3','-shared',
                    'simulation/external205b.cpp','-o',str(DLL)],env=env,check=True)

def draw(w,seed):
    e=Engine(w,seed+500000,DLL)
    try:
        f=e.dll.external205
        f.argtypes=[ct.c_void_p]*4
        f.restype=ct.c_uint64
        a=np.zeros((48,len(w['inputs'])))
        data=np.zeros((48,len(w['r'])))
        stats=np.zeros((a.shape[1],24))
        digest=f(e.handle,a.ctypes.data,data.ctypes.data,stats.ctypes.data)
        assert digest and np.array_equal(a.sum(0),stats[:,0])
        return a,data,stats,[digest>>32,digest&0xffffffff]
    finally:e.close()

def lower(w,amount):
    # Any nonnegative prices certify a bound. Solve the sparse relaxation
    # for good prices and recompute the feasible dual directly.
    work=w['work']
    m,n=work.shape
    c=w['cpu'][:48]
    dt=np.full_like(c,300.)
    dt[-1]+=900.
    # price per host, payment per stage, penalty per host-time
    h=np.arange(m*n)
    k=np.arange(c.size)
    i=np.r_[h,h,m*n+k,m*n+k]
    j=np.r_[h%n,n+h//n,k%n,n+m+k]
    v=np.r_[-work.ravel(),np.ones(len(h)),c.ravel(),-np.ones(len(k))]
    A=csr_matrix((v,(i,j)),shape=(len(h)+len(k),n+m+len(k)))
    result=linprog(np.r_[np.zeros(n),-amount,dt.ravel()],A_ub=A,
            b_ub=np.r_[np.zeros(len(h)),np.ones(len(k))],method='highs')
    if result.success:beta=np.maximum(result.x[:n],0)
    else:beta=1/c.max(0)
    valid=amount@(work*beta).min(1)-(dt*np.maximum(c*beta-1,0)).sum()
    return valid,amount@(work/c.max(0)).min(1)

def run(panel,label):
    src=ROOT/panel
    dest=ROOT/label
    dest.mkdir()
    seeds=json.loads((src/'run.json').read_text())['config']['seeds']
    out=dict(sha=revision(),systems={})
    for s in seeds:
        with np.load(src/f'{s}_world.npz') as f:w=dict(f)
        a,d,stats,digest=draw(w,s)
        np.savez_compressed(dest/f'{s}.npz',arrivals=a,units=d,stats=stats,digest=digest)
        checked=[]
        for file in src.glob(f'{s}_*.npz'):
            if file.stem.endswith('world'):continue
            with np.load(file) as f:
                np.testing.assert_array_equal(f['meta'][-1,6:8],digest)
                np.testing.assert_array_equal(f['stats'][-1][:,[0,3,22,23]],stats[:,[0,3,22,23]])
                checked.append(file.stem)
        floor,peak=lower(w,d.sum(0))
        z=dict(Q=int(a.sum()),stable_ms=1000*(floor+stats[:,3].sum())/a.sum(),
               free_ms=1000*(peak+stats[:,3].sum())/a.sum(),verified=checked,bounds={})
        for arm in ['alternate','cut','cutbalance','balance','protect']:
            o=observe(w,0)
            x=layout(o,'whole' if arm=='protect' else arm,s*100,protect=arm=='protect')
            if x is None:continue
            path=src/f'{s}_{arm}.npz'
            if path.exists():
                with np.load(path) as f:np.testing.assert_array_equal(f['target'][0],x)
            cap=300*w['cpu'][:24]@(x/w['work']).T
            demand=d[:24].cumsum(0)
            delta=demand-cap.cumsum(0)
            frame,stage=np.unravel_index(delta[2::3].argmax(),delta[2::3].shape)
            need=delta[frame*3+2,stage]
            z['bounds'][arm]=dict(max_needed=max(0,int(np.floor(need/(1.5*1.3*1.15)))),
                stage=int(stage),end=900*(int(frame)+1),copies=int(x[stage].sum()),
                load=demand[-1,stage]/cap[:,stage].sum())
        out['systems'][s]=z
        print(s,z['Q'],round(z['stable_ms'],2),[v['max_needed'] for v in z['bounds'].values()])
    save(dest/'supply.json',out)

if __name__=='__main__':
    if sys.argv[1]=='build':build()
    else:run(*sys.argv[1:])
