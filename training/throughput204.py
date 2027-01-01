"""Independent optimizer build and paired timing of identical physical inputs.

Never loads a training checkpoint or replaces a DLL referenced by a run.
"""
import argparse
import ctypes
import json
from pathlib import Path
import os
import subprocess
import time
import numpy as np
from training import meter204 as meter


def sub(src,a,b):
    if src.count(a)!=1:
        raise ValueError(a)
    return src.replace(a,b)


def changes(code,wire):
    # Preserve every row, component and coordinate in its original order.
    # A span only borrows immutable path storage (no allocation per solve).
    wire = '#include <span>\n'+wire.replace('std::vector<std::vector<int>>','std::vector<std::span<const int>>')
    code = sub(code,'vector<vector<int>> rows;', 'vector<span<const int>> rows;')
    wire = sub(wire,'thread_local detail::Workspace a;', 'static thread_local detail::Workspace a;')
    wire = sub(wire,'    a.index.resize(caps.size(), -1);','    a.index.assign(caps.size(), -1);')
    wire = sub(wire,'if (t < 0 || t >= static_cast<int>(a.links.size()) || a.links[t].id != j)', 'if(t<0)')
    # The coordinate root repeatedly scans an indirect list. Pack it once,
    # preserving lane order and the original scalar order of the two sums.
    wire = '#include <immintrin.h>\n'+wire
    wire = sub(wire,'std::vector<double> w, upper,', 'std::vector<double> cw,cb,cu; std::vector<double> w, upper,')
    wire = sub(wire,'    a.w.resize(n);', '    a.cw.resize(n);a.cb.resize(n);a.cu.resize(n);a.w.resize(n);')
    wire = sub(wire,'    double free_load = 0;', '''    double free_load = 0;
    const bool pack=e.count>=4;
    double* cw=a.cw.data(); double* cb=a.cb.data(); double* cu=a.cu.data();
    int idx=0;''')
    wire = sub(wire,'        a.base[i] = b;', '''        a.base[i] = b;
        if(pack){cw[idx]=a.w[i]; cb[idx]=b; cu[idx++]=a.upper[i];}''')
    wire = sub(wire,'''            for (int k = e.begin; k < end; ++k) {
                const int i = a.incidence[k];
                const double t = 1 + a.base[i] * y * y;''','''            int k=e.begin;
            if(pack){
                auto Y=_mm256_set1_pd(y);
                for(int l=0;k+4<=end;k+=4,l+=4){
                    auto t=_mm256_fmadd_pd(Y,_mm256_mul_pd(Y,_mm256_loadu_pd(cb+l)),_mm256_set1_pd(1.));
                    auto z=_mm256_div_pd(_mm256_loadu_pd(cw+l),_mm256_sqrt_pd(t));
                    double zz[4],speed[4];
                    _mm256_storeu_pd(zz,z);
                    _mm256_storeu_pd(speed,_mm256_div_pd(z,t));
                    for(int j=0;j<4;++j){
                        if(zz[j]*y<cu[l+j]){load+=zz[j]*y;slope+=speed[j];}
                        else load+=cu[l+j];
                    }
                }
            }
            for (; k < end; ++k) {
                const int i = a.incidence[k];
                const double t = 1 + a.base[i] * y * y;''')
    # Zero old and new price implies exactly the same nonnegative path prices.
    wire = sub(wire,'    e.price = price;', '''    if(e.price==0 && price==0)return;
    e.price = price;''')
    # Entries of the Cholesky factor with no overlap do not contribute.
    wire = sub(wire,'            for (int k = 0; k < s; ++k) v -= h[r*m+k] * h[s*m+k];',
        '''            if(v==0 && first[r]>=s)continue;
            for (int k = std::max(first[r],first[s]); k < s; ++k) v -= h[r*m+k] * h[s*m+k];
            if(v!=0)first[r]=std::min(first[r],s);''')
    wire = sub(wire,'    a.h.assign(m*m, 0);','    int first[256]; std::fill_n(first,m,m); a.h.assign(m*m, 0);')
    # No cross-iteration cache.
    return code,wire


def build(label,profile=False):
    meter.frozen()
    dst=meter.ROOT/label
    dst.mkdir(exist_ok=False)
    code=(meter.ROOT/'meter.cpp').read_text()
    wire=Path('simulation/wire199.hpp').read_text()
    if profile:
        wire='#include <x86intrin.h>\nthread_local unsigned long long cnt[16];\n'+wire
        code+='\nAPI void counters(unsigned long long *p){memcpy(p,cnt,sizeof(cnt));memset(cnt,0,sizeof(cnt));}\n'
        for i,(a,b) in enumerate([('void run(double end,bool drain){','    }\n    void step('),
                    ('void solveWire(int changed=-1){','    }\n    void startFlow'),
                    ('void choose(int id){','        require(dest>=0'),
                    ('double gap=net199::solve(rows,demVec,capacity,rateVec);','                require(isfinite(gap)')]):
            code=sub(code,a,'auto clk=__rdtsc();'+a if i==3 else a+'auto clk=__rdtsc();')
            code=sub(code,b,'cnt[%d]+=__rdtsc()-clk;\n'%i+b)
        wire=sub(wire,'a.p.assign(n, 0);','cnt[4]++;cnt[5]+=n; a.p.assign(n, 0);')
        wire=sub(wire,'a.scale.assign(n, 1);','cnt[6]++;cnt[7]+=n;cnt[8]+=a.order.size();a.scale.assign(n, 1);')
        wire=sub(wire,'double load = 0, slope = 0;','cnt[9]+=e.count;double load = 0, slope = 0;')
        wire=sub(wire,'double gain = -alpha * linear;', 'cnt[10]++; double gain = -alpha * linear;')
    else:
        code,wire=changes(code,wire)
    (dst/'wire199.hpp').write_text(wire)
    (dst/'fast.cpp').write_text(code)
    cc=Path('runs/results/REBUILD199/compiler/ziglang/zig.exe')
    env=dict(os.environ,ZIG_GLOBAL_CACHE_DIR=str(Path('runs/results/REBUILD200/zig_cache').resolve()),
             ZIG_LOCAL_CACHE_DIR=str((meter.ROOT/'zig').resolve()))
    subprocess.run([str(cc),'c++','-std=c++20','-O3','-shared',
        str(dst/'fast.cpp'),'-o',str(dst/'fast.dll')],env=env,check=True)


def benchmark(label,profile=False,repeat=1):
    dst=meter.ROOT/label
    base=meter.LIB
    folder=meter.ROOT/'D4_s1/b000001'
    for it in range(repeat):
        for arm in ('2/30_0','1/30_0','2/30_1','3/30_0'):
            path=folder/(arm+'.npz')
            with np.load(path) as raw:
                w=meter.make(int(raw['seed']),1,'association')
                row=dict(arm=arm,it=it)
                for name in (['profile'] if profile else (['fast','ref'] if it%2==0 else ['ref','fast'])):
                    meter.LIB=base if name=='ref' else dst/'fast.dll'
                    clock=time.thread_time()
                    r,c,st,wall=meter.execute(w,raw['target'],int(raw['tape']),30)
                    row[name]=dict(wall=wall,cpu=time.thread_time()-clock)
                    if profile:
                        counts=np.zeros(16,np.uint64)
                        lib=ctypes.CDLL(str(meter.LIB.resolve()))
                        lib.counters(ctypes.c_void_p(counts.ctypes.data))
                        row['counts']=counts.tolist()
                    for k,arr in dict(r,transitions=c).items():
                        np.testing.assert_array_equal(arr,raw[k],err_msg=name+':'+k)
                    meter.LIB=base
                print(row,flush=True)
                with (dst/'cost.jsonl').open('a') as out:print(json.dumps(row),file=out)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('label')
    p.add_argument('--profile',action='store_true')
    p.add_argument('--repeat',type=int,default=1)
    opt=p.parse_args()
    build(opt.label,opt.profile)
    benchmark(opt.label,opt.profile,opt.repeat)
