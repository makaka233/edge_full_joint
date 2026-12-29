"""Development controls and timed open-stream runs. Launch via training.deployment."""
import argparse, hashlib, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from simulation.catalog192 import M, TABLE, BUS, AP, draw, key
from simulation.world192 import World, Prefix, OUT, STEP, HORIZON, SRC, load, revision

def write(path,value):
    with path.open('x',encoding='utf8') as f:
        json.dump(value,f,ensure_ascii=False,allow_nan=False,indent=2,
                  default=lambda a:a.tolist() if isinstance(a,np.ndarray) else a.item())

def aggregate(rows):
    delay=np.asarray([r['delay'] for r in rows])
    return dict(cases=len(rows),requests=sum(r['requests'] for r in rows),
        delay=sum(r['total'] for r in rows)/sum(r['requests'] for r in rows),
        p10_median_p90=np.quantile(delay,[.1,.5,.9]),max=delay.max(),
        backlog_above_10k=sum(r['backlog']>10000 for r in rows),
        median_contested=np.median([r['contested'] for r in rows],axis=0),
        median_cross=np.median([r['cross'] for r in rows],axis=0),
        reps=np.mean([r['copies'] for r in rows]),mean_s=np.mean([r['wall_s'] for r in rows]))

def control(s,pins,mode,seed,cap):
    # Physically legal diagnostic policies only. No results are used as labels.
    n=s.n
    rng=np.random.default_rng(seed)
    a=np.zeros((M,n),np.uint8)
    speed=cap[:n]/cap[:n].mean()
    value=np.ones((M,n),float)
    if mode=='fast':value*=speed**3
    if mode=='work':value*=((TABLE[:,0,None]/s.work)*speed)**3
    if mode not in ('free','uniform','equal','fast','work'):raise ValueError(mode)
    count=np.zeros(M)
    with Prefix(s,pins) as f:
        prev=-1
        while True:
            m=f.choices(prev)
            values=(value/((1+count[:,None])**2 if mode in ('equal','fast','work') else 1.)).ravel()
            p=(values*m[:-1]).cumsum()
            if p[-1]==0:break
            u=rng.random()*(p[-1]+(1.0 if m[-1] and mode=='free' else 0.))
            if u>=p[-1]:break
            prev=int(np.searchsorted(p,u,side='right'))
            a.flat[prev]=1
            count[prev//n]+=1
    return a

def case(index,mode,folder,*,steps=1,neural=False,hold=False,rep=0,density=1.,sessions=False,mbps=0.,planned=False):
    t=time.perf_counter()
    s=draw('physics',index)
    from dataclasses import replace
    from training.management192 import config
    s=replace(s,sessions=sessions)
    if planned:
        from simulation.catalog192 import provision
        s=provision(s)
    net=np.random.default_rng(key('physics',index,'native-S')).normal(0.,.25,64) if neural else None
    name=f'{index:04d}_{mode}_{rep}'+('_S' if neural else '')
    with World(s,steps*STEP,neural=net,density=density,management=config(s,mbps)) as w:
        start=time.perf_counter();dt=0.;ct=0.;xs=[]
        for i in range(steps):
            t0=time.perf_counter()
            if mode in ('flat','joint','keep','compute'):
                from training.opportunity192 import physical_probe
                if i==0 or mode!='keep':
                    x=physical_probe(w,mode if i else 'flat',key('physics',index,('carry',i)))
            elif i==0 or not hold:
                x=control(s,w.pins,mode,key('physics',index,('control',rep,i)),w.caps[w.t])
            xs.append(x)
            t1=time.perf_counter();w.advance(x);dt+=time.perf_counter()-t1;ct+=t1-t0
        data=dict(index=index,mode=mode,steps=steps,neural=neural,tag=name,
                  nodes=s.n,links=s.edges//2,sources=int(s.sources.sum()),
                  copies=float(np.mean(np.sum(xs,axis=(1,2)))),init_s=start-t,
                  actor_s=ct,engine_s=dt,wall_s=time.perf_counter()-t,**w.summary())
        np.savez_compressed(folder/(name+'.npz'),x=xs,records=w.out,resources=w.resources_sum,
                            pairs=w.pairs_sum,hist=w.hist,by_ap=w.history,pulls=w.pulls,exposure=w.exposure)
        write(folder/(name+'.json'),data)
        return data

def equivalence(folder):
    s=draw('physics',710)
    windows=3*STEP
    tape=s.exogenous(windows)
    with World(s,windows,tape=tape) as a,World(s,windows,tape=tape) as b:
        x=control(s,a.pins,'uniform',128,tape[1][0])
        assert not b.history.any() and not b.previous.any() and not b.pins.any()
        a.advance(x,windows)
        assert not b.history.any() and not b.previous.any() and not b.pins.any()
        for _ in range(3):b.advance(x,STEP)
        for attr in ('hist','history','digest','residual','pins','previous'):
            np.testing.assert_array_equal(getattr(a,attr),getattr(b,attr))
        for attr in ('out','resources_sum','pairs_sum'):
            np.testing.assert_allclose(getattr(a,attr),getattr(b,attr),rtol=2e-10,atol=2e-8)
        arow=a.summary()
    s2=draw('physics',711)
    with World(s2,STEP) as other:
        assert not other.t and not any(x.any() for x in (other.previous,other.history,other.pins,other.residual))
        try:other.advance(np.zeros((M,s2.n),np.uint8))
        except ValueError:pass
        else:raise ArithmeticError('accepted illegal matrix')
    # Reproduce former bad key pair; the new event encoding must be injective.
    codes={req*M+i for req in range(123,145) for i in range(M)}
    assert len(codes)==22*M
    write(folder/'isolation.json',dict(reference=arow,passed=True,frames=windows))

def start(args):
    dll=load()
    folder=OUT/args.run
    if not args.run.isidentifier():raise ValueError('run name')
    folder.mkdir(parents=True,exist_ok=False)
    files=[*SRC.glob('*.hpp'),*SRC.glob('*.cpp'),*Path(__file__).parent.glob('*192.py'),SRC.parent/'catalog192.py',SRC.parent/'world192.py']
    write(folder/'run.json',dict(argv=sys.argv,revision=revision(),dll=Path(dll._name).name,
        hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files},time=time.time()))
    return folder

def main(argv=None):
    if argv and argv[0]=='speed':
        from training.speed192 import main as speed
        return speed(argv[1:])
    if argv and argv[0]=='crossed':
        from training.crossed192 import main as crossed
        return crossed(argv[1:])
    if argv and argv[0]=='census':
        from training.cold192 import main as census
        return census(argv[1:])
    if argv and argv[0]=='targeted':
        from training.targeted192 import main as test_cases
        return test_cases(argv[1:])
    if argv and argv[0]=='validate':
        from training.validate192 import main as val
        return val(argv[1:])
    if argv and argv[0]=='learn':
        from training.learn192 import main as learn
        return learn(argv[1:])
    p=argparse.ArgumentParser()
    p.add_argument('cmd',choices=['pilot','bench','intervene','swaps','opportunity','persistence','carry','coupled','factorial','activity','cold','branches','rescue'])
    p.add_argument('--run',required=True)
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--systems',type=int,default=8)
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--steps',type=int,default=1)
    p.add_argument('--density',type=float,default=1)
    p.add_argument('--sessions',action='store_true')
    p.add_argument('--planned',action='store_true')
    p.add_argument('--mbps',type=float,default=0.)
    p.add_argument('--mode',choices=['joint','flat','keep','compute'],default='joint')
    args=p.parse_args(argv)
    folder=start(args)
    then=time.perf_counter()
    if args.cmd=='rescue':
        from training.rescue192 import run
        for i in (800,802):run(i,folder,args.workers)
        write(folder/'summary.json',dict(wall_s=time.perf_counter()-then))
        return
    if args.cmd=='pilot':equivalence(folder)
    def one(i):
        if args.cmd=='branches':
            from training.branches192 import matched
            return matched(i,folder,args.planned)
        if args.cmd=='cold':
            from training.management192 import study
            return study(i,folder,args.steps)
        if args.cmd in ('coupled','factorial','activity'):
            from training import conditions192
            return getattr(conditions192,args.cmd)(i,folder)
        if args.cmd=='carry':
            return [case(i,args.mode,folder,steps=args.steps,sessions=args.sessions,mbps=args.mbps,planned=args.planned)]
        if args.cmd=='opportunity':
            from training.opportunity192 import opportunity
            return opportunity(i,folder)
        if args.cmd=='persistence':
            return [case(i,'work',folder,steps=args.steps)]
        if args.cmd in ('intervene','swaps'):
            from training.intervene192 import run
            s=draw('physics',i)
            x=control(s,np.zeros((M,s.n),np.uint8),'equal',key('physics',i,'intervene'),s.rates)
            run(i,x,args.steps*STEP,folder,swap_joint=args.cmd=='swaps')
            return []
        if args.cmd=='bench':
            rows=[case(i,'equal',folder,neural=v,steps=args.steps,density=args.density)
                  for v in ([True,False] if i%2 else [False,True])]
        else:
            rows=[case(i,m,folder,steps=args.steps,density=args.density)
                  for m in ['free','uniform','equal','fast','work']]
        if len({r['hash'] for r in rows})!=1:raise ArithmeticError('different external inputs')
        print(i,[(r['tag'],round(r['delay'],4),r['backlog']) for r in rows],flush=True)
        return rows
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows=sum(pool.map(one,range(args.start,args.start+args.systems)),[])
    seconds=time.perf_counter()-then
    if args.cmd=='branches':
        from training.branches192 import contrast
        contrast(folder)
    if args.cmd in ('coupled','factorial','activity'):
        from training.conditions192 import summarize
        summarize(folder,args.cmd)
    if args.cmd=='opportunity':
        from training.opportunity192 import report
        report(folder)
    stats={k:aggregate([r for r in rows if (r['mode'],r['neural'])==k])
           for k in sorted({(r['mode'],r['neural']) for r in rows})}
    summary={m+('_S' if b else ''):v for (m,b),v in stats.items()}
    write(folder/'summary.json',dict(wall_s=seconds,results=summary))
    print('complete',seconds,summary,flush=True)
