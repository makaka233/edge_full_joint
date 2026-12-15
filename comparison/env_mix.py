"""ENV_DEMAND01. A bounded service mix, using the existing source clocks and native engine."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import subprocess

import numpy as np

from comparison.physical import H, RESULTS, build, validate
from comparison.env_acceptance import Trial, arrivals, bind, write
from simulation.demand_mix import BASE, GROUPS, TRANSFER, WORK, MixDemand, targets

SEEDS = (126511,126512,126513,126514)


def layouts():
    root = RESULTS/'ENV_IMPLEMENT01/run01'
    a = np.load(root/'initial.npz')['staged']
    b = np.load(root/'normal-126403-periodic.npz')['layouts'][14]
    for x in (a,b):
        validate(x,False)
    return dict(A=a,B=b)


def case(lib,x,seed,first,pilot):
    n = 1 if pilot else 4
    duration = 600 if pilot else n*H
    model = MixDemand(seed,first=first)
    digest = sha256()
    trial = {k:Trial(lib,'static',n,v) for k,v in x.items()}
    counts,peaks = [],[]
    offset = 0
    for start in range(0,duration,300):
        if start%H==0:
            if start:
                model.advance()
            counts.append(np.zeros(10,dtype='int64'))
        rows = model.read(start,start+300)
        counts[-1] += np.bincount(rows['svc'],minlength=10)
        digest.update(rows.tobytes())
        batch = arrivals(rows,offset)
        offset += len(batch)
        for arm in trial.values():
            if not arm.stopped:
                arm.step(batch,start+300)
        if (start+300)%H==0 or start+300==duration:
            peaks.append({k:int(a.stat()[0][1]) for k,a in trial.items()})
    if not pilot:
        model.advance()
    # Continue with real arrivals until the four scored cohorts settle.
    # Pilot only reports the observed 600 s prefix for quick engineering checks.
    while not pilot:
        pending = [a for a in trial.values() if not a.stopped and
                   any(v[0]!=v[1] for v in a.stat()[1])]
        if not pending:
            break
        end = model.clock+1
        rows = model.read(model.clock,end)
        batch = arrivals(rows,offset)
        offset += len(batch)
        for arm in pending:
            arm.step(batch,end)
        if end==model.period*H:
            model.advance()
    results = {}
    for label,a in trial.items():
        stats,classes,metrics,_ = a.stat()
        settled = not a.stopped and not pilot and np.all(classes[:,0]==classes[:,1])
        if not pilot and not a.stopped:
            np.testing.assert_array_equal(classes[:,0],np.sum(counts,axis=0))
        periods = []
        if settled:
            for p in range(n):
                num,done,latency = a.cohort(p)
                if num!=done or num!=sum(counts[p]):
                    raise AssertionError('cohort mismatch')
                periods.append(float(1000*latency/num))
        legs = []
        if settled:
            for start in (0,2):
                total = sum(a.cohort(j) for j in (start,start+1))
                legs.append(float(1000*total[2]/total[0]))
        results[label] = dict(settled=bool(settled),severe=a.stopped,physical_s=stats[0],
            peak=int(stats[2]),longest_over_s=stats[3],period_ms=periods,leg_ms=legs,
            mean_ms=float(1000*classes[:,2].sum()/classes[:,1].sum()) if settled else None,
            arrivals=int(classes[:,0].sum()),completed=int(classes[:,1].sum()),
            prefix_ms=float(1000*classes[:,2].sum()/classes[:,1].sum()) if pilot and not a.stopped else None,
            class_totals=classes.tolist(),choice_fraction=metrics[:,1].sum()/metrics[:,0].sum())
        lib.review_delete(a.handle)
    return dict(seed=seed,first=first,tape_sha256=digest.hexdigest(),counts=np.array(counts).tolist(),
                live_at_boundary=peaks,layouts=results)


def run(out,mode):
    revision = subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    pilot = mode=='pilot'
    x = layouts()
    lib,meta = build(out,acceptance=True)
    bind(lib)
    np.savez_compressed(out/'layouts.npz',**x)
    cases = [(126510,s) for s in (1,-1)] if pilot else [(j,1 if j%2 else -1) for j in SEEDS]
    write(out/'manifest.json',dict(sha=revision,mode=mode,cases=cases,transfer=TRANSFER,
          groups=GROUPS,base=BASE.tolist(),work=WORK.tolist(),rates=[targets(s).tolist() for s in (1,-1)],
          layout_sha256={k:sha256(m.tobytes()).hexdigest() for k,m in x.items()},**meta))
    with ThreadPoolExecutor(max_workers=len(cases)) as pool:
        tasks = [pool.submit(case,lib,x,j,s,pilot) for j,s in cases]
        records = [t.result() for t in tasks]
    write(out/'results.json',dict(sha=revision,mode=mode,cases=records))
    for row in records:
        print(row['seed'],row['first'],[(k,v['severe'],v['peak'],v['leg_ms'],v['prefix_ms'])
              for k,v in row['layouts'].items()],flush=True)


def storage_audit():
    """D15 static resource bounds; eligibility is not simultaneous throughput."""
    import json
    from comparison.physical import E,S,NODE,STAGE
    baseline='2a2213cd976fb144a91b78015b4cf1872de88e86'
    old=json.loads(subprocess.check_output(['git','show',baseline+':configs/environment.yaml']))
    assert all(E[k]==v for k,v in old.items() if k!='ram_node')
    cpu=np.asarray(E['cpu']);ram=NODE[:,0]
    high=[];regions=[]
    for region in range(4):
        ids=list(range(8*region,8*region+8))
        chosen=sorted(ids,key=lambda j:(-cpu[j],j))[:4]
        high.extend(chosen)
        assert all(ram[j]==(168 if j in chosen else 32) for j in ids)
        regions.append(dict(region=region,high_nodes=sorted(chosen),ram=float(ram[ids].sum()),
                            high_cpu=float(cpu[chosen].sum()),low_cpu=float(cpu[ids].sum()-cpu[chosen].sum())))
    chains=np.array([STAGE[c].sum(0) for c in S['services']])
    eligible=(NODE[None]>=chains[:,None]-1e-9).all(2)
    old_node=np.column_stack((old['ram_node'],old['ssd_node']))
    old_eligible=(old_node[None]>=chains[:,None]-1e-9).all(2)
    assert ram.sum()==3200 and STAGE[:,0].max()<=32 and chains[:,0].min()>32
    assert np.all(eligible.sum(1)<=16)
    rows=[]
    for service,mask in enumerate(eligible):
        rows.append(dict(service=service,ram=float(chains[service,0]),ssd=float(chains[service,1]),
            nodes=np.flatnonzero(mask).tolist(),count=int(mask.sum()),cpu_upper=float(cpu[mask].sum()),
            per_region=[int(mask[8*j:8*j+8].sum()) for j in range(4)],
            old_count=int(old_eligible[service].sum()),old_cpu_upper=float(cpu[old_eligible[service]].sum())))
    union=eligible.any(0)
    assert not union[ram==32].any()
    return dict(baseline_sha=baseline,ram_total=float(ram.sum()),regions=regions,services=rows,
        whole_union_nodes=np.flatnonzero(union).tolist(),whole_union_cpu=float(cpu[union].sum()),
        all_cpu=float(cpu.sum()),small_node_cpu=float(cpu[ram==32].sum()),
        old_ram=old['ram_node'],new_ram=E['ram_node'],ssd_unchanged=True,
        stage_individually_eligible_nodes=((NODE[None]>=STAGE[:,None]-1e-9).all(2).sum(1)).tolist(),
        interpretation='Individual and union capacity upper bounds, not additive service guarantees.')


def storage_layouts(lib,mix=False):
    """Offline environment witnesses only; same starts and proposal budget."""
    from comparison.physical import PLAN,initial,rate_forecast
    from comparison.env_acceptance import plan
    starts=[initial(j) for j in (41,42,43)]
    layouts={};scores={};digests={}
    modes=[('production',False,1),('metering',False,-1)] if mix else [('whole',True,None),('staged',False,None)]
    for label,whole,direction in modes:
        nominal=targets(direction) if direction else rate_forecast([np.ones(10)])[3:13]
        rates=rate_forecast([nominal]);rng=np.random.default_rng(126300)
        pilot=np.empty(1200,PLAN)
        pilot['src']=rng.integers(32,size=len(pilot))
        pilot['svc']=rng.choice(10,len(pilot),p=nominal/nominal.sum())
        pilot['t']=rng.exponential(1/nominal.sum(),len(pilot)).cumsum()
        options=[plan(lib,x,pilot,rates,310+i,whole,4500) for i,x in enumerate(starts)]
        scores[label]=[float(z[0]) for z in options]
        layouts[label]=min(options,key=lambda z:z[0])[1]
        digests[label]=sha256(pilot.tobytes()).hexdigest()
    return layouts,dict(scores=scores,planning_sha256=digests,
                        planning_seed=126300,starts=[41,42,43],steps_per_start=4500)


def storage_case(lib,layouts,seed,first,out):
    import ctypes as C
    import os
    import time
    import torch
    from simulation.reward import holding_cost,system_reward
    from comparison.physical import E
    started=time.monotonic();model=MixDemand(seed,first=first);digest=sha256()
    trial={k:Trial(lib,k,4,x) for k,x in layouts.items()}
    counts=np.zeros((4,10),dtype=np.int64);offset=0;boundaries=[];status='running'
    for a in trial.values():lib.review_continuous(a.handle)
    try:
        while True:
            now=model.clock
            if now>=4*H and all(all(a.cohort(p)[0]==a.cohort(p)[1] for p in range(4)) for a in trial.values()):
                status='settled';break
            if now>=5*H or time.monotonic()-started>=900:
                status='paused_budget';break
            if now and now==model.period*H:model.advance()
            end=min(now+30,(model.period)*H)
            rows=model.read(now,end);digest.update(rows.tobytes())
            if now<4*H:counts[int(now//H)]+=np.bincount(rows['svc'],minlength=10)
            batch=arrivals(rows,offset);offset+=len(batch)
            for a in trial.values():
                a.step(batch,end)
                if a.stopped:raise RuntimeError('D15 continuous validation stopped on backlog')
            if end%300==0:
                stats={k:a.stat()[0] for k,a in trial.items()}
                write(out/f'live-{seed}.json',dict(time_s=end,wall_seconds=time.monotonic()-started,
                    pending={k:int(v[1]) for k,v in stats.items()}))
            if end%H==0:
                boundaries.append(dict(time_s=end,arms={k:a.boundary() for k,a in trial.items()}))
                print('D15',seed,end,{k:v['outstanding'] for k,v in boundaries[-1]['arms'].items()},flush=True)
        records={};small=np.array(E['ram_node'])==32
        for label,a in trial.items():
            stat,classes,_,busy=a.stat()
            cohorts=np.array([a.cohort(p) if p*H<model.clock else np.zeros(3) for p in range(4)])
            settled=model.clock>=4*H and np.array_equal(cohorts[:,0],cohorts[:,1])
            np.testing.assert_array_equal(classes[:,0],counts.sum(0))
            np.testing.assert_array_equal(cohorts[:,0],counts.sum(1))
            np.testing.assert_allclose(cohorts[:,2].sum(),classes[:,2].sum(),rtol=1e-10)
            periods=[]
            if settled:
                for p,row in enumerate(cohorts):
                    mean=row[2]/row[0]
                    periods.append(dict(period=p,arrivals=int(row[0]),mean_ms=float(mean*1000),
                        reward=float(system_reward(mean,holding_cost(layouts[label])))))
            path=out/f'final-{seed}-{label}.chk'
            if lib.review_save_training(a.handle,os.fsencode(path)):raise OSError('D15 physical checkpoint')
            records[label]=dict(settled=bool(settled),physical_s=float(stat[0]),pending=int(stat[1]),
                peak=int(stat[2]),overload_seconds=float(stat[3]),capacity_error=float(stat[4]),
                time_error=float(stat[5]),work_error=float(stat[8]),cohorts=cohorts.tolist(),
                periods=periods,mean_ms=float(1000*cohorts[:,2].sum()/cohorts[:,0].sum()) if settled else None,
                original_return=sum(p['reward'] for p in periods) if settled else None,
                cpu_work=(busy[:32]*np.asarray(E['cpu'])).tolist(),
                small_cpu_work=float((busy[:32]*np.asarray(E['cpu']))[small].sum()),
                checkpoint=str(path),checkpoint_sha256=sha256(path.read_bytes()).hexdigest(),
                monitor_sha256=sha256(path.with_suffix('.chk.monitor').read_bytes()).hexdigest())
        source_path=out/f'source-{seed}.pt'
        torch.save(dict(source=model,offset=offset,counts=counts,boundaries=boundaries,layouts=layouts),source_path)
        result=dict(seed=seed,first=first,status=status,time_s=model.clock,wall_seconds=time.monotonic()-started,
            tape_sha256=digest.hexdigest(),counts=counts.tolist(),boundaries=boundaries,arms=records,
            source_sha256=sha256(source_path.read_bytes()).hexdigest())
        write(out/f'result-{seed}.json',result)
        return result
    finally:
        for a in trial.values():lib.review_delete(a.handle)


def storage_run(out,mode):
    import ctypes as C
    from comparison.physical import E,S
    from simulation.reward import holding_cost
    audit=storage_audit();write(out/'storage.json',audit)
    sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    if mode=='audit':
        write(out/'manifest.json',dict(sha=sha,mode=mode,environment=E,services=S))
        return audit
    lib,meta=build(out,acceptance=True);bind(lib)
    lib.review_continuous.argtypes=[C.c_void_p];lib.review_continuous.restype=None
    lib.review_save_training.argtypes=[C.c_void_p,C.c_char_p];lib.review_save_training.restype=C.c_int
    layouts,planning=storage_layouts(lib,mix=mode=='mix')
    for label,x in layouts.items():validate(x,label=='whole')
    np.savez_compressed(out/'layouts.npz',**layouts)
    pair=[(127503,1),(127504,-1)] if mode=='mix' else [(127501,1),(127502,-1)]
    write(out/'manifest.json',dict(sha=sha,mode=mode,environment=E,services=S,planning=planning,
        cases=[dict(seed=seed,first=first) for seed,first in pair],
        layouts={k:dict(copies=int(x.sum()),holding=float(holding_cost(x)),
                 hosts=np.flatnonzero(x.any(0)).tolist(),sha256=sha256(x.tobytes()).hexdigest()) for k,x in layouts.items()},**meta))
    with ThreadPoolExecutor(max_workers=2) as pool:
        tasks=[pool.submit(storage_case,lib,layouts,seed,first,out) for seed,first in pair]
        cases=[t.result() for t in tasks]
    write(out/'results.json',dict(sha=sha,cases=cases))
    return cases


def storage_verify(out,folder):
    """Read saved native state and independently regenerate a different read partition."""
    import ctypes as C
    import json
    import os
    from comparison.d09 import connect_continuous
    from simulation.reward import holding_cost,system_reward
    manifest=json.loads((folder/'manifest.json').read_bytes())
    data=json.loads((folder/'results.json').read_bytes())
    library=folder/('physical.dll' if os.name=='nt' else 'physical.so')
    assert sha256(library.read_bytes()).hexdigest()==manifest['dll_sha256']
    from comparison.physical import E,S
    assert manifest['environment']==E and manifest['services']==S
    lib=connect_continuous(C.CDLL(str(library.resolve())));bind(lib)
    layouts=dict(np.load(folder/'layouts.npz'))
    for label,x in layouts.items():
        validate(x,label=='whole')
        assert sha256(x.tobytes()).hexdigest()==manifest['layouts'][label]['sha256']
    checked=[]
    for case in data['cases']:
        assert sha256((folder/f"source-{case['seed']}.pt").read_bytes()).hexdigest()==case['source_sha256']
        model=MixDemand(case['seed'],first=case['first']);digest=sha256();counts=np.zeros((4,10),dtype='int64')
        while model.clock<case['time_s']:
            if model.clock and model.clock==model.period*H:model.advance()
            begin=model.clock;end=min(begin+600,model.period*H,case['time_s'])
            rows=model.read(begin,end);digest.update(rows.tobytes())
            if begin<4*H:counts[int(begin//H)]+=np.bincount(rows['svc'],minlength=10)
        assert digest.hexdigest()==case['tape_sha256']
        np.testing.assert_array_equal(counts,case['counts'])
        for label,row in case['arms'].items():
            path=folder/f"final-{case['seed']}-{label}.chk"
            assert sha256(path.read_bytes()).hexdigest()==row['checkpoint_sha256']
            assert sha256(path.with_suffix('.chk.monitor').read_bytes()).hexdigest()==row['monitor_sha256']
            handle=lib.review_restore_training(os.fsencode(path))
            if not handle:raise OSError('D15 saved native state could not be loaded')
            try:
                cohorts=np.zeros((4,3))
                for p in range(4):
                    if p*H<case['time_s'] and lib.review_period(handle,p,cohorts[p].ctypes.data):raise ArithmeticError('Missing cohort')
                np.testing.assert_array_equal(cohorts,row['cohorts'])
                raw=[np.empty(shape) for shape in (9,(10,7),(28,14),168)]
                lib.review_report(handle,*(v.ctypes.data for v in raw))
                stat=raw[0]
                assert stat[0]==case['time_s'] and stat[1]==row['pending']
                assert stat[4]<=1e-8 and stat[5]<=1e-7 and stat[8]<=1e-6
                settled=case['time_s']>=4*H and np.array_equal(cohorts[:,0],cohorts[:,1])
                assert settled==row['settled']
                if settled:
                    mean=1000*cohorts[:,2].sum()/cohorts[:,0].sum()
                    reward=sum(system_reward(r[2]/r[0],holding_cost(layouts[label])) for r in cohorts)
                    np.testing.assert_allclose([mean,reward],[row['mean_ms'],row['original_return']],rtol=1e-12)
                np.testing.assert_allclose(raw[3][:32]*np.array(E['cpu']),row['cpu_work'],rtol=1e-12)
                checked.append(dict(seed=case['seed'],arm=label,settled=bool(settled),
                    arrivals=int(cohorts[:,0].sum()),capacity_error=float(stat[4]),time_error=float(stat[5]),work_error=float(stat[8])))
            finally:lib.review_delete(handle)
    report=dict(status='PASS',analysis_sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                execution_sha=manifest['sha'],source=str(folder),verified=checked,
                arrival_partition_seconds=600,original_partition_seconds=30)
    write(out/'verification.json',report)
    print(json.dumps(report),flush=True)
    return report
