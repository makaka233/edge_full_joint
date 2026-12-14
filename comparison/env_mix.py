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
