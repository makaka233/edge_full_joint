"""Independent retrospective checks. No run data are fed back to the policies."""
import ctypes as C
from hashlib import sha256
import json
import os
import subprocess

import numpy as np

from comparison.env_acceptance import ARMS, SEEDS, Trial, bind, totals, write
from comparison.env_demand_check import capacity, matched, witness_layouts
from comparison.physical import ARR, build, E, H, S, validate
from simulation.demand import EvolvingDemand
from simulation.reward import holding_cost, switch_cost, system_reward


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def reset_check(lib,layout):
    # 2,500 slow uplinks share AP 0. One independent request briefly raises
    # the count to 2,501. Only the next crossing at 5 s should stop the run.
    trial = Trial(bind(lib),'static',1,layout)
    try:
        a = np.zeros(2501,ARR)
        a['t'] = .125
        a['id'] = np.arange(len(a))
        a['svc'][:2500] = 9
        a['src'][-1] = 1
        trial.step(a,4.)
        s = trial.stat()[0]
        require(s[1]==2500 and s[2]==2501 and 0<s[3]<4,'guard did not reset')
        b = np.zeros(1,ARR)
        b['id'],b['t'],b['svc'] = 2501,5.,9
        trial.step(b,34.999)
        require(not trial.stopped,'disjoint overload intervals combined')
        trial.step(b[:0],40.)
        require(trial.stopped and trial.stat()[0][0]==35.,'guard restart')
        return dict(first_over_s=float(s[3]),reset_live=int(s[1]),next_crossing_s=5.,stop_s=35.)
    finally:
        lib.review_delete(trial.handle)


def restore(lib,path,record,x):
    """Restore the halted physics without processing any remaining input."""
    v = C.c_void_p
    for name,ret,args in [
            ('fast_restore_state',C.c_int,[v,C.c_char_p]),('fast_now',C.c_double,[v]),
            ('fast_active',C.c_int,[v]),('fast_read_layout',None,[v,v]),
            ('fast_snapshot_state',C.c_int,[v,v,v,v])]:
        fn = getattr(lib,name)
        fn.restype,fn.argtypes = ret,args
    e = lib.fast_create(0)
    try:
        require(lib.fast_restore_state(e,os.fsencode(path))==0,'checkpoint unreadable')
        require(lib.fast_now(e)==record['physical_s'] and
                lib.fast_active(e)==record['total_live'],'checkpoint clock or count')
        mask = np.empty_like(x)
        lib.fast_read_layout(e,mask.ctypes.data)
        np.testing.assert_array_equal(mask,x)
        cpu,flight,wire = np.empty(x.shape),np.empty(x.shape),np.empty(104)
        require(lib.fast_snapshot_state(e,cpu.ctypes.data,flight.ctypes.data,wire.ctypes.data)==0,
                'read queues')
    finally:
        lib.fast_destroy(e)
    u = cpu.sum(0)/E['cpu']
    w = wire/E['directed_bandwidth_mbps']
    k = int(cpu.sum(1).argmax())
    return dict(peak_cpu_node=int(u.argmax()),peak_cpu_seconds=float(u.max()),
                peak_link=int(w.argmax()),peak_wired_seconds=float(w.max()),
                queued_cu_by_stage=cpu.sum(1).tolist(),inflight_cu_by_stage=flight.sum(1).tolist(),
                largest_cpu_queue_stage=k,hosts=np.flatnonzero(x[k]).tolist(),
                stage_queued_cu=float(cpu[k].sum()),sha256=sha256(path.read_bytes()).hexdigest())


def verify_stream(profile,seed,logs,records,probe):
    """Regenerate arrivals and verify both common blocks and actually consumed prefixes."""
    demand = EvolvingDemand(seed,profile=profile)
    counts = np.zeros(10,dtype=np.int64)
    windows = {}
    replay = {}
    for p,line in enumerate(logs):
        stream = line['source']
        last = stream['through_s']
        check = sha256()
        offered = 0
        for t in range(p*H,last,300):
            a = demand.read(t,t+300)
            if profile=='normal' and seed==126403:
                if p+1 in (15,24):
                    replay.setdefault(p+1,[]).append(a)
                if p in replay and t==p*H:
                    probe(p,replay.pop(p),a)
            check.update(a.tobytes())
            offered += len(a)
            for arm,r in records.items():
                end = r['physical_s']
                if r['status']=='severe' and t<=end<=t+300:
                    used = a['t'].searchsorted(end)
                    np.testing.assert_array_equal(counts+np.bincount(a['svc'][:used],minlength=10),
                        [c['arrivals'] for c in r['classes']])
            counts += np.bincount(a['svc'],minlength=10)
            for arm,r in records.items():
                if r['status']!='severe':
                    continue
                end = r['physical_s']
                lo = max((len(r['periods'])-1)*H,end-120.)
                if t<end and lo<t+300:
                    left,right = a['t'].searchsorted([lo,end])
                    windows.setdefault(arm,np.zeros((32,10),dtype=np.int64))
                    part = a[left:right]
                    windows[arm] += np.bincount(10*part['src']+part['svc'],minlength=320).reshape(32,10)
        require(stream['period']==p+1 and offered==stream['offered']
                and check.hexdigest()==stream['offered_sha256'],'external tape mismatch')
        if last==(p+1)*H:
            demand.advance()
        else:
            require(p==len(logs)-1,'short nonterminal period')
    for arm,r in records.items():
        if r['status']=='settled':
            np.testing.assert_array_equal(counts,[c['arrivals'] for c in r['classes']])
        else:
            require(arm in windows,'missing stop window')
    return windows


def last_window(r,x,counts):
    # An offered-load diagnostic only. This is not a steady-state stability test.
    # Jobs may still be upstream and can be dispatched again under a later layout.
    duration = min(120.,r['physical_s']-(len(r['periods'])-1)*H)
    demand = np.zeros(28)
    for s,chain in enumerate(S['services']):
        demand[chain] = np.array(S['work'])[chain]*counts[s]/duration
    cpu = np.array(E['cpu'])
    def constrained(hosts):
        ids = np.flatnonzero(hosts)
        stages = np.flatnonzero(~x[:,~hosts].any(1))
        return dict(hosts=ids.tolist(),restricted_stages=stages.tolist(),
                    required_cu_s=float(demand[stages].sum()),capacity_cu_s=float(cpu[ids].sum()),
                    ratio=float(demand[stages].sum()/cpu[ids].sum()))
    peak = max((constrained(row.astype(bool)) for row in x),key=lambda z:z['ratio'])
    return dict(seconds=duration,arrivals=counts.tolist(),whole_network_cpu_ratio=float(demand.sum()/cpu.sum()),
                highest_restricted_ratio=peak)


def branch(lib,folder,r,initial,window):
    key,arm = r['case'],r['arm']
    name = key+'-'+arm
    periods = r['periods']
    good = r['status']=='settled'
    data = np.load(folder/(name+'.npz'))
    layouts = data['layouts']
    require(len(periods)==len(layouts) and 0<len(periods)<=168,'inconsistent horizon')
    np.testing.assert_array_equal(layouts[0],initial['whole' if arm=='whole' else 'staged'])
    for p,(period,x) in enumerate(zip(periods,layouts)):
        validate(x,arm=='whole')
        change = p>0 and not np.array_equal(x,layouts[p-1])
        require(not change or arm=='adaptive' or (arm=='periodic' and p%12==0),'unplanned move')
        fee = switch_cost(layouts[p-1].astype(bool),x.astype(bool)) if change else 0.
        require(period['changed']==change and period['switch']==fee and period['holding']==holding_cost(x),
                'deployment charge mismatch')
        if period['arrivals']!=period['completed']:
            require(period['mean_ms'] is None and period['reward'] is None,'unsettled reward')
        else:
            reward = system_reward(period['mean_ms']/1000,period['holding'],fee)
            require(abs(period['reward']-reward)<1e-9,'settled reward mismatch')
    for s,row in enumerate(data['class_totals']):
        require(totals(row,data[f'hist{s}'])==r['classes'][s],'class settlement')
    sums = r['overall']
    z = r['stage_summary']
    require(z['internal']==z['both']+z['forced_local']+z['forced_remote'],'choice partition')
    require(z['same']>=z['forced_local'] and z['internal']-z['same']>=z['forced_remote'],'host counts')
    if good:
        require(len(periods)==168 and sums['outstanding']==0 and r['longest_over_s']<30,
                'invalid completion')
        require(abs(r['reward']-sum(j['reward'] for j in periods))<1e-8,'return mismatch')
        require(z['decisions']==sum(c['arrivals']*len(chain)
                for c,chain in zip(r['classes'],S['services'])),'missing stage decisions')
        worst = max(periods,key=lambda a:a['mean_ms'])
        extra = dict(worst_period=worst['period'],worst_ms=worst['mean_ms'])
    else:
        require(r['status']=='severe' and r['total_live']>2500 and abs(r['longest_over_s']-30)<1e-6,
                'stop criterion')
        require(sums['mean_ms'] is None and r['reward'] is None,'unsettled overall')
        extra = dict(snapshot=restore(lib,folder/(name+'.chk'),r,layouts[-1]),
                     window=last_window(r,layouts[-1],window.sum(0)))
    data.close()
    return dict(case=key,arm=arm,status=r['status'],periods=len(periods),seconds=r['physical_s'],
        peak=r['peak'],overall=sums,moves=r['moves'],holding=r['holding'],switch=r['switch'],
        return_sum=r['reward'],outstanding_by_class=[c['outstanding'] for c in r['classes']],
        choices_pct=100*z['choices']/z['decisions'],estimated_second_gap_ms=1000*z['gap_seconds']/z['choices'],
        colocated_pct=100*z['same']/z['internal'],forced_remote_pct=100*z['forced_remote']/z['internal'],
        both_pct=100*z['both']/z['internal'],**extra)


def verify(folder,out):
    version = subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    run = read(folder/'manifest.json')
    require(run['periods']==168 and run['mode']=='formal' and run['primary']=='static'
            and run['arms']==list(ARMS) and run['updates']==0,'unexpected protocol')
    require(read(folder/'summary.json')['sha']==run['sha'],'run revision')
    lib,meta = build(out,acceptance=True)
    write(out/'manifest.json',dict(sha=version,run_sha=run['sha'],**meta))
    initial = np.load(folder/'initial.npz')
    write(out/'guard.json',reset_check(lib,initial['staged']))
    masks = witness_layouts(folder)
    def probe(p,blocks,tail):
        matched(lib,p,blocks,tail,masks,version,out)
    results = {}
    for profile in ('normal','stress'):
        group = []
        for seed in SEEDS:
            key = f'{profile}-{seed}'
            logs = [json.loads(line) for line in (folder/(key+'.jsonl')).read_text().splitlines()]
            records = {a:read(folder/(key+'-'+a+'.json')) for a in ARMS}
            for arm,r in records.items():
                require(r['case']==key and r['arm']==arm and r['sha']==run['sha'],'branch identity')
                require(r['inputs']==[line['source'] for line in logs[:len(r['periods'])]],'unpaired input')
            windows = verify_stream(profile,seed,logs,records,probe)
            if profile=='normal':
                write(out/(key+'-capacity.json'),dict(sha=version,checks=capacity(records,windows,masks)))
            rows = [branch(lib,folder,r,initial,windows.get(arm)) for arm,r in records.items()]
            write(out/(key+'.json'),dict(sha=version,run_sha=run['sha'],blocks_verified=len(logs),rows=rows))
            group.extend(rows)
            print(key,'verified',len(logs),'arrival periods',flush=True)
        by_arm = {}
        for arm in ARMS:
            trials = [r for r in group if r['arm']==arm]
            settled = [r for r in trials if r['status']=='settled']
            average = None
            if len(settled)==len(SEEDS):
                total = sum(r['overall']['arrivals'] for r in settled)
                average = sum(r['overall']['arrivals']*r['overall']['mean_ms'] for r in settled)/total
            by_arm[arm] = dict(settled=len(settled),severe=len(trials)-len(settled),
                     weighted_ms=average,at_most_350_ms=None if average is None else average<=350.)
        results[profile] = by_arm
    primary = results['normal']['static']
    write(out/'summary.json',dict(sha=version,run_sha=run['sha'],results=results,
         sustainable=primary['settled']==len(SEEDS),latency_target_met=primary['at_most_350_ms']))
