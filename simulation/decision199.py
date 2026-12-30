"""Physical value audit for the registered plate. Pure postprocessing.

Run after simulation.compare199 --label port and simulation.floor199 --label port.
No timing from one scheduler is pooled with another.
"""
import json
import hashlib
from pathlib import Path

import numpy as np
from simulation.compare199 import ARMS, SIMPLE, MAIN, ROOT, STAT
from simulation.world199 import make


def read(p):
    return json.loads(p.read_text(encoding='utf8'))


def details(data, w, duration):
    x = data['x']
    m = data['meta']
    part = data['stats'][-1]
    a = part.sum(0)
    used = w['r'] @ x
    disk = w['s'] @ x
    remaining_r = w['ram']-used
    remaining_s = w['ssd']-disk
    lack_r = remaining_r[:,None,:]+1e-9 < w['r'][None,:,None]
    lack_s = remaining_s[:,None,:]+1e-9 < w['s'][None,:,None]
    absent = (x == 0)
    blocked = {key:int((absent & z).sum()) for key,z in dict(
        ram_only=lack_r & ~lack_s,ssd_only=lack_s & ~lack_r,
        both=lack_r & lack_s,free=~(lack_r | lack_s)).items()}
    # Which chains were kept in one place at the instant a target was issued?
    full = np.minimum.reduceat(x,w['offset'][:-1],axis=1)
    arr = np.diff(data['seen'],axis=0,prepend=0)
    complete_local=(arr * full.transpose(0,2,1)).sum()
    assert sum(blocked.values()) == absent.sum() and arr.sum()==a[0]
    total_core = 300*w['cpu'].sum()
    cpus = w['cpu'].reshape(84,48,-1).sum(1)*300
    work = np.diff(data['offered'],axis=0,prepend=0)
    assert abs(work.sum()-a[8]) < 1e-7 * a[8]
    # Exclude provisioning from the data-plane accounting. The download path
    # does not occupy a server outbound NIC, including when j==gateway.
    n=len(w['ram'])
    sent = np.diff(data['traffic'][:,:n],axis=0,prepend=0)
    nic = w['bw'][:,:n].reshape(84,48,-1).sum(1)*300
    assert abs(sent.sum()-a[9]) < 1e-7*max(a[9],1)
    intervals = np.diff(m[:,0],prepend=0)
    def ranges(v):
        return [float(v.mean()),float(np.quantile(v,.95)),float(v.max())]
    return dict(occupied=blocked, replicas=int(x.sum()), clocks=len(x),
        unchanged_host_clocks=int((~np.diff(x,axis=0).any(axis=1)).sum()),
        external_n=int(a[0]),local_chain_arrivals=int(complete_local),
        whole_chains=full.sum((0,2)).astype(int).tolist(), pending4h=int((m[:-1,5]>0).sum()),
        peak_pending=int(m[:,5].max()), supply_core_s=float(total_core), used_core_s=float(a[8]),
        nic_mib=float(nic.sum()), sent_mib=float(sent.sum()),
        cpu4h_peak_mean_p95_max=ranges((work/cpus).max(1)),
        nic4h_peak_mean_p95_max=ranges((sent/nic).max(1)), area=intervals,
        total=float(a[2]), count=int(a[0]), by_b=part[:,2], ge128=int(a[18]),
        transition_gib=float(m[-1,12]-m[0,12]),
        traffic_logical=float(a[10]),traffic_remote=float(a[12]),
        cpu_residual=float(m[-1,21]),wire_residual=float(m[-1,23]),
        cpu_residual_max=float(m[-1,22]),wire_residual_max=float(m[-1,24]),
        service_splits=part[:,[0,2,3,4,5,6,7,11,19,20,21]],
        **{k:float(a[STAT.index(k)]) for k in 'upload cpu solo_cpu wire solo_wire ingress middle result wait'.split()})


def pool(rows):
    def total(k):
        return sum(r[k] for r in rows)
    den = total('count')
    blocked = {k:sum(r['occupied'][k] for r in rows) for k in rows[0]['occupied']}
    by_b=total('service_splits')
    shares={k:float(total(k)*1000/den)
            for k in 'upload cpu solo_cpu wire solo_wire ingress middle result wait'.split()}
    shares['cpu_net']=shares['cpu']-shares['solo_cpu']
    shares['wire_net']=shares['wire']-shares['solo_wire']
    return dict(mean_ms=total('total')*1000/den,n=den,clocks=total('clocks'),
        open_choices_blocked=blocked, fraction_home_full_chain=total('local_chain_arrivals')/den,
        cpu_ratio=total('used_core_s')/total('supply_core_s'),
        nic_ratio=total('sent_mib')/total('nic_mib'),
        sent_middle_fraction=total('traffic_remote')/total('traffic_logical'),
        ms=shares,pending4h=total('pending4h'),changed_gib=total('transition_gib'),
        peak_cpu4h=max(r['cpu4h_peak_mean_p95_max'][2] for r in rows),
        peak_nic4h=max(r['nic4h_peak_mean_p95_max'][2] for r in rows),
        cpu_residue_max=max(r['cpu_residual_max'] for r in rows),
        wire_residue_max=max(r['wire_residual_max'] for r in rows),
        b=dict(zip('ABCDEFGH',(by_b[:,1]*1000/den).tolist())))


def convert(a):
    if isinstance(a,np.generic): return a.item()
    return a.tolist()


def main():
    base=ROOT/'port'
    res=read(base/'comparison.json')
    bound=read(ROOT/'floor/port.json')
    cold=read(ROOT/'cold_port/bound_1994101.json')
    sha,dll,sec,init=res['versions'][0]
    assert res['complete'] and len(res['versions'])==1 and tuple(res['complete_systems'])==MAIN
    assert sec==14*86400 and init is False and len(res['ledger'])==8*7
    assert dll==hashlib.sha256((ROOT/'physical199.dll').read_bytes()).hexdigest()
    assert bound['summary']['observed_seeds']==list(MAIN)
    assert cold['dll_sha256']==dll
    allrows={}
    for seed in MAIN:
        w=make(seed,14)
        arms={}
        for arm in ARMS:
            with np.load(base/f'{seed}_{arm}.npz') as d:
                v=details(d,w,sec)
            assert v['count']==res['ledger'][f'{seed}_{arm}']['count']
            arms[arm]=v
        allrows[seed]=arms
    best={s:min(SIMPLE,key=lambda a:row[a]['total']) for s,row in allrows.items()}
    tables={a:pool([row[a] for row in allrows.values()]) for a in ARMS}
    tables['oracle']=pool([row[best[s]] for s,row in allrows.items()])
    for key in ARMS:
        assert abs(tables[key]['mean_ms']-res['all_arms'][key]['delay_ms'])<1e-7
    proof={}
    for h in bound['details']:
        s=h['seed']
        v=h['observed']
        b=best[s]
        entry=res['ledger'][f'{s}_{b}']
        assert v['count']==entry['count'] and v['hash']==entry['digest']
        proof[s]=dict(base=b,ms=entry['delay_ms'],lower=v['certified_ms'],
                      gain_ceiling=1-v['certified_ms']/entry['delay_ms'])
    floors=bound['summary']['observed']
    threshold=tables['oracle']['mean_ms']*.8
    cold_ms=bound['details'][0]['observed']['base_ms']+cold['extra_request_s']*1000/allrows[MAIN[0]]['speed']['count']
    contrasts={}
    for a in ('joint','dynamic'):
        ref=tables['oracle']
        wins=sum(int((row[a]['area']<row[best[s]]['area']).sum()) for s,row in allrows.items())
        contrasts[a]=dict(ms_saved=ref['mean_ms']-tables[a]['mean_ms'],clocks_less_area=wins,
            saved_by_b={k:v-tables[a]['b'][k] for k,v in ref['b'].items()},
            saved_per_component={k:v-tables[a]['ms'][k] for k,v in ref['ms'].items()})
    out=dict(sha=sha,dll=dll,seconds=sec,proof=proof,summary=tables,contrasts=contrasts,
        observed_bound=floors,all_gain_ceiling=1-floors['certified_ms']/tables['oracle']['mean_ms'],
        required_ms=threshold,cold_system_one_lower_ms=cold_ms,
        heldout_excluding_first={k:pool([allrows[s][k if k!='oracle' else best[s]]
                                             for s in MAIN[1:]])['mean_ms'] for k in tables},
        notes=['All systems are development evidence. Excluding system one is a sensitivity only.',
               'CPU and network ratios use total offered work through natural drainage over active-time supply.',
               'Clock areas include inherited queues and the final drain, not cohorts of completed requests.',
               'Absent choices count adding a replica independently, not an economic price or a legal mask.',
               'External results include all 56 runs. Oracle means ex-post fastest of the five simple methods.',
               'CPU/wire net includes the difference between actual and start-of-service supply.'],
        rows=allrows)
    (base/'physical_value.json').write_text(json.dumps(out,default=convert,indent=1,allow_nan=False),encoding='utf8')
    print('actual',floors,'threshold',threshold,'upper',out['all_gain_ceiling'],'cold',cold_ms)
    print('by strategy',[(k,v['mean_ms']) for k,v in tables.items()])
    print('contrasts',contrasts)


if __name__=='__main__':
    main()
