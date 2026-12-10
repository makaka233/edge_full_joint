"""Falsification tests for double-timescale simulation; P9 exact event engine unchanged."""
import argparse,json,time
from pathlib import Path
import numpy as np
from edge_d.world import LoadAwareHeuristic
from edge_joint.physical_rebuild.p3_exact_fast import FastExactPeriodSimulator
from edge_joint.adaptive_physics import footprint,switch_cost
from research.SIM_V1_VALIDATION.run import world,deployment,tape_source,run_arm,structural,PERIOD
SEED=20261210
HORIZONS=(0.,0.5,1.5,3.,6.,12.,24.,48.)
def physical(seed,kind,start=0.):
    e=world(seed,scaled=False)
    e.w.t=float(start)
    return FastExactPeriodSimulator(e,deployment(e,kind),
        LoadAwareHeuristic().scheduler(np.random.default_rng(seed),0.),
        1,0,False,request_timeout_seconds=1.5,observe_placement=True)
def signature(s):
    jobs=[]
    for r in s.requests:
        if r.lifecycle_status!='ACTIVE':continue
        q,jid=s._resource(r.current_handle)
        j=q.jobs[jid]
        remaining=max(0.,j.remaining-j.rate*(s.now-q.last))
        jobs.append((round(r.arrival.time,9),r.arrival.access,r.arrival.service,
            r.index,r.source,r.destination,r.current_handle[:2],
            round(remaining,7),round(j.rate,7),round(r.deadline-s.now,7)))
    return sorted(jobs)
def memory():
    records=[]
    for kind in ('A','B'):
        for i in range(3):
            seed=SEED+100+i
            e=world(seed,scaled=False)
            pre1=e.w.arrivals(0.,6.,np.random.default_rng(seed+1))
            pre2=e.w.arrivals(0.,6.,np.random.default_rng(seed+2))
            shared=e.w.arrivals(6.,56.,np.random.default_rng(seed+3))
            a=physical(seed,kind)
            b=physical(seed,kind)
            a.add_arrivals(pre1+shared);b.add_arrivals(pre2+shared)
            for h in HORIZONS:
                a.run_until(6.+h);b.run_until(6.+h)
                wa=np.array([r.outstanding() for r in a.resources])
                wb=np.array([r.outstanding() for r in b.resources])
                same=signature(a)==signature(b)
                records.append(dict(case='memory',layout=kind,seed=seed,
                    seconds_after_shared=h,pre1=len(pre1),pre2=len(pre2),shared=len(shared),
                    live1=a.active_requests,live2=b.active_requests,
                    residual_work_l1=float(np.abs(wa-wb).sum()),
                    exact_signature_equal=bool(same),
                    observed_coupled=bool(same and np.allclose(wa,wb,rtol=0,atol=1e-7))))
    return records
def collision():
    def solve(works):
        s=physical(SEED,'PLUS');r=s.cpu[0];r.capacity=1.
        finished=[]
        for w in works:
            r.add(w,lambda w=w:finished.append([w,s.now]))
        s.run_until(2.5)
        return sorted(finished)
    a=solve([.1,1.9]);b=solve([1.,1.])
    assert sum(t<1.5 for _,t in a)==1
    assert sum(t<1.5 for _,t in b)==0
    return dict(same_count=2,same_total_work=2.,a_completions=a,b_completions=b,
                completed_by_deadline_a=1,completed_by_deadline_b=0,
                finding="Count+total work cannot determine deadlines; not a proof a histogram is sufficient.")
def sampled(kind,arrivals,seed):
    positions=[60.+(k+.5)*(PERIOD-120.)/12 for k in range(12)]
    all_delays=[];windows=[]
    begin=time.perf_counter()
    for pos in positions:
        start=pos-6.;s=physical(seed,kind,start)
        s.add_arrivals([a for a in arrivals if start<=a.time<pos+8.])
        s.run_until(pos+8.+1.50001)
        delays=[];timeouts=0
        for r in s.requests:
            if not pos<=r.arrival.time<pos+8.:continue
            if r.lifecycle_status=='COMPLETED':
                delays.append(r.finish-r.arrival.time)
            elif r.lifecycle_status=='TIMED_OUT':
                delays.append(1.5+s.env.failure_penalty);timeouts+=1
            else:raise AssertionError("Unsettled sampled job")
        windows.append(dict(start=pos,scored=len(delays),timeouts=timeouts,
                            mean_ms=float(np.mean(delays)*1000) if delays else None))
        all_delays.extend(delays)
    assert all_delays
    e=world(seed,scaled=False);x=deployment(e,kind);mean=float(np.mean(all_delays))
    reward=-(e.cost['delay_weight']*mean+
        e.cost['holding_weight']*footprint(e,x)+
        switch_cost(e,np.zeros_like(x),x))
    return dict(kind=kind,method='COLD_12x8s_UNTRUSTED',n=len(all_delays),
        scored_seconds=96,warmup_seconds=72,
        mean_ms=1000*mean,raw_reward_proxy=reward,
        timeouts=sum(w['timeouts'] for w in windows),
        sampled_p99_s=float(np.quantile(all_delays,.99)),
        wall_seconds=time.perf_counter()-begin,windows=windows)
def paired(out):
    e=world(SEED,scaled=False)
    tapes,hashes,source=tape_source(e,20.,PERIOD,'stable',SEED+41)
    assert len(tapes)==1 and len(tapes[0])>100000
    pair=[]
    for kind in ('A','B'):
        proxy=sampled(kind,tapes[0],SEED)
        exact=run_arm(kind,tapes,hashes,out,SEED)
        row=dict(layout=kind,proxy=proxy,exact=exact,
            mean_error_ms=proxy['mean_ms']-exact['mean_penalized_e2e_ms'],
            reward_error=proxy['raw_reward_proxy']-exact['total_reward_raw'])
        (out/f'{kind}.json').write_text(json.dumps(row,indent=2,ensure_ascii=False)+'\n')
        pair.append(row)
        print('PAIR '+json.dumps(dict(layout=kind,proxy_ms=proxy['mean_ms'],
            exact_ms=exact['mean_penalized_e2e_ms'],
            error_ms=row['mean_error_ms'],reward_error=row['reward_error'],
            proxy_timeouts=proxy['timeouts'],exact_timeouts=exact['timed_out'])),flush=True)
    a,b=pair
    true_diff=b['exact']['mean_penalized_e2e_ms']-a['exact']['mean_penalized_e2e_ms']
    proxy_diff=b['proxy']['mean_ms']-a['proxy']['mean_ms']
    return dict(source=source,hashes=hashes,
        true_B_minus_A_ms=true_diff,proxy_B_minus_A_ms=proxy_diff,
        difference_error_ms=proxy_diff-true_diff,
        comparison_sign_correct=bool(np.sign(true_diff)==np.sign(proxy_diff)),
        caveat='Single true 7200s period; short estimator resets queues and IS NOT production training.')
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=['micro','paired'],required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    (a.output/'contract.json').write_text(json.dumps(structural(),indent=2)+'\n')
    result=(dict(memory=memory(),collision=collision()) if a.mode=='micro' else paired(a.output))
    (a.output/'summary.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    if a.mode=='micro':
        for row in result['memory']:print('MEMORY '+json.dumps(row),flush=True)
        print('COLLISION '+json.dumps(result['collision']),flush=True)
    else:print('PAIRED SUMMARY '+json.dumps(result),flush=True)
if __name__=='__main__':main()
