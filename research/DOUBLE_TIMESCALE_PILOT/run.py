"""Hypothesis tests of double-timescale state averaging against P9 exact event physics.

Run as: python -m research.DOUBLE_TIMESCALE_PILOT.run --mode micro --output ...
        python -m research.DOUBLE_TIMESCALE_PILOT.run --mode paired --output ...
No training, no changes to physical rules or reward, all failures are retained.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from edge_d.world import LoadAwareHeuristic
from edge_joint.physical_rebuild.p3_exact_fast import FastExactPeriodSimulator
from edge_joint.adaptive_physics import footprint, switch_cost
from research.SIM_V1_VALIDATION.run import world, deployment, tape_source, run_arm, structural, PERIOD
SEED=20261210

def sim(seed,host,start=0.):
    e=world(seed,scaled=False)
    e.w.t=float(start)
    return FastExactPeriodSimulator(e,deployment(e,host),LoadAwareHeuristic().scheduler(np.random.default_rng(seed),0.),1,0,False,request_timeout_seconds=1.5,observe_placement=True)

def live(simulator):
    signature=[]
    for r in simulator.requests:
        if r.lifecycle_status!='ACTIVE':continue
        obj,jid=simulator._resource(r.current_handle)
        job=obj.jobs[jid]
        remaining=max(0.,job.remaining-job.rate*(simulator.now-obj.last))
        signature.append((round(r.arrival.time,8),r.arrival.access,r.arrival.service,r.index,r.source,r.destination,r.current_handle[:2],round(remaining,6),round(job.rate,6),round(r.deadline-simulator.now,6)))
    return sorted(signature)

def memory():
    records=[]
    for host in ('A','B'):
        for rep in range(3):
            seed=SEED+100+rep
            env=world(seed,scaled=False)
            pre1=env.w.arrivals(0.,6.,np.random.default_rng(seed+1))
            pre2=env.w.arrivals(0.,6.,np.random.default_rng(seed+2))
            future=env.w.arrivals(6.,56.,np.random.default_rng(seed+3))
            a,b=sim(seed,host),sim(seed,host)
            a.add_arrivals(pre1+future)
            b.add_arrivals(pre2+future)
            for t in (0.,.5,1.5,3.,6.,12.,24.,48.):
                a.run_until(6.+t)
                b.run_until(6.+t)
                worka=np.array([r.outstanding() for r in a.resources])
                workb=np.array([r.outstanding() for r in b.resources])
                equal=live(a)==live(b)
                records.append(dict(host=host,seed=seed,seconds_after_common_input=t,
                    prefix_counts=[len(pre1),len(pre2)],shared_future_count=len(future),
                    active_counts=[a.active_requests,b.active_requests],
                    resource_work_l1=float(np.abs(worka-workb).sum()),
                    same_live_signature=equal,
                    exact_coupled=bool(equal and np.allclose(worka,workb,rtol=0,atol=1e-7))))
    return records

def aliasing():
    def physical_completion(works):
        s=sim(SEED,'PLUS')
        resource=s.cpu[0]
        resource.capacity=1.
        completed=[]
        for w in works:
            resource.add(w,lambda w=w:completed.append((w,s.now)))
        s.run_until(2.5)
        return sorted(completed)
    a=physical_completion([.1,1.9])
    b=physical_completion([1.,1.])
    assert sum(t<1.5 for _,t in a)==1
    assert sum(t<1.5 for _,t in b)==0
    return dict(same_job_count=2,same_total_work=2.,
      case_A_completion=a,case_B_completion=b,
      completed_by_1p5s_A=1,completed_by_1p5s_B=0,
      conclusion='total work and task count alone cannot determine deadline outcomes')

def short_proxy(host,tape,seed):
    samples=[];blocks=[]
    for k in range(12):
        begin=60.+(k+.5)*(PERIOD-120.)/12.
        s=sim(seed,host,start=begin-6.)
        subset=[a for a in tape if begin-6.<=a.time<begin+8.]
        s.add_arrivals(subset)
        s.run_until(begin+8.+1.50001)
        delays=[];failed=0
        for r in s.requests:
            if r.arrival.time<begin or r.arrival.time>=begin+8.:continue
            if r.lifecycle_status=='COMPLETED':
                delays.append(r.finish-r.arrival.time)
            elif r.lifecycle_status=='TIMED_OUT':
                delays.append(1.5+s.env.failure_penalty)
                failed+=1
            else: raise AssertionError('Unsettled request after deadline')
        samples.extend(delays)
        blocks.append(dict(begin=begin,arrivals=len(delays),timeouts=failed,
                mean_e2e_ms=float(np.mean(delays)*1000) if delays else None))
    assert samples
    e=world(seed,scaled=False)
    d=deployment(e,host)
    l=float(np.mean(samples))
    reward=-(e.cost['delay_weight']*l+e.cost['holding_weight']*footprint(e,d)+
             switch_cost(e,np.zeros_like(d),d))
    return dict(sample_count=len(samples),score_seconds=96.,warmup_seconds=72.,
       e2e_ms=1000*l,raw_reward_proxy=reward,
       timeout_count=sum(b['timeouts'] for b in blocks),
       p99_seconds=float(np.quantile(samples,.99)),
       blocks=blocks,validation_status='UNTRUSTED cold-start approximation')

def paired(out):
    e=world(SEED,scaled=False)
    tapes,hashes,input_meta=tape_source(e,20.,PERIOD,'stable',SEED+41)
    assert len(tapes)==1 and len(tapes[0])>100000
    records=[]
    for host in ('A','B'):
        proxy=short_proxy(host,tapes[0],SEED)
        exact=run_arm(host,tapes,hashes,out,SEED)
        item=dict(host=host,proxy=proxy,exact=exact,
                  e2e_error_ms=proxy['e2e_ms']-exact['mean_penalized_e2e_ms'],
                  reward_error=proxy['raw_reward_proxy']-exact['total_reward_raw'])
        (out/f'{host}.json').write_text(json.dumps(item,indent=2,ensure_ascii=False)+'\n')
        records.append(item)
        print('PAIR '+json.dumps(dict(host=host,mean_full_ms=exact['mean_penalized_e2e_ms'],
            mean_short_ms=proxy['e2e_ms'],full_reward=exact['total_reward_raw'],
            short_reward=proxy['raw_reward_proxy'],full_timeout=exact['timed_out'],
            short_timeout=proxy['timeout_count'])),flush=True)
    a,b=records
    real=b['exact']['mean_penalized_e2e_ms']-a['exact']['mean_penalized_e2e_ms']
    estimate=b['proxy']['e2e_ms']-a['proxy']['e2e_ms']
    return dict(seed=SEED,source=input_meta,traffic_hashes=hashes,
       true_B_minus_A_e2e_ms=real,proxy_B_minus_A_e2e_ms=estimate,
       advantage_error_ms=estimate-real,sign_agrees=bool(np.sign(estimate)==np.sign(real)),
       cannot_claim='A single matched GS does NOT certify long-term transition, P99, or all S policies')

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--mode',choices=['micro','paired'],required=True)
    ap.add_argument('--output',required=True,type=Path)
    args=ap.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'contract.json').write_text(json.dumps(structural(),indent=2)+'\n')
    results=(dict(memory=memory(),aliasing=aliasing()) if args.mode=='micro'
             else paired(args.output))
    (args.output/'results.json').write_text(json.dumps(results,indent=2,ensure_ascii=False)+'\n')
    if args.mode=='micro':
        for row in results['memory']: print('MEMORY '+json.dumps(row),flush=True)
        print('ALIASING '+json.dumps(results['aliasing']),flush=True)
    else: print('PAIRED '+json.dumps(results),flush=True)

if __name__=='__main__':main()
