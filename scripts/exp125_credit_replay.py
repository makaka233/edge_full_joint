"""Zero-GS replay of protected EXP124 request records through EXP125 accounting.

This is a chronological accounting replay, not a physical simulator rollout and
not a new policy evaluation. Finished outcomes become visible only at their
recorded completion timestamp; unfinished requests stay unfinished.
"""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

from edge_joint.system_scheduler import EventCreditLedger, GAMMA


ROOT=Path('runs/results/EXP124')
DESTINATION=Path('runs/results/EXP125/credit_replay.json')


def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as file:
        for chunk in iter(lambda:file.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def replay(seed):
    job=f'eval.test.C.{seed}.gs336'
    path=ROOT/'jobs'/job/'summary.json'
    stage_path=ROOT/'stage_decisions'/f'{job}.jsonl.gz'
    summary=json.loads(path.read_text(encoding='utf8'))
    config_path=Path('configs/experiment.json')
    config=json.loads(config_path.read_text(encoding='utf8'))
    penalty=float(config['failure_penalty_seconds'])
    observed=float(summary['observed_until'])
    if observed!=4040. or len(summary['rows'])!=168:raise AssertionError('Expected the frozen full 168GS world')
    requests={};events=[]
    for source in summary['ledger']:
        rid=int(source['id'])
        if rid in requests:raise AssertionError('Duplicate protected request ID')
        r=NS(id=rid,arrival=NS(time=float(source['arrival'])),finish=None)
        requests[rid]=r;events.append((r.arrival.time,0,rid,None))
        if source['finish'] is not None:
            finish=float(source['finish'])
            if finish>observed:raise AssertionError('Historical ledger contains an unavailable future outcome')
            events.append((finish,1,rid,finish))
    stage_count=0
    with gzip.open(stage_path,'rt',encoding='utf8') as file:
        for line in file:
            z=json.loads(line);events.append((float(z['time']),2,stage_count,None));stage_count+=1
    for k,row in enumerate(summary['rows']):
        if row['start']!=24*k or row['end']!=24*(k+1) or row['score_deadline']!=24*(k+1)+8:
            raise AssertionError('Frozen scoring period identity changed')
        events.append((float(row['end']),3,k,float(row['holding_cost']+row['switch_cost'])))
    # Same-time sorting affects neither residence integrals nor deadline status:
    # all actual completion events precede after_events boundary settlement.
    events.sort(key=lambda z:(z[0],z[1],z[2]))
    ledger=EventCreditLedger(penalty);prefix=[];nonzero_delay=0;nonzero_cost=0
    max_denominator=0;negative_increment=0
    def drain():
        nonlocal nonzero_delay,nonzero_cost,max_denominator,negative_increment
        for record in ledger.drain_records():
            if record['kind']=='delay':
                nonzero_delay+=1;max_denominator=max(max_denominator,record['denominator'])
                negative_increment+=int(record['delay_increment']<0)
            else:nonzero_cost+=1
    for time,kind,rid,payload in events:
        if kind==0:ledger.register_arrival(requests[rid],time)
        elif kind==1:
            requests[rid].finish=payload;ledger.complete(requests[rid],time)
        elif kind==2:ledger.advance(time)
        else:
            ledger.publish_cost(payload,rid,time)
            prefix.append(dict(period=rid+1,**ledger.audit()))
        if len(ledger.records)>10000:drain()
    ledger.advance(observed,after_events=True);drain()
    per_cohort=[]
    for k,row in enumerate(summary['rows']):
        cohort=ledger.cohorts.get(k)
        actual=0. if cohort is None or not cohort.count else 10*cohort.published_delay/cohort.count
        count=0 if cohort is None else cohort.count
        censored=0 if cohort is None else cohort.censored
        error=actual-float(row['delay_cost'])
        if abs(error)>1e-7*max(1.,abs(row['delay_cost'])):raise AssertionError((seed,k,error))
        if count!=row['requests'] or censored!=row['censored']:raise AssertionError(('Cohort identity mismatch',seed,k))
        per_cohort.append(dict(period=k+1,requests=count,censored=censored,
                              original_delay_cost=row['delay_cost'],replayed_delay_cost=actual,error=error))
    expected=sum(GAMMA**k*float(row['reward_raw']) for k,row in enumerate(summary['rows']))
    rho=sum(GAMMA**k*float(row['rho']) for k,row in enumerate(summary['rows']))
    actual=ledger.audit()['discounted_total']
    # rho fields are recorded when rows were generated and include the original
    # one-period delayed credit; rows subsequently gain settled original reward.
    if not np.isclose(actual,expected,rtol=1e-10,atol=1e-8):raise AssertionError(('Original objective mismatch',seed,actual,expected))
    if not np.isclose(actual,rho,rtol=1e-10,atol=1e-8):raise AssertionError(('Delayed objective mismatch',seed,actual,rho))
    return dict(seed=seed,job=job,physical_GS=0,new_gradient_updates=0,
                source_sha256={str(path):sha256(path),str(stage_path):sha256(stage_path),str(config_path):sha256(config_path)},
                request_identity=summary['request_identity'],requests=len(requests),stage_decisions=stage_count,
                nonzero_delay_publications=nonzero_delay,nonzero_cost_publications=nonzero_cost,
                maximum_known_denominator=max_denominator,negative_residence_increments=negative_increment,
                duplicated_requests=0,omitted_requests=0,
                original_discounted_reward=expected,delayed_macro_discounted_reward=rho,
                event_discounted_reward=actual,discounted_error=actual-expected,
                maximum_cohort_delay_error=max(abs(x['error']) for x in per_cohort),
                terminal_audit=ledger.audit(),cohorts=per_cohort,prefixes=prefix,
                release_order='Actual arrivals, actual completions, actual global scheduling times, macro cost close; exact-time ties close after completions',
                limitation='Chronological replay of already collected data. It verifies credit accounting and causal release, not the effect of a newly trained scheduling policy.')


def main():
    results=[replay(seed) for seed in (20320111,20320112)]
    out=dict(experiment='EXP125',physical_GS=0,results=results,
             passed=True,interpretation='Original monetary objective conserved on both healthy and severely backlogged historical trajectories; learning performance remains untested.')
    DESTINATION.parent.mkdir(parents=True,exist_ok=True)
    DESTINATION.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print(json.dumps(dict(output=str(DESTINATION),physical_GS=0,
        summary=[{k:z[k] for k in ('seed','requests','stage_decisions','nonzero_delay_publications','discounted_error','maximum_cohort_delay_error')} for z in results]),indent=2))


if __name__=='__main__':main()
