#!/usr/bin/env python3
"""Validate actual 20rps GS logs without smoothing or deleting failures.

Not a convergence test. This is a hard-fail identity / credit clock / resource
verification gate. Assesses full 168/336 only when --steps is supplied.
"""
from __future__ import annotations
import argparse,csv,json,math,sys
from pathlib import Path


def validate(folder,seed,steps,*,complete=True,rss_cap_gib=None):
    folder=Path(folder)
    engineering=list(csv.DictReader((folder/f'seed{seed}_engineering.csv').open()))
    assert len(engineering)==steps,(len(engineering),steps)
    last_d=last_t=0
    for p,row in enumerate(engineering):
        assert int(row['gs'])==p
        assert abs(float(row['physical_s'])-(p+1)*7200.)<1e-7,(p,row['physical_s'])
        assert int(row['arrivals'])>0,('not formal or failed demand',p)
        assert int(row['active_users']) in range(2500,4501)
        assert int(row['S_updates'])==p+1,('S optimization clock violation',p)
        d=int(row['D_updates']);t=int(row['T_updates'])
        assert 0<=d-last_d<=1
        assert 0<=t-last_t<=1
        if d>last_d:assert p>=9 and (p-9)%8==0,('D credit before full 8GS',p)
        if t>last_t:assert p>=39 and (p-39)%8==0,('T update outside P8 clock',p)
        last_d,last_t=d,t
        assert float(row['conservation_error'])>=0 and math.isfinite(float(row['conservation_error']))
        assert float(row['capacity_error'])>=0 and math.isfinite(float(row['capacity_error']))
        assert float(row['conservation_error'])<1.e-5,('physical conservation',p)
        assert float(row['capacity_error'])<1.e-5,('physical capacity',p)
        assert int(row['ring_capacity'])<=8192,('ring capacity rose beyond V1 ceiling',p)
        assert int(row['queued_arrival_records'])>=0
        assert int(row['pending_credits'])<=2,('old arrival-owned credit never released',p)
        if rss_cap_gib is not None:assert int(row['rss_max_kib'])<rss_cap_gib*1024*1024,(p,'RSS cap breached')
    report=dict(seed=seed,completed_physical_GS=steps,
        recorded_requests=sum(int(x['arrivals']) for x in engineering),
        S_optimizer_steps=int(engineering[-1]['S_updates']),
        D_optimizer_steps=int(engineering[-1]['D_updates']),
        T_optimizer_steps=int(engineering[-1]['T_updates']),
        max_heap_size=max(int(x['heap_size']) for x in engineering),
        max_active_requests_at_boundary=max(int(x['active_requests']) for x in engineering),
        max_rss_kib=max(int(x['rss_max_kib']) for x in engineering),
        max_conservation_error=max(float(x['conservation_error']) for x in engineering),
        max_capacity_error=max(float(x['capacity_error']) for x in engineering))
    raw=folder/f'seed{seed}_raw.csv'
    if complete:
        assert raw.exists(),('Missing final raw, did you pass a paused checkpoint?',raw)
        records=list(csv.DictReader(raw.open()))
        assert len(records)==steps
        assert [int(row['gs']) for row in records]==list(range(steps))
        assert sum(int(x['arrived']) for x in records)==report['recorded_requests']
        assert all(int(x['completed'])+int(x['timed_out'])==int(x['arrived']) for x in records)
        assert all(str(x['reward_source'])=='FULL_PHYSICAL_ARRIVAL_PERIOD' for x in records)
        assert all(math.isfinite(float(x['reward_raw'])) and math.isfinite(float(x['e2e_penalized_ms'])) for x in records)
        assert all(0<=float(x['e2e_penalized_ms'])<=11500.+1e-6 for x in records)
        summary=json.loads((folder/f'seed{seed}_summary.json').read_text())
        assert summary['status']=='DONE'
        assert summary['traffic_scale']==1.,('Formal acceptance mixed with diagnostic traffic',seed)
        assert summary['final_physics_verify']['code']==0
        assert summary['requests']==report['recorded_requests']
        assert summary['timeouts']==sum(int(row['timed_out']) for row in records)
        assert summary['S_steps']==report['S_optimizer_steps']
        assert summary['D_steps']==report['D_optimizer_steps']
        assert summary['T_steps']==report['T_optimizer_steps']
        report['timeouts']=summary['timeouts']
        report['reward_min']=min(float(row['reward_raw']) for row in records)
        report['reward_max']=max(float(row['reward_raw']) for row in records)
        report['reward_mean']=sum(float(row['reward_raw']) for row in records)/steps
        report['e2e_ms_mean']=sum(float(row['e2e_penalized_ms']) for row in records)/steps
    return report


def main():
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path);p.add_argument('--seeds',nargs='+',type=int,required=True)
    p.add_argument('--steps',type=int,required=True)
    p.add_argument('--paused',action='store_true')
    p.add_argument('--rss-cap-gib',type=float)
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    result=[validate(args.folder,seed,args.steps,complete=not args.paused,rss_cap_gib=args.rss_cap_gib) for seed in args.seeds]
    output=json.dumps(result,ensure_ascii=False,indent=2)+'\n'
    if args.output:
        args.output.parent.mkdir(exist_ok=True,parents=True)
        args.output.write_text(output)
    print(output)
if __name__=='__main__':main()
