"""Locate accumulated work in the 924/17 GS0 initialization case via exact repeat."""
import argparse
from collections import Counter
import json
from pathlib import Path
from unittest.mock import patch

from scripts import exp088_run as physics
from .opportunity import csv_rows,write_json
from .prior_free_initial import run_cell,csv_read,sha


def repeat(root,native_root,placements):
    baselines=root/'prior_free_initial';out=baselines/'queue_repeat';out.mkdir(parents=True,exist_ok=True)
    summary=[];inspect=physics.step
    for d in placements:
        for s in ('cold','physics'):
            observed=[];owners=[]
            def step(*args,**kwargs):
                sim,row,cohort=inspect(*args,**kwargs)
                for name in ('cpu','wired','wireless'):
                    resources=getattr(sim,name)
                    active=[len(r.jobs) for r in resources];worst=max(active)
                    res=active.index(worst)
                    owners_by_stage=Counter()
                    for job in resources[res].jobs.values():
                        closure=dict(zip(job.callback.__code__.co_freevars,[x.cell_contents for x in (job.callback.__closure__ or ())]))
                        request=next((x for x in closure.values() if hasattr(x,'arrival') and hasattr(x,'index')),None)
                        if request is None:
                            raise AssertionError('Resource callback does not identify its current physical request')
                        service=int(request.arrival.service);stage=int(sim.c.services[service][request.index])
                        owners_by_stage[service,stage,int(request.source),int(request.destination) if request.destination is not None else -1]+=1
                    for (service,stage,source,dest),n in owners_by_stage.items():
                        hosts=[int(x) for x in sim.deployment[stage].nonzero()[0]]
                        owners.append(dict(period=row['period'],kind=name,resource=res,service=service,stage=stage,
                                            source=source,destination=dest,requests=n,stage_hosts=' '.join(map(str,hosts))))
                    observed.append(dict(period=row['period'],physical_time=sim.now,kind=name,jobs=sum(active),
                        worst_resource=res,resource_endpoints='->'.join(str(int(x)) for x in sim.w.directed[res][:2]) if name=='wired' else str(res),
                        service_capacity=resources[res].capacity,largest_single_queue=worst,peak_single_queue_since_start=max(r.peak_active for r in resources),
                        total_submitted=sum(r.submitted for r in resources),
                        worst_clearance_if_no_arrival_s=max(r.outstanding()/r.capacity for r in resources)))
                assert sum(x['jobs'] for x in observed[-3:])==sim.active_requests
                return sim,row,cohort
            with patch.object(physics,'step',step):
                run_cell((root,native_root,out,'924',20261117,d,s))
            folder=f'924_20261117_{d}_{s}';dest=out/folder
            assert sha(dest/'windows.csv')==sha(baselines/folder/'windows.csv')
            csv_rows(dest/'queues.csv',observed)
            csv_rows(dest/'resource_jobs.csv',owners)
            periods=range(1,17)
            peak=max(periods,key=lambda t:sum(row['jobs'] for row in observed if row['period']==t))
            at=[row for row in observed if row['period']==peak]
            summary.append(dict(placement=d,dispatch=s,period_of_highest_sampled_backlog=peak,
                                jobs_by_kind={r['kind']:r['jobs'] for r in at},resource_details=at,
                                original_frozen_windows_sha256=sha(dest/'windows.csv')))
    write_json(out/('verification.json' if len(placements)>1 else placements[0]+'_verification.json'),dict(replicates=len(summary),matched_window_count=16*len(summary),results=summary))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('/tmp/paired_dispatch'))
    p.add_argument('--native-root',type=Path,default=Path('/tmp/factual_dst/native'))
    p.add_argument('--placements',nargs='+',default=['native','prior_free_25'])
    a=p.parse_args();repeat(a.root.resolve(),a.native_root.resolve(),a.placements)
