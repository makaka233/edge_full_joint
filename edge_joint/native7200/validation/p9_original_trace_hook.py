"""Read-only physical-event trace hook for ORIGINAL Python P9/V1 simulator.

Install this *in the original Python P9 checkout* after constructing a genuine
CancellablePeriodSimulator. The hook only wraps existing physical operations;
it does not replace the simulator, scheduler, requests, resource rates or
Reward. This module deliberately has no new physical-model implementation.

The source repository and its original V1 scenario runner must be supplied
separately. This file is the diagnostic adapter, not a claim that seven original
scenarios have already been executed or independently certified.

Usage from the original P9 runner::

    from edge_joint.native7200.validation.p9_original_trace_hook import trace_original_p9
    with trace_original_p9(sim, 'source.jsonl', manifest, limit=50000):
        # Original code's real sim.run_until(...) and redeploy(...)
        ...

The manifest must be based on the true frozen config, input traffic/policy and
layout tape SHA256 values, matching the native CLI --trace-manifest file.
"""
from __future__ import annotations
from contextlib import contextmanager
from pathlib import Path
import json,hashlib,inspect,shutil

SOURCE_COMMIT='733dbbc77d8e392e33808456efd1ed0297ab64df'
ORIGINAL_BLOBS={'physics.py':'dbf455dbcc6b26436a7c45184ff505f62be18f4a',
                'cancellable.py':'9a229b5bbe6fd19ae2593b4da63050e99e1f93cf'}
def blob_sha(path):
    body=Path(path).read_bytes()
    return hashlib.sha1(b'blob '+str(len(body)).encode()+b'\0'+body).hexdigest()
REQUIRED=('physics_sha256','traffic_sha256','policy_sha256','layout_sha256','seed')

class _Emitter:
    def __init__(self,path,manifest,limit):
        if manifest.get('kind')!='manifest' or manifest.get('source_commit')!=SOURCE_COMMIT:
            raise ValueError('Trace manifest must identify the original P9 source')
        if not all(manifest.get(k) is not None for k in REQUIRED):
            raise ValueError('Original trace manifest missing identity field')
        if limit<1:raise ValueError('Positive diagnostic record limit required')
        self.path=Path(path);self.path.parent.mkdir(exist_ok=True,parents=True)
        self.fd=self.path.open('w',encoding='utf8')
        self.fd.write(json.dumps(manifest,separators=(',',':'),ensure_ascii=False)+'\n')
        self.count=0;self.limit=limit
    def emit(self,kind,**data):
        if self.count>=self.limit:return
        row=dict(kind=kind,sequence=self.count,**data)
        self.fd.write(json.dumps(row,separators=(',',':'),ensure_ascii=False,allow_nan=False)+'\n')
        self.count+=1
    def close(self):self.fd.close()

@contextmanager
def trace_original_p9(sim,path,manifest,*,limit=50000):
    from edge_joint.physical_rebuild.cancellable import CancellablePeriodSimulator
    from edge_d._engine.edge_rl.physics import Resource
    if not isinstance(sim,CancellablePeriodSimulator):
        raise TypeError('Original-P9 CancellablePeriodSimulator required, not a shadow model')
    source_files={}
    snapshot_dir=Path(str(path)+'.source_files')
    snapshot_dir.mkdir(parents=True,exist_ok=True)
    for name,cls in [('physics.py',Resource),('cancellable.py',CancellablePeriodSimulator)]:
        source_file=Path(inspect.getsourcefile(cls)).resolve(strict=True)
        actual=blob_sha(source_file)
        if actual!=ORIGINAL_BLOBS[name]:
            raise RuntimeError(f'Original Python P9 {name} Git blob mismatch: {actual}')
        snapshot=snapshot_dir/name
        shutil.copyfile(source_file,snapshot)
        if blob_sha(snapshot)!=actual:raise RuntimeError('Reference source snapshot failed SHA check')
        source_files[name]={'path':str(snapshot.relative_to(Path(path).parent)),
                            'git_blob_sha':actual}
    out=_Emitter(path,manifest,limit)
    resource_id={id(r):i for i,r in enumerate(sim.resources)}
    original_allocation=Resource.allocate
    original_arrive=sim.arrive
    original_ready=sim.ready
    original_finish=sim.finish_stage
    original_cancel=sim.cancel_request
    original_redeploy=sim.redeploy

    def allocate(resource):
        result=original_allocation(resource)
        if resource.sim is sim and out.count<out.limit:
            index=resource_id[id(resource)]
            jobs=[[int(jid),float(job.remaining),float(job.rate)]
                  for jid,job in resource.jobs.items()]
            out.emit('kkt',time_s=float(sim.now),resource=index,
                     capacity=float(resource.capacity),jobs=jobs)
        return result

    def arrive(arrival):
        result=original_arrive(arrival)
        req=sim.requests[-1]
        out.emit('arrival',time_s=float(sim.now),rid=int(req.id),
                 uid=int(req.arrival.user),access=int(req.arrival.access),
                 service=int(req.arrival.service))
        return result

    def ready(req,previous=None):
        stage=int(sim.c.services[req.arrival.service][req.index])
        result=original_ready(req,previous)
        out.emit('dispatch',time_s=float(sim.now),rid=int(req.id),
                 stage=stage,node=int(req.destination))
        return result

    def finish_stage(req):
        stage=int(sim.c.services[req.arrival.service][req.index])
        finished_node=int(req.destination)
        result=original_finish(req)
        out.emit('stage_finish',time_s=float(sim.now),rid=int(req.id),
                 stage=stage,node=finished_node,
                 terminal=bool(req.finish is not None))
        return result

    def cancel_request(request_id):
        req=sim.requests[int(request_id)]
        active=getattr(req,'lifecycle_status','ACTIVE')=='ACTIVE'
        stage=int(sim.c.services[req.arrival.service][req.index]) if active else -1
        handle=getattr(req,'current_handle',None)
        idx=resource_id[id(sim._resource(handle)[0])] if handle else -1
        result=original_cancel(request_id)
        if result:
            out.emit('timeout',time_s=float(sim.now),rid=int(request_id),
                     stage=stage,resource=idx)
        return result

    def redeploy(target):
        result=original_redeploy(target)
        if result.get('status')=='activated':
            target_bits=''.join('1' if int(x) else '0' for row in sim.deployment for x in row)
            out.emit('layout',time_s=float(sim.now),mask=target_bits)
        return result

    Resource.allocate=allocate
    sim.arrive=arrive;sim.ready=ready;sim.finish_stage=finish_stage
    sim.cancel_request=cancel_request
    sim.redeploy=redeploy
    try:
        yield out
    finally:
        Resource.allocate=original_allocation
        sim.arrive=original_arrive;sim.ready=original_ready
        sim.finish_stage=original_finish;sim.cancel_request=original_cancel
        sim.redeploy=original_redeploy
        out.close()
        h=hashlib.sha256(out.path.read_bytes()).hexdigest()
        proven=dict(source_commit=SOURCE_COMMIT,source_class='CancellablePeriodSimulator',
            source_files=source_files,source_trace_sha256=h,comparison_records=out.count,
            note='Original Python source files were verified by Git blob SHA at trace capture')
        (Path(str(out.path)+'.provenance.json')).write_text(json.dumps(proven,indent=2)+'\n')
