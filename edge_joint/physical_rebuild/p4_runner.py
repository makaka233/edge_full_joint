"""P4 bounded-memory, request-archiving 7200s EXACT reference runner.

The physical queue is never approximated.  Inactive request objects and raw
penalized delays are streamed to disk instead of being retained for 168 periods.
This is deliberately NOT a cheap generic 7200-second successor predictor.
"""
from __future__ import annotations
from hashlib import sha256
import gzip
import json
from pathlib import Path
try:
    import orjson  # Optional high-throughput raw JSONL archival
except ImportError:
    orjson = None

from .p4_streaming import StreamingFastPeriodSimulator, RequestIndex
from .p4_accounting import StreamingMacroRewardAccountant
from .macro_reference import (FullPhysicalMacroRunner, digest,
                              demand_state_contract, BUNDLE_VERSION)
from .macro_accounting import MacroCostLedger, TOL
from .checkpoint import restore as physical_restore


def _canonical(row):
    if orjson is not None:
        return orjson.dumps(row,option=orjson.OPT_SORT_KEYS)+b'\n'
    return (json.dumps(row,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode('utf-8')


class PhysicalRequestArchive:
    def __init__(self,root,period):
        self.root=Path(root)
        self.root.mkdir(parents=True,exist_ok=True)
        self.period=int(period)
        self.path=self.root/f'period-{period:04d}.jsonl.gz'
        self.partial=self.root/f'period-{period:04d}.jsonl.gz.partial'
        if self.path.exists() or self.partial.exists():
            raise FileExistsError('Cannot overwrite/retry an existing macro archive')
        self.file=gzip.open(self.partial,'wb',compresslevel=1)
        self.buffer=[]
        self.batch_size=1024
        self.sha=sha256()
        self.count=0
        self.complete=0
        self.timeout=0

    def append(self,req,failure_penalty):
        if req.lifecycle_status not in ('COMPLETED','TIMED_OUT'):
            raise ValueError('Only settled requests may be archived')
        arrival=req.arrival
        delay=(req.finish-arrival.time if req.lifecycle_status=='COMPLETED'
               else req.deadline-arrival.time+failure_penalty)
        row=dict(id=req.id,arrival=float(arrival.time),user=int(arrival.user),
                 access=int(arrival.access),service=int(arrival.service),
                 status=req.lifecycle_status,finish=req.finish,
                 timeout_at=req.timed_out_at,deadline=float(req.deadline),
                 penalized_e2e_seconds=float(delay),discarded_work=float(req.discarded_work))
        line=_canonical(row)
        self.buffer.append(line)
        if len(self.buffer)>=self.batch_size:
            self.file.write(b''.join(self.buffer))
            self.buffer.clear()
        self.sha.update(line)
        self.count+=1
        self.complete+=int(req.lifecycle_status=='COMPLETED')
        self.timeout+=int(req.lifecycle_status=='TIMED_OUT')

    def commit(self):
        if self.buffer:
            self.file.write(b''.join(self.buffer))
            self.buffer.clear()
        self.file.close()
        self.partial.replace(self.path)
        return dict(period=self.period,path=self.path.name,records=self.count,
                    completed=self.complete,timed_out=self.timeout,
                    raw_lines_sha256=self.sha.hexdigest(),
                    compressed_bytes=self.path.stat().st_size)

    def abort(self):
        if self.buffer:
            self.file.write(b''.join(self.buffer))
            self.buffer.clear()
        self.file.close()
        # Keep .partial as failure evidence; an attempted run is never mistaken
        # for an atomically committed macro archive.


def verify_archive(root,record):
    path=Path(root)/record['path']
    h=sha256();seen=0;ok=0;timeout=0
    with gzip.open(path,'rb') as stream:
        for line in stream:
            h.update(line)
            z=json.loads(line)
            seen+=1;ok+=z['status']=='COMPLETED';timeout+=z['status']=='TIMED_OUT'
    if (h.hexdigest()!=record['raw_lines_sha256'] or
        (seen,ok,timeout)!=(record['records'],record['completed'],record['timed_out'])):
        raise ValueError('Archive checksum or count mismatch')
    return True


class BoundedMacroRunner(FullPhysicalMacroRunner):
    """Reference physics with O(arrival_rate * chunk + live) request memory.

    Complete arrival tapes are still materialized by P1 once per 7200s period;
    therefore total peak memory also depends on ONE period's input arrivals.
    No one may claim a policy-general accelerated successor from this class.
    """
    def __init__(self,sim,*,archive_root,scheduler_identity,environment_identity,
                 initial_period=None,macro_seconds=7200.,initial_install_cost=0.,
                 chunk_seconds=24.,hist_bins=8192):
        if not isinstance(sim, StreamingFastPeriodSimulator):
            raise TypeError('P4 needs the streaming exact 28-stage simulator')
        if not isinstance(sim.requests,RequestIndex):
            raise TypeError('P4 request table missing')
        super().__init__(sim,scheduler_identity=scheduler_identity,
                         environment_identity=environment_identity,
                         initial_period=initial_period,macro_seconds=macro_seconds,
                         initial_install_cost=initial_install_cost)
        self.scores=StreamingMacroRewardAccountant(
            delay_weight=sim.env.cost['delay_weight'],
            failure_penalty_seconds=sim.env.failure_penalty,
            max_request_timeout_seconds=max(sim.timeouts),
            macro_seconds=macro_seconds,bins=hist_bins)
        self.archive_root=Path(archive_root)
        self.archive_root.mkdir(parents=True,exist_ok=True)
        self.archive_manifest=[]
        self.sim.stream_chunk_seconds=float(chunk_seconds)
        if self.sim.stream_chunk_seconds<=0:
            raise ValueError('Positive stream chunk required')
        self.max_retained_requests=0
        self.active_writer=None

    def _collect_chunk(self,sim):
        self.scores.sync_physical(sim)
        writer=self.active_writer
        if writer is None:raise RuntimeError('Physical stream has no active durable writer')
        newly=[]
        for req in sim.requests:
            if req.lifecycle_status != 'ACTIVE' and not getattr(req,'_p4_archived',False):
                writer.append(req,self.scores.failure_penalty_seconds)
                req._p4_archived=True
            if req.lifecycle_status != 'ACTIVE' and req.deadline <= sim.now+1e-9:
                newly.append(req.id)
        for rid in newly:
            sim.requests.retire(rid,sim.now)
        self.max_retained_requests=max(self.max_retained_requests,sim.requests.retained_count)
        # Do NOT settle resources at each 24s archival boundary: doing so
        # changes floating-point summation order relative to the full exact
        # event sequence. Full work conservation is checked by P1 at macro end.

    def step_macro(self,arrivals,**kwargs):
        if self.active_writer is not None:
            raise RuntimeError('Cannot nest an active physical archive')
        # The archive writer is opened before advancing physical time, and a
        # completed archive becomes visible only after P1 commits its scoring.
        writer=PhysicalRequestArchive(self.archive_root,self.period)
        self.active_writer=writer
        self.sim.on_stream_boundary=self._collect_chunk
        try:
            result=super().step_macro(arrivals,**kwargs)
            self._collect_chunk(self.sim)
            record=writer.commit()
            self.archive_manifest.append(record)
            result['meta']['request_archive']=record
            result['meta']['retained_request_objects']=self.sim.requests.retained_count
            result['meta']['max_retained_objects']=self.max_retained_requests
            return result
        except BaseException:
            writer.abort()
            self.failed=True
            raise
        finally:
            self.sim.on_stream_boundary=None
            self.active_writer=None

    def checkpoint(self,*,external_fingerprint):
        # The P4 snapshot restores StreamingFastPeriodSimulator, not the P7
        # stage-version mapping/reservoir. Until P7's state is serialized
        # atomically, resuming would silently lose live cross-period S credit.
        if hasattr(self.sim, 'stage_reservoir'):
            raise RuntimeError('P7 online-stage replay checkpoint is not yet supported; '
                               'refusing to lose pending cross-period stage credit')
        if self.active_writer is not None:
            raise RuntimeError('Cannot checkpoint in the middle of a physical step')
        bundle=super().checkpoint(external_fingerprint=external_fingerprint)
        bundle['payload']['p4_streaming']=dict(
            schema='p4-bounded-runner-v1',chunk_seconds=self.sim.stream_chunk_seconds,
            archive_manifest=list(self.archive_manifest),
            max_retained_requests=self.max_retained_requests,
            p99_bins=self.scores.bins)
        bundle['sha256']=digest(bundle['payload'])
        return bundle

    @classmethod
    def from_checkpoint(cls,bundle,env,scheduler,*,archive_root,external_fingerprint,
                        scheduler_identity,environment_identity):
        if bundle.get('sha256')!=digest(bundle.get('payload')):
            raise ValueError('Macro checkpoint SHA256 mismatch')
        state=bundle['payload']
        p4=state.get('p4_streaming')
        if not p4 or p4.get('schema')!='p4-bounded-runner-v1' or state.get('version')!=BUNDLE_VERSION:
            raise ValueError('Not an opt-in P4 macro bundle')
        if (state['external_fingerprint']!=external_fingerprint or
            state['scheduler_identity']!=scheduler_identity or
            state['environment_identity']!=environment_identity):
            raise ValueError('P4 checkpoint identity mismatch')
        for archive in p4['archive_manifest']:
            verify_archive(archive_root,archive)
        sim=physical_restore(state['physical'],env,scheduler,
                             external_fingerprint=external_fingerprint)
        if not isinstance(sim,StreamingFastPeriodSimulator):
            raise ValueError('P4 physical sparse snapshot restore failed')
        if demand_state_contract(sim.env.w)!=state['demand_state_sha256']:
            raise ValueError('P4 demand/RNG fingerprint mismatch')
        runner=cls(sim,archive_root=archive_root,scheduler_identity=scheduler_identity,
                   environment_identity=environment_identity,
                   initial_period=state['period'],macro_seconds=state['macro_seconds'],
                   chunk_seconds=p4['chunk_seconds'],hist_bins=p4['p99_bins'])
        runner.scores=StreamingMacroRewardAccountant.from_state(state['accounting'])
        runner.costs=MacroCostLedger.from_state(state['costs'])
        runner.archive_manifest=list(p4['archive_manifest'])
        runner.tapes=list(state['tapes'])
        runner.max_retained_requests=int(p4['max_retained_requests'])
        if runner.scores.request_cursor!=len(sim.requests):
            raise ValueError('P4 request cursor misaligned with sparse state')
        if set(runner.scores.pending)!={r.id for r in sim.requests if r.lifecycle_status=='ACTIVE'}:
            raise ValueError('P4 pending request ownership incompatible with snapshot')
        if abs(runner.costs.cursor-sim.now)>TOL:
            raise ValueError('P4 fee clock mismatch')
        return runner
