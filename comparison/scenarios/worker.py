"""One immutable environment/model/method per OS process; finite evaluation only."""
from collections import Counter
import gzip
import json
from pathlib import Path
import time
import numpy as np
import torch
from edge_joint import runtime as core,physical_checkpoint as physical
from edge_joint.runtime_io import file_lock
from edge_d._engine.edge_rl.agents import SchedulingAgent as OriginalS
from comparison.readonly_evaluation import (SchedulingAudit,ReadOnlyLearners,ReadOnlyScheduler,
        load_frozen,module_flags,evaluation_adapters,forbid_external_writes,REPO)
from comparison.deterministic_scheduling.method import CurrentWork,estimates
from .environment import WorldFactory,runtime_identity
from .registry import verify_execution
from . import state_io


class Decisions:
    """Bounded in-memory buffer, compressed audit records; no future outcomes."""
    def __init__(self):
        self.count=0;self.buffer=[];self.q=None;self.scores=None
        self.q_summary=dict(decisions=0,disagree_with_work_estimator=0,q_gap_sum=0.,estimated_regret_sum=0.)
    def __len__(self):return self.count
    def append(self,row):
        scores=row['estimates'] or self.scores
        best=min(scores,key=lambda r:(r[-1],r[0]))[0]
        costs={r[0]:r[-1] for r in scores};q=self.q
        item={k:row[k] for k in ('request','user','service','stage','stage_index','time','source','node','legal')}
        item.update(estimated_best=best,chosen_estimate=costs[row['node']],minimum_estimate=costs[best])
        if q is not None:
            item['legal_Q']=[[n,q[n]] for n in row['legal']]
            self.q_summary['decisions']+=1
            self.q_summary['disagree_with_work_estimator']+=row['node']!=best
            self.q_summary['q_gap_sum']+=q[row['node']]-q[best]
            self.q_summary['estimated_regret_sum']+=costs[row['node']]-costs[best]
        else:item['legal_time_estimates']=scores
        # Predeclared 1/64 causal state sample; all actual selections are retained.
        if self.count%64==0 and row['current_work'] is not None:item['current_work']=row['current_work']
        self.buffer.append(item);self.count+=1
    def flush(self,path):
        if not self.buffer:return
        with gzip.open(path,'at',encoding='utf8') as f:
            for row in self.buffer:f.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
        self.buffer.clear()


class AuditedScheduler(ReadOnlyScheduler):
    def team_q(self,x,target=False):
        q=self.original.team_q(x,target)
        self.audit.records.q=q.detach().cpu().numpy()[0].tolist()
        return q
    def scheduler(self,rng,epsilon=0.):
        assert epsilon==0
        base=OriginalS.scheduler(self,rng,0.) if self.audit.method=='proposed' else None
        def select(obs,mask):
            if self.audit.method=='proposed':
                sim,r=self.audit.current;k=sim.c.services[r.arrival.service][r.index]
                state=CurrentWork(tuple(float(x.capacity) for x in sim.cpu),
                    tuple(float(x.outstanding()) for x in sim.cpu),tuple(float(x) for x in sim.inflight_cpu),
                    tuple(float(x.capacity) for x in sim.wired),tuple(float(x.outstanding()) for x in sim.wired),
                    tuple(tuple(int(x) for x in route) for route in sim.w.routes[r.source]),
                    float(sim.w.stages[k,0]),float(sim.w.stages[k,1]))
                self.audit.records.scores=estimates(state,mask)
            return self.audit.select(obs,mask,base)
        return select


def attempts(path):
    if not path.exists():return []
    return [json.loads(line) for line in path.read_text(encoding='utf8').splitlines()]


def finalize(root,job,s,p,L,before,flags,source,elapsed):
    sim=s['sim'];assert s['next_period']==169 and sim.now==4040.
    core.attach_real_completions(s['rows'],sim)
    z=physical.settled_result(s,job['id']);z['protocol']=core.fp(p)
    audit=s['L'].s.audit
    assert len(audit.records)==sim.decisions and audit.network_calls==(sim.decisions if job['method']=='proposed' else 0)
    assert core.digest_state(L.state())==before and module_flags(L)==flags
    assert core.sha(source)==p['models'][str(job['seed'])]['sha256']
    ledger=[[r.id,int(r.arrival.user),r.arrival.time,int(r.arrival.service),int(r.arrival.access)] for r in sim.requests]
    with gzip.open(root/'request_identity.json.gz','wt',encoding='utf8') as f:json.dump(ledger,f,separators=(',',':'))
    with gzip.open(root/'complete_result.json.gz','wt',encoding='utf8') as f:json.dump(z,f,separators=(',',':'),allow_nan=False)
    records=attempts(root/'attempts.jsonl');assert sum(r['start'] for r in records)==168
    assert [r['period'] for r in records if r['start']]==list(range(1,169))
    assert [r['period'] for r in records if not r['start']]==list(range(1,169))
    m=z['metrics'];delays=[r.finish-r.arrival.time for r in sim.requests if r.finish is not None]
    m['completed_p95']=float(np.quantile(delays,.95)) if delays else None
    rows=[]
    for row in s['rows']:
        item={k:row[k] for k in ('period','start','end','reward_raw','requests','completed','censored','drops','e2e_completed','e2e_penalized',
                'true_completed','true_completed_sum','holding_cost','switch_cost','action','active_matrix','candidate_matrix',
                't_action','q_centered','backlog_out','demand_rate','lifecycle','stage_replicas','dispatch_stage_node','ram_ssd_used')}
        item.update(penalized_delay_sum=sum(row['penalized_delays']),cpu_work=sum(v['work_pending'] for v in row['cpu']),
                    wired_work=sum(v['work_pending'] for v in row['wired']),
                    cpu_max_utilization=max(v['utilization'] for v in row['cpu']),wired_max_utilization=max(v['utilization'] for v in row['wired']))
        rows.append(item)
    summary=dict(job=job,complete=True,physical_gs=168,physical_seconds=4040,tail_seconds=8,
        source_sha256=core.sha(source),learning_before=before,learning_after=core.digest_state(L.state()),
        learning_counts=L.counts(),new_gradients=0,model_flags_unchanged=module_flags(L)==flags,
        request_identity=core.fp(ledger),requests=len(ledger),plan_identity=s['e'].w.user_plan.identity,
        legal_actions=len(audit.records),S_forward_calls=audit.network_calls,
        q_diagnostics=audit.records.q_summary,metrics=m,rows=rows,
        resource_max_error=core.verify_work(s['rows']),capacity_max_error=max(r.max_capacity_error for r in sim.resources),
        seconds=elapsed,execution_hash=s['execution_hash'])
    core.write(root/'summary.json',summary)
    core.write(root/'receipt.json',dict(status='complete',summary_sha256=core.sha(root/'summary.json'),
        request_file_sha256=core.sha(root/'request_identity.json.gz'),decisions_sha256=core.sha(root/'decisions.jsonl.gz'),
        checkpoint_sha256=core.sha(root/'state.pkl'),execution_hash=s['execution_hash'],physical_gs=168,new_gradients=0))
    return summary


def run(root,job_id):
    manifest=verify_execution(root);p=core.read(root/'protocol.json')
    job=next(j for j in manifest['jobs'] if j['id']==job_id);assert job['feasible']
    folder=root/'jobs'/job_id;folder.mkdir(parents=True,exist_ok=True)
    with file_lock(folder/'worker.lock'):
        if (folder/'receipt.json').exists():
            r=core.read(folder/'receipt.json');assert r['summary_sha256']==core.sha(folder/'summary.json')
            assert r['execution_hash']==core.sha(root/'execution_manifest.json');return
        assert not (folder/'failure.json').exists(),'Engineering failure requires audit; no automatic restart'
        torch.set_num_threads(1)
        L,source=load_frozen(p,job['seed'],folder);before=core.digest_state(L.state());flags=module_flags(L)
        point=next(x for x in p['environments'] if x['key']==job['environment'])
        core.world=WorldFactory(folder,point['factors']);physical.ROOT=folder
        existing=attempts(folder/'attempts.jsonl');tick=time.perf_counter()
        if (folder/'state.pkl').exists():
            s=state_io.load(folder/'state.pkl',p,L);audit=s['L'].s.audit
            assert s['execution_hash']==core.sha(root/'execution_manifest.json')
            assert s['next_period']-1==sum(x['start'] for x in existing)==sum(not x['start'] for x in existing)
            assert s['decision_bytes']==(folder/'decisions.jsonl.gz').stat().st_size
        else:
            assert not existing,'Attempted physical work without committed checkpoint; do not replay'
            audit=SchedulingAudit(job['method']);audit.records=Decisions()
            proxy=ReadOnlyLearners(L,audit);proxy.s=AuditedScheduler(L.s,audit)
            s=physical.initial(p,proxy,p['cases'][str(job['seed'])]);s['execution_hash']=core.sha(root/'execution_manifest.json')
            core.write(folder/'effective_runtime.json',runtime_identity(s['e']))
        counted=sum(r['start'] for r in existing)
        def charge(name,period,start,tail,**data):
            nonlocal counted
            if start:
                assert counted<168 and period==counted+1;counted+=1
            with (folder/'attempts.jsonl').open('a',encoding='utf8') as f:
                f.write(json.dumps(dict(period=period,start=start,tail=tail,time=core.now().isoformat(),**data),separators=(',',':'))+'\n');f.flush()
        physical.charge=charge
        def no_gradient(*args,**kwargs):raise AssertionError('Evaluation attempted gradient update')
        physical.record_gradient=no_gradient
        # Publication is an IO callback, not event/reward logic. Preserve all raw
        # rows in the complete checkpoint; avoid rewriting a growing full JSON
        # ledger at every eight-step boundary. Final raw results are compressed.
        physical.publish_result=lambda name,z,protocol:core.write(folder/'latest_metrics.json',dict(next_period=z['physical_next_period'],metrics=z['metrics']))
        def checkpoint(_path,state,protocol):
            audit.records.flush(folder/'decisions.jsonl.gz')
            state['decision_bytes']=(folder/'decisions.jsonl.gz').stat().st_size
            state_io.save(folder/'state.pkl',state,protocol,L)
            core.write(folder/'progress.json',dict(next_period=state['next_period'],completed=state['next_period']-1,
                attempted=counted,time=core.now().isoformat(),elapsed=time.perf_counter()-tick,updates=0))
        physical.save_state=checkpoint
        forbid_external_writes(folder)
        try:
            while s['next_period']<=168:
                if (root/'PAUSE_REQUESTED').exists():return
                end=min(168,((s['next_period']-1)//8+1)*8)
                with evaluation_adapters(audit,L):
                    physical.execute(p,s,job_id,end,train=False)
                assert core.digest_state(L.state())==before
                if end==8:
                    # Exercise a REAL continuous-state roundtrip, without replaying
                    # a single GS or pretending an 8-step endpoint is terminal.
                    expected=physical.identity(s)
                    restored=state_io.load(folder/'state.pkl',p,L)
                    assert physical.identity(restored)==expected
                    s=restored;audit=s['L'].s.audit
                    core.write(folder/'restore_at_8.json',dict(passed=True,identity=expected,new_gs=0,new_gradients=0))
            finalize(folder,job,s,p,L,before,flags,source,s['seconds'])
        except BaseException as exc:
            import traceback
            core.write(folder/'failure.json',dict(error=repr(exc),traceback=traceback.format_exc(),attempted=counted,
                next_period=s['next_period'],source_sha256=core.sha(source),learning_before=before,learning_after=core.digest_state(L.state())))
            raise
