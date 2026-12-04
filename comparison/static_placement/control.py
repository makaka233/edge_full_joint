"""Static-only outer control; original episode, Simulator, KKT and scoring reused."""
from collections import Counter
from contextlib import contextmanager
from dataclasses import replace
import gzip,json,time
import numpy as np
import torch
from edge_joint import adaptive_training as at,timing_physics as tp,runtime as core,physical_checkpoint as physical
from edge_joint.runtime_io import file_lock
from comparison.readonly_evaluation import (load_frozen,ReadOnlyLearners,SchedulingAudit,
    evaluation_adapters,module_flags,forbid_external_writes,REPO)
from comparison.scenarios.environment import WorldFactory,runtime_identity
from comparison.scenarios import state_io
from .constraints import Constraints


class ActionLog:
    def __init__(self):self.count=0;self.buffer=[];self.stage_nodes=Counter()
    def __len__(self):return self.count
    def append(self,r):
        self.buffer.append({k:v for k,v in r.items() if k not in ('estimates','current_work')})
        self.stage_nodes[r['stage'],r['node']]+=1;self.count+=1
    def flush(self,path):
        if not self.buffer:return
        with gzip.open(path,'at',encoding='utf8') as f:
            for r in self.buffer:f.write(json.dumps(r,separators=(',',':'))+'\n')
        self.buffer.clear()


class ForbiddenActor:
    def __getattr__(self,name):raise AssertionError('Static control attempted D: '+name)
    def __call__(self,*a,**k):raise AssertionError('Static control attempted D inference')


def unused_value(_):
    # Production episode asks for an unused value even with recorded actions.
    # No model, policy, optimizer or learned timing decision is constructed here.
    return torch.tensor(0.),torch.tensor(0.)


@contextmanager
def guards(L,audit):
    def forbidden(*a,**k):raise AssertionError('D/T/V network called in static-only evaluation')
    hooks=[m.register_forward_pre_hook(forbidden) for m in (L.d,L.gate,L.t.online,L.t.target)]
    try:
        with evaluation_adapters(audit,L):yield
    finally:
        for h in hooks:h.remove()


def initial(e,L,case,matrix):
    audit=SchedulingAudit('proposed');audit.records=ActionLog();proxy=ReadOnlyLearners(L,audit)
    return dict(e=e,sim=None,L=proxy,ctx=tp.context(),prepared=None,case=case,
                matrix=np.asarray(matrix,bool),rows=[],cohorts=[],next_period=1,seconds=0.,
                runtime=runtime_identity(e),D_calls=0,T_calls=0,GASS_runtime_calls=0)


def one_step(s):
    p=s['next_period'];e=s['e'];L=s['L'];c=s['case'];sim=s['sim'];holder=[]
    # d_observation controls unused D-only feature logging, not S or physics.
    cfg=replace(L.cfg,periods=p,freeze_ds=True,d_observation='original')
    matrices=[s['matrix']]+[None]*(p-1)
    def boundary(env,physical,period,phase):
        if phase=='end':holder.append(physical)
    def factory(*a,**kw):
        kw['observe_placement']=True  # preserve original physical audit bookkeeping
        return tp.ForkableMeasuredSimulator(*a,**kw)
    first=0 if sim is None else len(sim.requests);before_count=len(L.s.audit.records)
    before_dispatch=L.s.audit.records.stage_nodes.copy()
    rows=at.episode(cfg,e,ForbiddenActor(),L.s,unused_value,c['scene'],c['split'],c['index']+1,
        mode='keep',recorded_matrices=matrices,continuation=(p-1,sim) if sim is not None else None,
        control=at.RolloutControl(environment_seed=c['population'],sample_d=False,epsilon=0,
                                 fixed_decoder_key=c['decoder']),
        boundary=boundary,profile=True,simulator_factory=factory,finalize=p==168)[0]
    assert len(rows)==1;sim=holder[0];row=rows[0];cohort=sim.requests[first:]
    if s['rows']:tp.settle(e,s['rows'][-1],s['cohorts'][-1])
    if p==168:tp.settle(e,row,cohort)
    assert np.array_equal(sim.deployment,s['matrix'])
    assert row['action']==('BOOTSTRAP' if p==1 else 'KEEP') and (p==1 or row['switch_cost']==0)
    assert row['d_latent'] is None and 'placement_observation' not in row
    counts=L.s.audit.records.stage_nodes-before_dispatch
    row.update(stage_replicas=sim.deployment.sum(1).tolist(),dispatch_stage_node=[[k,n,v] for (k,n),v in sorted(counts.items())],
        actual_S_actions=len(L.s.audit.records)-before_count,static_deployment=True,
        GASS_calls=0,D_candidate_calls=0,T_inferences=0)
    s['rows'].append(row);s['cohorts'].append(cohort);s.update(sim=sim,next_period=p+1)
    core.verify_work(s['rows'][-1:]);assert sim.now==p*24+(8 if p==168 else 0)
    if p>1:assert np.isfinite(s['rows'][-2]['reward_raw'])
    if p==168:assert np.isfinite(row['reward_raw'])
    return row


def run(root,p,seed,end):
    folder=root/f'jobs/seed{seed}';folder.mkdir(parents=True,exist_ok=True)
    with file_lock(folder/'worker.lock'):
        if (folder/'receipt.json').exists():return
        assert not (folder/'failure.json').exists(),'No automatic retries after an engineering failure'
        torch.set_num_threads(1);L,source=load_frozen(p,seed,folder)
        before=core.digest_state(L.state());flags=module_flags(L);counts=L.counts()
        solution_file=root/f'solutions/baseline/seed{seed}/solution.json';sol=core.read(solution_file)
        assert core.sha(solution_file)==p['solutions'][str(seed)]
        attempts_file=folder/'attempts.jsonl'
        records=[json.loads(line) for line in attempts_file.read_text().splitlines()] if attempts_file.exists() else []
        attempted=sum(r['start'] for r in records)
        if (folder/'state.pkl').exists():
            s=state_io.load(folder/'state.pkl',p,L)
            assert s['next_period']-1==attempted==sum(not r['start'] for r in records)
            assert s['decision_bytes']==(folder/'scheduling.jsonl.gz').stat().st_size
            assert np.array_equal(s['matrix'],sol['matrix'])
            core.write(folder/f'restored_at_{s["next_period"]-1}.json',dict(passed=True,physical_identity=physical.identity(s),extra_gs=0))
        else:
            assert not records
            e=WorldFactory(folder,p['factors'])(p['cases'][str(seed)],p['candidate'])
            s=initial(e,L,p['cases'][str(seed)],sol['matrix'])
            assert Constraints(e.spec,e.capacity).legal(s['matrix'])
            core.write(folder/'effective_runtime.json',s['runtime'])
        assert core.digest_state(L.state())==before
        audit=s['L'].s.audit;forbid_external_writes(folder)
        tick=time.perf_counter()
        try:
            while s['next_period']<=end:
                if (root/'PAUSE_REQUESTED').exists():break
                with guards(L,audit):
                    for _ in range(min(8,end-s['next_period']+1)):
                        period=s['next_period'];assert attempted<168 and period==attempted+1
                        attempted+=1;core.append(attempts_file,dict(period=period,start=True,time=core.now().isoformat(),tail=8 if period==168 else 0))
                        t=time.perf_counter();one_step(s)
                        elapsed=time.perf_counter()-t;s['seconds']+=elapsed
                        core.append(attempts_file,dict(period=period,start=False,time=core.now().isoformat(),seconds=elapsed))
                assert core.digest_state(L.state())==before and flags==module_flags(L) and counts==L.counts()
                audit.records.flush(folder/'scheduling.jsonl.gz')
                s['decision_bytes']=(folder/'scheduling.jsonl.gz').stat().st_size
                state_io.save(folder/'state.pkl',s,p,L)
                core.write(folder/'progress.json',dict(finished=s['next_period']-1,attempted=attempted,seconds=s['seconds'],
                    current_wall=time.perf_counter()-tick,updates=0,S_actions=len(audit.records),D_calls=0,T_calls=0,
                    matrix_unchanged=True,time=core.now().isoformat()))
            # At the first safety checkpoint, round-trip the entire live graph.
            if s['next_period']==9:
                restored=state_io.load(folder/'state.pkl',p,L);assert physical.identity(restored)==physical.identity(s)
                core.write(folder/'first8_passed.json',dict(passed=True,extra_gs=0,updates=0,
                    S_actions=len(audit.records),D_calls=0,T_calls=0,GASS_reoptimization_calls=0,
                    matrix_unchanged=True,resource_error=core.verify_work(s['rows'])))
            if s['next_period']!=169:return
            ledger=core.attach_real_completions(s['rows'],s['sim'])
            metrics=core.statistics(s['rows'],ledger,s['sim'].active_requests)
            delays=[r.finish-r.arrival.time for r in s['sim'].requests if r.finish is not None]
            metrics['completed_p95']=float(np.quantile(delays,.95)) if delays else None
            metrics['completion_rate']=metrics['completed']/metrics['requests']
            assert metrics['switch']==0 and metrics['changes']==0
            trace=[[r.id,int(r.arrival.user),r.arrival.time,int(r.arrival.service),int(r.arrival.access)] for r in s['sim'].requests]
            assert len(audit.records)==audit.network_calls==s['sim'].decisions
            assert core.sha(source)==p['models'][str(seed)]['sha256'] and core.digest_state(L.state())==before
            z=dict(seed=seed,case=s['case'],metrics=metrics,rows=s['rows'],ledger=ledger,physical_gs=168,
                physical_seconds=s['sim'].now,tail_seconds=8,source_sha256=core.sha(source),
                learning_before=before,learning_after=core.digest_state(L.state()),learning_counts=counts,new_gradients=0,
                GASS_optimization_jobs=1,GASS_replications=p['budget']['replications'],GASS_runtime_calls=0,
                D_candidate_calls=0,T_network_calls=0,S_calls=len(audit.records),matrix=s['matrix'].astype(int).tolist(),
                solution_sha256=core.sha(solution_file),resource_audit=Constraints(s['e'].spec,s['e'].capacity).audit(s['matrix']),
                request_identity=core.fp(trace),plan_identity=s['e'].w.user_plan.identity,
                resource_max_error=core.verify_work(s['rows']),capacity_max_error=max(r.max_capacity_error for r in s['sim'].resources),
                actual_terminal_cpu_work=sum(r.outstanding() for r in s['sim'].cpu),
                actual_terminal_wired_work=sum(r.outstanding() for r in s['sim'].wired),
                seconds=s['seconds'],complete=True,protocol=core.fp(p))
            with gzip.open(folder/'complete_result.json.gz','wt',encoding='utf8') as f:json.dump(z,f,separators=(',',':'),allow_nan=False)
            with gzip.open(folder/'request_identity.json.gz','wt',encoding='utf8') as f:json.dump(trace,f,separators=(',',':'))
            light={k:v for k,v in z.items() if k not in ('rows','ledger')}
            omit={'completed_delays','penalized_delays','censored_requests','arriving_users'}
            light['rows']=[{**{k:v for k,v in r.items() if k not in omit},'penalized_delay_sum':sum(r['penalized_delays'])} for r in z['rows']]
            core.write(folder/'summary.json',light)
            core.write(folder/'receipt.json',dict(physical_gs=168,new_gradients=0,protocol=core.fp(p),
                summary_sha256=core.sha(folder/'summary.json'),checkpoint_sha256=core.sha(folder/'state.pkl'),
                request_sha256=core.sha(folder/'request_identity.json.gz'),scheduling_sha256=core.sha(folder/'scheduling.jsonl.gz')))
        except BaseException as exc:
            import traceback
            core.write(folder/'failure.json',dict(error=repr(exc),traceback=traceback.format_exc(),attempted=attempted,
                next_period=s['next_period'],new_gradients=0,learning_before=before,learning_after=core.digest_state(L.state())))
            raise
