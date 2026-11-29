"""Bounded EXP093 environment calibration; uses the established event engine."""
import sys
from pathlib import Path
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
from dataclasses import asdict, dataclass, replace
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
import os
import subprocess
import time
import traceback
import numpy as np
import torch
from scripts import exp081_run as old
from scripts.exp060_run import StructuredConfig
from scripts.exp084_run import ForkableMeasuredSimulator
from scripts.exp027_cases import fork
from scripts.exp090_run import statistics
from edge_d.calibrated_demand import make_calibrated_world
from edge_d.world import stable_seed
from edge_joint.adaptive_training import components, episode, load_model, decode_placement, matrix_hex, request_metrics, RolloutControl
from edge_joint.adaptive_physics import capacity_ok, solo_delay_bounds
from edge_joint.adaptive_storage import RunFiles, run_lock

ROOT=Path('runs/results/EXP093')
RESEARCH=Path('research/EXP093')
CONFIG=Path('configs/exp093_environment.json')
SEEDS=(20261113,20261117)


def now(): return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')
def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(v,ensure_ascii=False,separators=(',',':'),allow_nan=False),encoding='utf-8')
    # Windows readers may briefly hold the destination without FILE_SHARE_DELETE.
    # Retry the SAME fully written content; never rerun physical work/updates.
    for attempt in range(21):
        try:os.replace(q,p);break
        except PermissionError:
            if attempt==20:raise
            time.sleep(.05)
def digest(p): return sha256(Path(p).read_bytes()).hexdigest()
def fp(v): return sha256(json.dumps(v,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def key(*v): return stable_seed('EXP093-v1',*v)


@dataclass(frozen=True)
class JointConfig(StructuredConfig):
    freeze_s: bool=False
    fixed_decoder_field: bool=True


def base(): return read(old.EXP043/'protocol.json')['plan']
def settings(seed): return JointConfig(**asdict(old.settings(base(),seed,'B')))
def world(case,candidate,diagnostic=None):
    return make_calibrated_world(case['population'],case['scene'],case.get('split','holdout'),
        spec=read(CONFIG),candidate=candidate,profile=old.workload(base()['workload']),diagnostic=diagnostic)


def dependencies():
    paths=[CONFIG,Path('edge_d/calibrated_demand.py'),Path('edge_d/long_demand.py'),
           Path('comparison/monolithic_service/environment.py'),Path('scripts/exp027_cases.py')]
    for directory in ('edge_joint','edge_d/_engine','edge_d'):
        paths.extend(Path(directory).rglob('*.py'))
    paths.extend([Path('configs/world.json'),Path('configs/experiment.json'),Path('comparison/edge_inference_profile.json')])
    return {str(p).replace('\\','/'):digest(p) for p in sorted(set(paths))}


def register():
    spec=read(CONFIG);cases=[]
    for cand in spec['candidates']:
        for seed in SEEDS:
            for fam in spec['calibration']['families']:
                cases.append(dict(id=f"{cand['id']}.{seed}.{fam}",candidate=cand['id'],seed=seed,family=fam,
                    population=key('calibration',seed,fam,'population'),scene=key('calibration',seed,fam,'scene'),
                    decoder=key('calibration',seed,fam,'decoder'),split='holdout'))
    models={str(s):dict(path=str(old.ROOT/f'seed{s}/last.pt'),sha256=digest(old.ROOT/f'seed{s}/last.pt')) for s in SEEDS}
    for s in SEEDS:
        proof=read(old.ROOT/f'seed{s}/proof.json')
        assert proof['gs']==5040 and proof['models']['last']==models[str(s)]['sha256']
    contract=dict(version='EXP093-v1',config=spec,cases=cases,models=models,dependencies=dependencies(),
        config_sha256=digest(CONFIG),protocol_sha256=digest(RESEARCH/'PROTOCOL.md'),
        training_settings={str(s):asdict(settings(s)) for s in SEEDS})
    path=ROOT/'contract.json'
    if path.exists():
        assert read(path)['contract']==contract,'Registered environment/protocol/model identity changed'
    else:write(path,dict(contract=contract,source=old.source(),registered_at=now()))
    return contract


def models(seed):
    cfg=settings(seed);d,s,_,_,g,_=components(cfg)
    m=old.read_checkpoint(old.ROOT/f'seed{seed}/last.pt');load_model(m,d,s,g)
    s.target.load_state_dict(m['s_online'])
    return replace(cfg,freeze_ds=True),d,s,g


def hashes(d,s): return {n:old.weights_digest(v.state_dict()) for n,v in [('D',d),('S_online',s.online),('S_target',s.target)]}


def budget():
    path=ROOT/'budget.json'
    return read(path) if path.exists() else dict(calibration=dict(attempted_gs=0,completed_gs=0,tail_seconds_attempted=0,events=0,active_seconds=0),formal=dict(active_seconds=0),attempts=[])


def charge_start(run,p,tail=False):
    b=budget();c=b['calibration'];limit=read(CONFIG)['calibration']['physical_gs_limit']
    if c['attempted_gs']>=limit:raise RuntimeError('Calibration physical budget exhausted')
    c['attempted_gs']+=1
    if tail:c['tail_seconds_attempted']+=8
    write(ROOT/'budget.json',b);write(ROOT/'progress.json',dict(at=now(),pid=os.getpid(),stage='calibration',run=run,period=p,attempted_gs=c['attempted_gs']))


def charge_end(events):
    b=budget();b['calibration']['completed_gs']+=1;b['calibration']['events']+=events;write(ROOT/'budget.json',b)


def physical_state(e,sim):
    return fp(dict(snapshot=sim.snapshot(),macro=e.w.audit_state(),demand=e.w.node_demand().tolist(),
        residuals={k:np.asarray(v).tolist() for k,v in e.w.residuals.items()},
        center=e.w.center_rng.bit_generator.state,noise=e.w.noise_rng.bit_generator.state,
        requests=[(r.id,r.arrival.time,r.arrival.user,r.arrival.service,r.finish) for r in sim.requests]))


def score_full(rows,sim,env):
    # Re-score ALL cohorts against their own original absolute deadline.
    out=deepcopy(rows)
    for r in out:
        cohort=[q for q in sim.requests if r['start']<=q.arrival.time<r['end']]
        r.update(request_metrics(cohort,r['end']+env.tail,env.failure_penalty))
        r['reward_raw']=r['reward_net']=-(env.cost['delay_weight']*(r['e2e_penalized'] or 0)+r['holding_cost']+r['switch_cost'])
        r['score_deadline']=r['end']+env.tail
    ledger=[dict(id=r.id,arrival=r.arrival.time,service=r.arrival.service,access=r.arrival.access,finish=r.finish) for r in sim.requests]
    return out,ledger


def subset(rows,ledger,lo,hi):
    selected=[r for r in rows if lo<=r['period']<=hi]
    qs=[q for q in ledger if (lo-1)*24<=q['arrival']<hi*24]
    m=statistics(selected,qs,terminal=None)
    m['terminal']=selected[-1].get('residual_requests')
    m['holding_intervals']['actual_changes_per_day']=m['changes']/(len(selected)/12)
    return m


def calibration_worker(case_id, *, registered_case=None, frozen_model=None, formal=False):
    torch.set_num_threads(1)
    contract=register();case=registered_case or next(c for c in contract['cases'] if c['id']==case_id)
    spec=contract['config'];cand=next(c for c in spec['candidates'] if c['id']==case['candidate'])
    destination=ROOT/f'{"diagnostic" if formal else "calibration"}/{case_id}.json'
    identity=fp(dict(contract=fp(contract),case=case,model=None if frozen_model is None else hashes(frozen_model[1],frozen_model[2])))
    # Preserve the original calibration identity already registered/executed.
    if not formal:identity=fp(dict(contract=fp(contract),case=case))
    if destination.exists():assert read(destination)['identity']==identity;return
    cfg,d,s,g=frozen_model or models(case['seed']);wh=hashes(d,s);cfg=replace(cfg,periods=12)
    ticks={}
    def begin(run,p,sim,tail=False):
        if not formal:charge_start(run,p,tail);return
        from scripts.exp093_learning import write_event
        ticks[(run,p)]=time.perf_counter();write_event('diagnostic',run,p,'start',tail_seconds=8 if tail else 0)
    def end(run,p,events):
        if not formal:charge_end(events);return
        from scripts.exp093_learning import write_event
        write_event('diagnostic',run,p,'end',seconds=time.perf_counter()-ticks[(run,p)],events=events)
    diag={**spec['calibration'],'family':case['family']}
    e=world(case,cand,diag);holder={};started=time.perf_counter();event_open={}
    def boundary(env,sim,p,phase):
        if phase=='start':
            begin(case_id+'.prefix',p,sim);event_open[p]=sim.events if sim else 0
        else:
            end(case_id+'.prefix',p,sim.events-event_open[p]);holder['sim']=sim
    control=RolloutControl(environment_seed=case['population'],sample_d=False,epsilon=0,fixed_decoder_key=case['decoder'])
    with torch.no_grad():
        prefix=episode(cfg,e,d,s,g,case['scene'],'holdout',0,control=control,
            timing_policy=lambda *args:False,boundary=boundary,profile=True,finalize=False,
            simulator_factory=ForkableMeasuredSimulator)[0]
    sim=holder['sim'];opening=physical_state(e,sim)
    with torch.no_grad():candidate=decode_placement(cfg,e,d(e).numpy(),case['decoder']).matrix
    assert capacity_ok(candidate,e.spec,e.capacity) and candidate.any(1).all()
    old_matrix=sim.deployment.copy();arms={}
    for action in (0,1):
        ee,ss=fork(e,sim);assert physical_state(ee,ss)==opening
        matrices=[None]*36;matrices[12]=candidate if action else None;end_sim={};events={};pressures={}
        def cb(env,physical,p,phase):
            if phase=='start':
                begin(f'{case_id}.{action}',p,physical,tail=p==36);events[p]=physical.events
                demand=env.w.node_demand();work=demand.sum(0)[env.w.stage_service]*env.w.stages[:,0]
                pressures[p]=dict(old=(work/(old_matrix@env.w.nodes[:,0])).tolist(),candidate=(work/(candidate@env.w.nodes[:,0])).tolist(),
                    rate=float(demand.sum()),work=float(demand.sum(0)@env.service_work),by_service=demand.sum(0).tolist())
            else:end(f'{case_id}.{action}',p,physical.events-events[p]);end_sim['sim']=physical
        with torch.no_grad():
            suffix=episode(replace(cfg,periods=36),ee,d,s,g,case['scene'],'holdout',0,
                continuation=(12,ss),recorded_matrices=matrices,control=control,boundary=cb,profile=True,
                simulator_factory=ForkableMeasuredSimulator)[0]
        full,ledger=score_full(prefix+suffix,end_sim['sim'],ee)
        full[-1]['residual_requests']=end_sim['sim'].active_requests
        assert max(r['conservation_error'] for r in full)<1e-6 and max(r['capacity_error'] for r in full)<1e-6
        arms[str(action)]=dict(rows=full,ledger=ledger,full=subset(full,ledger,1,36),prefix=subset(full,ledger,1,12),
            local24h=subset(full,ledger,13,24),local48h=subset(full,ledger,13,36),late24h=subset(full,ledger,25,36),pressure=pressures,
            terminal_work={kind:[x.outstanding() for x in getattr(end_sim['sim'],kind)] for kind in ('cpu','wired','wireless')})
    old.same_flow(arms['0']['rows'],arms['1']['rows'])
    assert physical_state(e,sim)==opening and hashes(d,s)==wh,'Fork mutated original state or weights'
    a,b=(arms[str(i)]['local48h'] for i in (0,1))
    result=dict(identity=identity,case=case,model_hashes=wh,opening_sha256=opening,old=matrix_hex(old_matrix),candidate=matrix_hex(candidate),
        noop=bool(np.array_equal(old_matrix,candidate)),arms=arms,seconds=time.perf_counter()-started,
        absolute_gain=a['task_e2e']-b['task_e2e'],relative_gain=(a['task_e2e']/b['task_e2e']-1),
        local_resource_delta=b['total']-a['total'],new_physical_gs=60,tail_seconds=16,
        source=old.source(),runner_sha256=digest(__file__))
    write(destination,result)
    print(json.dumps(dict(case=case_id,seconds=result['seconds'],K=a['task_e2e'],R=b['task_e2e'],gain=result['absolute_gain']),ensure_ascii=False),flush=True)


def audit_static():
    c=register();out=[]
    for candidate in c['config']['candidates']:
        for seed in SEEDS:
            case=dict(population=key('static',seed,'population'),scene=key('static',seed,'scene'),split='fixed')
            env=world(case,candidate);cfg,d,s,g=models(seed)
            with torch.no_grad():x=decode_placement(cfg,env,d(env).numpy(),key('static',seed,'decoder')).matrix
            lower=solo_delay_bounds(env.w,np.ones_like(x));demand=env.w.node_demand()
            out.append(dict(candidate=candidate['id'],seed=seed,users=env.c.users,node_count=env.N,stages=env.K,
                cpu_total=float(env.w.nodes[:,0].sum()),node_resources=env.c.nodes,stage_resources=env.c.stages,
                services=env.c.services,links=env.c.links,cost=env.cost,tail=env.tail,failure_penalty=env.failure_penalty,
                allocator=env.c.cpu_allocator,reference_work=env.reference_work,
                optimistic_unconstrained_E2E=float(np.sum(demand*lower)/demand.sum()),
                service_uncontended_ranges=[[float(v.min()),float(v.max())] for v in lower.T],
                feasible_matrix=matrix_hex(x),capacity_ok=bool(capacity_ok(x,env.spec,env.capacity)),
                covered=bool(x.any(1).all()),replicas=x.sum(1).tolist(),runtime_rate=float(demand.sum()),
                offered_CU_per_second=float(demand.sum(0)@env.service_work),macro=env.w.audit_state()))
    write(ROOT/'runtime.json',dict(at=now(),rows=out));return out


def run_child(case_id):
    b=budget();remaining=5400-b['calibration']['active_seconds']
    if remaining<=0:raise RuntimeError('Calibration active-time budget exhausted')
    entry=dict(case=case_id,start=now(),status='running',reserved_seconds=remaining)
    b['attempts'].append(entry);write(ROOT/'budget.json',b);index=len(b['attempts'])-1
    log=ROOT/f'logs/{case_id}.log';log.parent.mkdir(parents=True,exist_ok=True);tick=time.perf_counter()
    with log.open('ab') as output:
        process=subprocess.Popen([sys.executable,'-u',str(Path(__file__)),'--phase','worker','--case',case_id],stdout=output,stderr=subprocess.STDOUT)
        try:code=process.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            # Only this explicitly owned child; no descendant workers are spawned.
            process.kill();process.wait();code=-1
    elapsed=time.perf_counter()-tick;b=budget();b['calibration']['active_seconds']+=elapsed
    b['attempts'][index].update(status='complete' if code==0 else 'failed',exit_code=code,elapsed_seconds=elapsed,end=now(),pid=process.pid)
    write(ROOT/'budget.json',b)
    if code:raise RuntimeError(f'Calibration child failed ({code}); see {log}')


def calibration_decision():
    c=register();all_results={p.stem:read(p) for p in (ROOT/'calibration').glob('*.json')};ranking=[]
    for candidate in c['config']['candidates']:
        rows=[all_results[x['id']] for x in c['cases'] if x['candidate']==candidate['id'] and x['id'] in all_results]
        if len(rows)!=6:continue
        stable=[r['arms']['0']['local48h'] for r in rows if r['case']['family']=='stable']
        persistent=[r for r in rows if r['case']['family']=='persistent']
        normal=all(.35<=m['task_e2e']<=.45 and not(m['censored'] or m['dropped'] or m['terminal']) for m in stable)
        useful=[]
        for r in persistent:
            a,b=(r['arms'][str(i)]['local48h'] for i in (0,1))
            useful.append(r['relative_gain']>=.20 and r['absolute_gain']>=.08 and .35<=b['task_e2e']<=.45
                and all(b[k]<=a[k] for k in ('severe','censored','dropped','terminal'))
                and r['arms']['1']['late24h']['task_e2e']<r['arms']['0']['late24h']['task_e2e'])
        ranking.append(dict(candidate=candidate['id'],normal=normal,useful=useful,
            normal_distance=float(np.mean([abs(m['task_e2e']-.4) for m in stable])),eligible=normal and all(useful)))
    eligible=sorted([r for r in ranking if r['eligible']],key=lambda r:(r['normal_distance'],r['candidate']))
    decision=dict(at=now(),complete_cases=len(all_results),expected_cases=18,ranking=ranking,
        selected=eligible[0]['candidate'] if eligible else None,training_started=False)
    write(ROOT/'calibration_decision.json',decision);return decision


def report():
    b=budget();results=[read(p) for p in sorted((ROOT/'calibration').glob('*.json'))]
    decision=read(ROOT/'calibration_decision.json') if (ROOT/'calibration_decision.json').exists() else None
    lines=['# EXP093 原始校准证据','',f'更新：{now()}。已完成校准 {len(results)}/18；本节只报告校准，正式学习状态见报告开头。',
        '这是新环境开发校准，不能称为新D/S已学会或T已通过。完整协议与参数依据见本目录。',
        f'校准决策：{decision}。预算累计：{b["calibration"]}。','',
        '|配置/模型/场景|旧布局后48h E2E(s)|一次更新后 E2E(s)|改善(ms)|K/R相对差|资源费R-K|K/R截尾|',
        '|---|---:|---:|---:|---:|---:|---|']
    for r in results:
        a,z=(r['arms'][str(i)]['local48h'] for i in (0,1))
        lines.append(f'|{r["case"]["id"]}|{a["task_e2e"]:.6f}|{z["task_e2e"]:.6f}|{1000*r["absolute_gain"]:+.3f}|{100*r["relative_gain"]:+.3f}%|{r["local_resource_delta"]:+.6f}|{a["censored"]}/{z["censored"]}|')
    lines+=['','原始每请求延迟、逐槽Reward、队列、完整世界及24/48h统计：runs/results/EXP093/calibration/。所有失败配置保留。',
        '400ms是合成工作负载目标；CU未标定到具体硬件。24s微观窗口不是7200s逐任务全量重放。',
        '代码基线：9c03dc92e533b329a1a3e6ffc23d5e1f782b994c。运行入口：python scripts/exp093_run.py --phase calibrate。']
    (RESEARCH/'AI_RESEARCH_REVIEW.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--phase',choices=['register','calibrate','worker','report','all','pause','learning_worker'],default='all');parser.add_argument('--case')
    parser.add_argument('--job');parser.add_argument('--seed',type=int,default=0);parser.add_argument('--resume',action='store_true')
    args=parser.parse_args();torch.set_num_threads(1)
    if args.phase=='worker':calibration_worker(args.case);return
    if args.phase=='pause':
        (ROOT/'PAUSE_REQUESTED').write_text('User requested safe boundary pause at '+now(),encoding='utf-8');print('Pause requested; no unrelated process is stopped.');return
    if args.phase=='learning_worker':
        if args.job=='timing':
            from scripts.exp093_timing import worker
            worker()
        else:
            from scripts.exp093_learning import worker
            worker(args.job,args.seed)
        return
    with run_lock(RunFiles(ROOT,nested=True)):
        if args.phase=='all':
            from scripts import exp093_pipeline as pipeline
            pipeline.prepare_resume(args.resume);pipeline.all_phases();return
        if args.phase=='report' and (ROOT/'learning_plan.json').exists():
            from scripts import exp093_pipeline as pipeline
            pipeline.curves();pipeline.report(read(ROOT/'status.json')['status'] if (ROOT/'status.json').exists() else 'prepared');return
        try:
            c=register()
            if args.phase=='register':audit_static()
            elif args.phase=='calibrate':
                for case in c['cases']:
                    if args.case and case['id']!=args.case:continue
                    if not (ROOT/f'calibration/{case["id"]}.json').exists():run_child(case['id'])
                    report()
                calibration_decision()
            report()
        except Exception as exc:
            write(ROOT/'error.json',dict(at=now(),error=repr(exc),traceback=traceback.format_exc()));report();raise


if __name__=='__main__':main()
