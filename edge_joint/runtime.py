"""Frozen environment/configuration and unchanged numerical/metric helpers."""
from dataclasses import dataclass, asdict
from pathlib import Path
from datetime import datetime, timezone, timedelta
import hashlib, json, os, time
from hashlib import sha256
import numpy as np
import torch
from edge_d.world import stable_seed
from edge_d.calibrated_demand import make_calibrated_world
FROZEN=Path(__file__).resolve().parents[1]/'configs/frozen'

@dataclass(frozen=True)
class LearningConfig:
    seed: int
    sigma: float = 0.5
    d_lr: float = 0.003
    s_batch: int = 128
    s_updates_per_gs: int = 8
    replay_capacity: int = 25000
    replay_age: int = 128
    warmup_seconds: float = 20.0
    epsilon_steps: int = 512
    periods: int = 8
    period_seconds: float = 24.0
    gamma: float = 0.99
    eval_every: int = 16
    freeze_ds: bool = False
    macro_mode: str = 'learned'
    s_update_timing: str = 'episode'
    d_observation: str = 'original'
    d_diagnostics: bool = False
    d_decoder: str = 'cpu'
    profile_periods: bool = False
    d_advantage_calibration: bool = False
    d_load_conditioned_credit: bool = False
    s_resource_q_prior: bool = False
    s_two_step_watkins: bool = False
    log_physical_work: bool = True
    d_actor: str = 'structured'
    freeze_s: bool = False
    fixed_decoder_field: bool = True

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


def fp(v): return sha256(json.dumps(v,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def physical_state(e,sim):
    return fp(dict(snapshot=sim.snapshot(),macro=e.w.audit_state(),demand=e.w.node_demand().tolist(),
        residuals={k:np.asarray(v).tolist() for k,v in e.w.residuals.items()},
        center=e.w.center_rng.bit_generator.state,noise=e.w.noise_rng.bit_generator.state,
        requests=[(r.id,r.arrival.time,r.arrival.user,r.arrival.service,r.finish) for r in sim.requests]))
def now(): return datetime.now(timezone(timedelta(hours=8)))


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()


def append(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a',encoding='utf8') as f:f.write(json.dumps(value,separators=(',',':'),allow_nan=False)+'\n')
def digest_state(x):
    h=hashlib.sha256()
    def add(v):
        if isinstance(v,torch.Tensor):h.update(str((v.dtype,tuple(v.shape))).encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
        elif isinstance(v,np.ndarray):h.update(str((v.dtype,v.shape)).encode());h.update(v.tobytes())
        elif isinstance(v,dict):
            for k in sorted(v,key=str):add(k);add(v[k])
        elif isinstance(v,(list,tuple)):
            h.update(str(len(v)).encode())
            for z in v:add(z)
        else:h.update(repr(v).encode())
    add(x);return h.hexdigest()
def weights_digest(data):
    h = sha256()
    for k,v in sorted(data.items()):
        a = v.detach().cpu().contiguous().numpy()
        h.update(repr((k,a.dtype.str,a.shape)).encode())
        h.update(a.tobytes())
    return h.hexdigest()
def holding(rows):
    points=[r['period'] for r in rows if r['action']=='BOOTSTRAP' or r['active_matrix']!=r['old_matrix']]
    left_censored=rows[0]['action']!='BOOTSTRAP'
    if not points:points=[rows[0]['period']]
    intervals=[2*(b-a) for a,b in zip(points,points[1:])]
    commands=[r['period'] for r in rows if r['action'] in ('BOOTSTRAP','REDEPLOY')]
    return dict(left_censored=left_censored,complete_count=len(intervals),complete_hours=intervals,median=float(np.median(intervals)) if intervals else None,
        mean=float(np.mean(intervals)) if intervals else None,maximum=max(intervals) if intervals else None,
        fraction_2h=intervals.count(2)/len(intervals) if intervals else None,
        ge24=sum(h>=24 for h in intervals),ge48=sum(h>=48 for h in intervals),ge72=sum(h>=72 for h in intervals),
        right_censored_hours=2*(rows[-1]['period']+1-points[-1]),actual_changes_per_day=(len(points)-1)/14,
        change_periods=points,command_periods=commands,
        command_intervals_hours=[2*(b-a) for a,b in zip(commands,commands[1:])])


def statistics(rows,ledger=None,terminal=None):
    cs=np.concatenate([r['completed_delays'] for r in rows]);ps=np.concatenate([r['penalized_delays'] for r in rows])
    # Old caches have no late completions in these four worlds. Never invent a final ledger.
    if ledger is None:
        real=cs if sum(r['censored'] for r in rows)==0 else None
    else:real=np.array([r['finish']-r['arrival'] for r in ledger if r['finish'] is not None])
    n=sum(r['requests'] for r in rows);changed=sum(r['action']!='BOOTSTRAP' and r['active_matrix']!=r['old_matrix'] for r in rows)
    command=sum(r['action']=='REDEPLOY' for r in rows)
    return dict(requests=n,completed=len(real) if real is not None else None,
        task_e2e=float(np.mean(real)) if real is not None and len(real) else None,
        task_completed_sum=float(np.sum(real)) if real is not None else None,
        scored_completed=len(cs),scored_completed_e2e=float(np.mean(cs)) if len(cs) else None,
        task_penalized=float(np.mean(ps)),penalized_sum=float(np.sum(ps)),
        p95=float(np.quantile(ps,.95)),p99=float(np.quantile(ps,.99)),
        completed_p99=float(np.quantile(real,.99)) if real is not None and len(real) else None,
        period_mean=float(np.mean([r['e2e_completed'] for r in rows if r['completed']])),
        period_mean_penalized=float(np.mean([r['e2e_penalized'] for r in rows])),
        reward=float(np.mean([r['reward_raw'] for r in rows])),reward_sum=sum(r['reward_raw'] for r in rows),
        discounted_reward=sum(.99**i*r['reward_raw'] for i,r in enumerate(rows)),
        holding=sum(r['holding_cost'] for r in rows),initial=sum(r['switch_cost'] for r in rows if r['action']=='BOOTSTRAP'),
        switch=sum(r['switch_cost'] for r in rows if r['action']!='BOOTSTRAP'),
        total=sum(r['holding_cost']+r['switch_cost'] for r in rows),changes=changed,redeploy=command,
        noop=command-changed,keep=sum(r['action']=='KEEP' for r in rows),bootstrap=sum(r['action']=='BOOTSTRAP' for r in rows),
        censored=sum(r['censored'] for r in rows),censor_rate=sum(r['censored'] for r in rows)/n,
        dropped=sum(r['drops'] for r in rows),terminal=terminal if terminal is not None else rows[-1].get('residual_requests'),
        severe=sum(r['reward_raw']<=-20 for r in rows),worst_reward=min(r['reward_raw'] for r in rows),
        worst_period=min(rows,key=lambda r:r['reward_raw'])['period'],
        cpu_peak=max(sum(v['work_pending'] for v in r['cpu']) for r in rows),
        link_peak=max(sum(v['work_pending'] for v in r['wired']) for r in rows),
        cpu_end=sum(v['work_pending'] for v in rows[-1]['cpu']),link_end=sum(v['work_pending'] for v in rows[-1]['wired']),
        boundary_inflight=rows[-1]['backlog_out'],holding_intervals=holding(rows))
def attach_real_completions(rows,sim):
    for row in rows:
        qs=[q for q in sim.requests if row['start']<=q.arrival.time<row['end'] and q.finish is not None]
        row['true_completed']=len(qs);row['true_completed_sum']=sum(q.finish-q.arrival.time for q in qs)
    ledger=[dict(id=q.id,arrival=q.arrival.time,service=q.arrival.service,access=q.arrival.access,finish=q.finish) for q in sim.requests]
    return ledger
def ds_state(L):
    s=L.state()
    return {k:v for k,v in s.items() if k not in ('t','rng','hashes')}
def verify_work(rows):
    worst=0.
    for row in rows:
        recorded=sum(row['s_dispatch_counts'])
        if recorded!=row['s_decisions']:
            raise AssertionError(f"Scene {row['scene']} period {row['period']}: "
                                 f"dispatch histogram {recorded} != physical decisions {row['s_decisions']}")
        for kind in ('cpu','wired','wireless'):
            for r in row[kind]:
                error=abs(r['work_at_start']+r['work_injected']-r['work_served']-r['work_pending'])
                worst=max(worst,error)
                if error>1e-6 or min(r['work_injected'],r['work_served']) < -1e-8:
                    raise AssertionError('Per-period resource work is not conserved')
    return worst
def scales_from_training(root):
    root=Path(root);C=P=A=0.;n=0;sources={}
    for f in sorted((root/'episodes').glob('DS.base.*.json')):
        z=read(f)
        for row in z['rows']:
            n+=1;C+=row['holding_cost']+row['switch_cost'];P+=sum(row['penalized_delays']);A-=row['reward_raw']
        sources[str(f)]=sha(f)
    assert n>0 and min(C,P,A)>0
    return dict(C0=C/n*168,P0=P/n*168,A0=A/n*168,bA=-1/167,
        mean_cost_C0=1/167,mean_P_P0=1/167,b0=-2/167,source_steps=n,source='this seed DS base training only',source_hashes=sources)


def seal_scales(L,scales):
    assert L.t.updates==0 and not len(L.t.replay) and not L.t.optimizer.state
    h=L.hashes();L.t.scales=scales
    assert L.hashes()==h


def summarize_evaluation(results):
    ms=[z['metrics'] for z in results];n=sum(m['requests'] for m in ms);completed=sum(m['completed'] for m in ms)
    return dict(requests=n,completed=completed,task_e2e=sum(m['task_completed_sum'] for m in ms)/completed,
        task_penalized=sum(m['penalized_sum'] for m in ms)/n,
        **{k:sum(m[k] for m in ms) for k in ('reward_sum','changes','switch','holding','initial','total','censored','dropped','terminal','severe')})


def acceptance(m,ref):
    checks={k:m[k]<=1.01*ref[k] for k in ('task_e2e','task_penalized')}
    checks['reliability']=all(m[k]<=ref[k] for k in ('censored','dropped','terminal','severe')) and m['completed']/m['requests']>=ref['completed']/ref['requests']
    checks.update(changes=m['changes']<ref['changes'],switch=m['switch']<ref['switch'],total=m['total']<=ref['total'])
    return dict(passed=all(checks.values()),checks=checks,delay_pct=100*(m['task_e2e']/ref['task_e2e']-1),total_pct=100*(m['total']/ref['total']-1))

digest=digest_state
def settings(seed):
    config=read(FROZEN/'learning.json');config['seed']=seed
    return LearningConfig(**config)
def hashes(d,s):return dict(D=weights_digest(d.state_dict()),S_online=weights_digest(s.online.state_dict()),S_target=weights_digest(s.target.state_dict()))
def world(case,candidate,diagnostic=None):
    profile=read(FROZEN/'workload.json')
    profile['internal_payload_bytes']={(a,b):v for a,b,v in profile['internal_payload_bytes']}
    return make_calibrated_world(case['population'],case['scene'],case.get('split','holdout'),
        spec=read(FROZEN/'environment.json'),candidate=candidate,profile=profile,diagnostic=diagnostic)
def timing_hash(agent):return weights_digest(agent.online.state_dict())

def publish_result(root,p,name,z):
    z['protocol']=fp(p);write(Path(root)/f'episodes/{name}.json',z)
    light={k:v for k,v in z.items() if k not in ('rows','ledger','raw_components')}
    drop={'completed_delays','penalized_delays','censored_requests','placement_observation','d_observation','cpu','wired','wireless'}
    light['rows']=[{k:v for k,v in row.items() if k not in drop} for row in z['rows']]
    for a,b in zip(light['rows'],z['rows']):a['penalized_delay_sum']=sum(b['penalized_delays'])
    write(Path(root)/f'compact/{name}.json',light)

def placeholder_scales():
    return dict(C0=1.,P0=1.,A0=1.,bA=-1/167,mean_cost_C0=1/167,mean_P_P0=1/167,b0=-2/167,unsealed=True)
