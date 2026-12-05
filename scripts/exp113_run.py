"""EXP113: resource certificates and zero-learning event-engine experiments.

No model loading, optimizers, replay or training entry point. Historical code is
imported unchanged. Full request ledgers stay local; compact results are public.
"""
import sys
from pathlib import Path
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import hashlib
import json
import os
import time
from datetime import datetime, timedelta, timezone
from copy import deepcopy
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix
from scripts import exp093_run as old
from edge_d.user_lifecycle import UserPlan, LifecycleDemandWorld
from edge_d.world import stable_seed
from edge_joint.adaptive_physics import capacity_ok, switch_cost, solo_delay_bounds
from edge_joint.adaptive_training import request_metrics
from edge_d._engine.edge_rl.physics import HeuristicScheduler
from comparison.monolithic_service.environment import (
    aggregate, MeasuredMultistageSimulator, MeasuredMonolithicSimulator)

ROOT=Path('runs/results/EXP113'); DOC=Path('research/EXP113')
CONFIG=Path('configs/exp113_resources.json')
read=old.read; write=old.write; sha=old.digest; fp=old.fp
FUNCTIONS=['视频检测','目标跟踪','事件输出','图像嵌入','向量检索','检索决策',
 '人体姿态','时序特征','动作分类','声音嵌入','异常评分','声音事件',
 '振动功率谱','频谱摘要','故障判定','音频LogMel','声音分类','音频事件',
 '点云预处理','三维目标框','空间决策','污染物时序','预测残差','污染告警',
 '手部关键点','手势分类','字符识别','文本查询']

def now(): return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')
def key(*x): return stable_seed('EXP113-resource-v1',*x)
def append(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a',encoding='utf8') as f:
        f.write(json.dumps(value,ensure_ascii=False,allow_nan=False)+'\n');f.flush()

def dependencies():
    d=old.dependencies()
    for p in [CONFIG,Path(__file__),Path('configs/exp112_lifecycle.json'),Path('edge_d/user_lifecycle.py')]:
        d[str(p.resolve().relative_to(Path.cwd())).replace('\\','/')]=sha(p)
    return d

def source_world(case):
    return old.world(case,read('runs/results/EXP112/protocol.json')['candidate'])

def tables(env):
    cfg=read(CONFIG);nodes=[];stages=[];q=cfg['stage_components']
    for region in range(4):
        ids=sorted([n for n,x in enumerate(env.c.nodes) if int(x[4])==region],key=lambda n:(env.c.nodes[n][0],n))
        for rank,n in enumerate(ids):
            role=cfg['device_roles_by_region_cpu_rank'][rank];a=env.c.nodes[n]
            nodes.append(dict(id=n,region=region,cpu_rank=rank,original_cpu=a[0],original_ram=a[1],original_ssd=a[2],
              wireless_mbps=a[3],**role,ssd_physical_gib=role['ssd_decimal_gb']*10**9/2**30,
              available_ram=role['ram_gib']-role['system_ram']-role['business_ram'],
              available_ssd=role['ssd_decimal_gb']*10**9/2**30-role['system_ssd']-role['business_ssd']))
    for s,chain in enumerate(env.c.services):
        for i,k in enumerate(chain):
            a=env.c.stages[k];kind='feature' if i==0 else 'decision' if i==len(chain)-1 else 'model'
            # Reference architecture size, not a claim that the simulator runs it.
            model='resnet18_parameters' if k in (3,9) else 'mobilenet_v3_small_parameters' if k in (0,6,24,26) else 'hypothetical_small_mlp_parameters'
            weights=q[model]*q['parameter_bytes']/2**30
            index=q['vector_records']*(4*q['vector_dimension']+8)/2**30 if k==4 else 0.
            # Bounded retained record payload (not simulated request truncation).
            record=min(q['cache_max_record_bytes'],max(256,a[2]*1e6/8))
            cache=q['cache_records_per_stage']*record/2**30
            ram=q['runtime_gib'][kind]+q['workspace_gib'][kind]+weights+index
            ssd=q['image_gib'][kind]+weights+index+cache
            stages.append(dict(id=k,service=s,function=FUNCTIONS[k],kind=kind,original_cpu=a[0],
              input_mbit=a[1],output_mbit=a[2],original_ram=a[3],original_ssd=a[4],
              runtime_ram=q['runtime_gib'][kind],workspace_ram=q['workspace_gib'][kind],
              model_reference=model,model_ram=weights,image_ssd=q['image_gib'][kind],model_ssd=weights,
              index_ram=index,index_ssd=index,cache_records=q['cache_records_per_stage'],cache_record_bytes=record,
              cache_ssd=cache,ram=ram,ssd=ssd))
    return dict(nodes=sorted(nodes,key=lambda x:x['id']),stages=stages,
                chains=env.c.services,cpu_reference_work=env.reference_work,cost=env.cost,
                original_links=env.c.links,scope='candidate resource mapping; unmeasured application RSS and CPU-device correspondence')

def world(case,arm):
    env=source_world(case);tab=read(ROOT/'resource_tables.json')
    planfile=ROOT/f"plans/{case['plan']}.json"
    if not planfile.exists():
        UserPlan.generate(read('configs/exp112_lifecycle.json'),case['plan'],case['mode'],env.w.regions).save(planfile)
    plan=UserPlan.load(planfile)
    assert plan.seed==case['plan'] and plan.mode==case['mode']
    env.w=LifecycleDemandWorld(env.w,plan,case['offset'])
    for row in tab['nodes']:
        env.c.nodes[row['id']][1:3]=[row['available_ram'],row['available_ssd']]
    for row in tab['stages']:env.c.stages[row['id']][3:5]=[row['ram'],row['ssd']]
    if arm=='mono':
        env.c.stages=aggregate(env.c.stages,env.c.services);env.c.services=[[i] for i in range(10)]
    env.w.nodes=np.asarray(env.c.nodes,dtype=float);env.w.stages=np.asarray(env.c.stages,dtype=float)
    env.w.stage_service=np.empty(env.c.k,dtype=int)
    for s,chain in enumerate(env.c.services):env.w.stage_service[chain]=s
    env.K,env.N=env.c.k,env.c.n;env.A=env.K*env.N+3
    env.KEEP,env.BUILD,env.FINISH=env.A-3,env.A-2,env.A-1
    env.spec=env.w.stages[:,3:5];env.capacity=env.w.nodes[:,1:3]
    env.old=np.zeros((env.K,env.N),bool);env.draft=env.old.copy()
    assert len(env.c.links)==52 and env.reference_work==tab['cpu_reference_work']
    assert not hasattr(env.w,'comparison_rate_reference')
    return env

def register():
    if (ROOT/'protocol.json').exists():
        if read(ROOT/'protocol.json')['dependencies']==dependencies():verify();return
        assert read(ROOT/'budget.json')['attempted_gs']==0,'Cannot replace an executed protocol'
        write(ROOT/'registration_before_solver_option_fix.json',read(ROOT/'protocol.json'))
        write(ROOT/'engineering_revision.json',dict(time=now(),gs=0,reason='SciPy uses time_limit, not time_limit_seconds; stopped the zero-GS solver and corrected the option. No physical result was used.'))
    ROOT.mkdir(parents=True,exist_ok=True);DOC.mkdir(parents=True,exist_ok=True)
    cases=[]
    for name,mode,h,offset in [('smoke','stable',8,0),('stable','stable',48,0),('grow','grow',48,72),
                               ('decline','decline',48,72),('regional','fluctuate',48,48),('grow_full','grow',168,0)]:
        cases.append(dict(id=name,mode=mode,h=h,offset=offset,population=key(name,'population'),scene=key(name,'scene'),
                          plan=key(name,'plan'),arrivals=key(name,'arrivals'),split='holdout'))
    tab=tables(source_world(cases[0]));write(ROOT/'resource_tables.json',tab)
    plans={}
    for case in cases:
        e=world(case,'multi');plans[case['id']]=dict(identity=e.w.user_plan.identity,sha256=sha(ROOT/f"plans/{case['plan']}.json"))
    protocol=dict(id='EXP113',registered=now(),base_commit=read(CONFIG)['base_commit'],cases=cases,arms=['multi','mono'],
      planned_gs=sum(x['h']*2 for x in cases),hard_attempted_gs=900,planned_tail_seconds=len(cases)*2*8,gradient_updates=0,
      retry_rule='No automatic retry; incomplete prefixes remain counted. Register engineering reason before any retry.',
      model='No learned weights; static MILP coverage with deterministic original HeuristicScheduler',
      layout='One max-min CPU-coverage matrix per organization, shared by all demand cases; no online selection',
      solver=read(CONFIG)['solver'],sources=read(CONFIG)['sources'],dependencies=dependencies(),tables_sha=sha(ROOT/'resource_tables.json'),plans=plans,
      metrics=['true_completed_delay_sum/count','penalized_delay_sum/arrivals','P95/P99 both','deadline_censor','terminal','severe reward<=-20',
       'cpu/link remaining work','RAM/SSD use','wireless/wired/compute elapsed','initial/holding/switch/total'],
      candidate_normal_ms=[350,450],analysis_only=True,performance_failure_does_not_stop=True,
      aggregation='CPU/RAM/SSD summed; first input and last output retained; one computation; reference Finish-PF work unchanged')
    assert protocol['planned_gs']==736
    write(ROOT/'protocol.json',protocol)
    write(ROOT/'budget.json',dict(attempted_gs=0,completed_gs=0,tail_seconds=0,events=0,gradient_updates=0,wall_seconds=0,started=None))
    (DOC/'PROTOCOL.md').write_text('''# EXP113预登记：资源校准与物理短测

仅候选资源审计、MILP和事件引擎物理测试，无训练、无成熟权重。旧EXP112源码/模型/账本只读。
数值协议与文件哈希：`runs/results/EXP113/protocol.json`。基线为已完成EXP112最终验收提交。

|顺序|场景|每臂GS|用户计划起始偏移|
|---|---|---:|---:|
|1|稳定烟测|8|0|
|2|3500稳定|48|0|
|3|增长末段|48|72|
|4|下降末段|48|72|
|5|区域波动|48|48|
|6|完整增长回合|168|0|

每个场景按分阶段、聚合顺序执行，共736GS，12次正常8秒tail，共96物理秒。硬上限900次物理步尝试；剩余164步仅允许明确登记的必要工程恢复，不自动使用。短场景独立从空队列开始，偏移只选择用户计划片段；完整增长回合检查持续积压。所有随机键事先固定，不按表现更换。

每步24秒代表2小时；始终继承同回合队列和在途任务，只在回合末执行一次8秒tail。截止评分仍为该到达窗口末+8秒，晚完成与截止删失分别保留。均值用请求分子/分母，所有负峰保留。

部署为一次静态MILP矩阵；调度复用原HeuristicScheduler，无训练/候选池/接受筛选。两组织共享相同用户计划、请求流及外生需求；后继物理状态自然分化。CPU工作、拓扑、带宽、固定路由、Finish-PF参考工作量、奖励/费用系数不变。每服务至少1/2/3副本的MILP只用于可行域分析，物理布局没有副本配额。

MILP：二值x[k,n]；每单元sum_n x>=r；每节点sum_k RAM[k]x<=RAM[n]、SSD同理。测试全局与每区域覆盖。物理布局另最大化t，约束sum_n CPU[n]x[k,n]>=t*work[k]；这是共享CPU覆盖启发式，不是同时承载能力证明。固定配置、时间限12秒、gap1%；有可行解不等于证明最优。

350–450ms仅正常场景候选量级。若不达标，保留瓶颈及资源约束结果，不改请求率、Reward或参数重试。非有限数、守恒/身份错误停止；有限性能失败完整记录。

硬件规格仅支持可实现的容量等级。预留量、应用运行时、workspace、镜像和数据条目数均是显式待实测假设。CPU CU/s不宣称对应某款设备实测性能。未知115–140GB上一版不作为事实；旧值直接从EXP112抽取。
''',encoding='utf8')
    print(json.dumps(dict(registered=True,planned_gs=736,hard_cap=900),ensure_ascii=False))

def verify():
    p=read(ROOT/'protocol.json')
    for name,value in p['dependencies'].items():assert sha(name)==value,f'Source identity changed: {name}'
    assert sha(ROOT/'resource_tables.json')==p['tables_sha']
    for case in p['cases']:assert sha(ROOT/f"plans/{case['plan']}.json")==p['plans'][case['id']]['sha256']
    return p

def solve(env, replicas=1, nodes=None, mode='coverage',resources=(0,1)):
    nodes=list(range(32)) if nodes is None else list(nodes);K=env.K;N=len(nodes);extra=int(mode=='layout')
    m=K*N+extra;rows=[];lo=[];hi=[]
    for k in range(K):
        a=np.zeros(m);a[k*N:(k+1)*N]=1;rows.append(a);lo.append(replicas);hi.append(np.inf)
    for j,n in enumerate(nodes):
        for d in resources:
            a=np.zeros(m);a[j:K*N:N]=env.spec[:,d];rows.append(a);lo.append(-np.inf);hi.append(env.capacity[n,d])
    if extra:
        for k in range(K):
            a=np.zeros(m);a[k*N:(k+1)*N]=env.w.nodes[nodes,0];a[-1]=-env.w.stages[k,0]
            rows.append(a);lo.append(0);hi.append(np.inf)
    c=np.ones(m)
    if mode=='maxcopies':c[:K*N]=-1
    if extra:c[:K*N]=1e-6;c[-1]=-1
    upper=np.ones(m)
    if extra:upper[-1]=np.inf
    start=time.perf_counter()
    r=milp(c,integrality=np.r_[np.ones(K*N),np.zeros(extra)],bounds=Bounds(np.zeros(m),upper),
           constraints=LinearConstraint(np.asarray(rows),lo,hi),options=read(CONFIG)['solver'])
    out=dict(status=int(r.status),message=r.message,seconds=time.perf_counter()-start,mode=mode,replicas=replicas,nodes=[int(n) for n in nodes],
      objective=None if r.fun is None else float(r.fun),gap=None if getattr(r,'mip_gap',None) is None else float(r.mip_gap),feasible=r.x is not None)
    if r.x is not None:
        x=np.zeros((K,32),bool);x[:,nodes]=np.rint(r.x[:K*N].reshape(K,N)).astype(bool)
        assert np.all(x.sum(1)>=replicas)
        assert all(np.all((x.T@env.spec)[:,d]<=env.capacity[:,d]+1e-7) for d in resources)
        out.update(matrix=x.astype(int).tolist(),copies=x.sum(1).tolist(),usage=(x.T@env.spec).tolist())
    return out

def static():
    p=verify();results={}
    for arm in p['arms']:
        env=world(p['cases'][0],arm);r={}
        for n,ids in [('global',None)]+[(f'region{z}',np.flatnonzero(env.w.regions==z)) for z in range(4)]:
            for copies in (1,2,3):r[f'{n}.r{copies}']=solve(env,copies,ids)
        for name,res in [('both',(0,1)),('ram',(0,)),('ssd',(1,))]:r[f'maxcopies.{name}']=solve(env,mode='maxcopies',resources=res)
        layout=solve(env,mode='layout');assert layout['feasible']
        x=np.asarray(layout['matrix'],bool);assert capacity_ok(x,env.spec,env.capacity)
        fit=env.spec[:,None,:]<=env.capacity[None,:,:]
        slack=env.capacity-x.T@env.spec;fits_slack=(env.spec[:,None,:]<=slack[None,:,:]+1e-9)
        r['layout']=layout
        r['restrictions']=dict(total_pairs=env.K*32,ram_only=int(np.sum(~fit[:,:,0]&fit[:,:,1])),ssd_only=int(np.sum(fit[:,:,0]&~fit[:,:,1])),
          both=int(np.sum(~fit[:,:,0]&~fit[:,:,1])),legal=int(np.sum(fit.all(2))),
          global_utilization=(x.T@env.spec).sum(0).__truediv__(env.capacity.sum(0)).tolist(),slack=slack.tolist(),
          additional_pairs_fit=int(np.sum(fits_slack.all(2)&~x)),
          residual_ram_unusable=float(sum(slack[n,0] for n in range(32) if not (fits_slack[:,n].all(1)&~x[:,n]).any())),
          residual_ssd_unusable=float(sum(slack[n,1] for n in range(32) if not (fits_slack[:,n].all(1)&~x[:,n]).any())),
          per_region_copies=[x[:,env.w.regions==z].sum(1).tolist() for z in range(4)])
        results[arm]=r;write(ROOT/'static.json',results)
    # CPU/chain preservation and arithmetic checks, no physical steps.
    multi=world(p['cases'][0],'multi');mono=world(p['cases'][0],'mono')
    assert np.array_equal(multi.w.nodes,mono.w.nodes)
    assert multi.reference_work==mono.reference_work
    assert np.allclose(mono.w.stages,np.asarray(aggregate(multi.c.stages,multi.c.services)))
    a=multi.w.arrivals(0,24,np.random.default_rng(55));b=mono.w.arrivals(0,24,np.random.default_rng(55))
    assert a==b
    write(ROOT/'zero_gs_checks.json',dict(passed=True,aggregation=True,same_arrivals=True,same_cpu_and_routes=True,
        source_unchanged=True,gradients=0,n_arrivals=len(a),reference_work=mono.reference_work))

def series_summary(ledger,rows,sim):
    true=[x['finish']-x['arrival'] for x in ledger if x['finish'] is not None]
    penalty=[x['penalized_delay'] for x in ledger]
    q=lambda a,p:float(np.quantile(a,p)) if a else None
    complete=[x for x in ledger if x['finish'] is not None]
    return dict(arrivals=len(ledger),completed=len(true),completion_rate=len(true)/len(ledger),completed_sum=sum(true),penalized_sum=sum(penalty),
      completed_e2e=sum(true)/len(true) if true else None,penalized_e2e=sum(penalty)/len(penalty),p95_completed=q(true,.95),p99_completed=q(true,.99),
      p95_penalized=q(penalty,.95),p99_penalized=q(penalty,.99),censor=sum(x['censored'] for x in ledger),drop=0,terminal=len(ledger)-len(true),
      severe=sum(x['reward_raw']<=-20 for x in rows),reward_sum=sum(x['reward_raw'] for x in rows),
      initial=sum(x['initial_cost'] for x in rows),holding=sum(x['holding_cost'] for x in rows),switch=0.,
      total=sum(x['initial_cost']+x['holding_cost'] for x in rows),boot=1,R_commands=0,actual_changes_after_boot=0,no_op=0,KEEP=len(rows)-1,
      entry_wire_mbit_hops=sim.entry_wire,internal_wire_mbit_hops=sim.internal_wire,
      components_mean={k:sum(x[k] for x in complete)/len(complete) for k in ('wireless','wired','compute')},
      cpu_end_work=sum(x.outstanding() for x in sim.cpu),link_end_work=sum(x.outstanding() for x in sim.wired),
      cpu_peak_work=max(x['cpu_work'] for x in rows),link_peak_work=max(x['link_work'] for x in rows),
      events=sim.events,physical_seconds=sim.now,tail_seconds=8,parameter_updates=0)

def run_case(case,arm):
    p=verify();name=f"{case['id']}.{arm}";path=ROOT/f'compact/{name}.json'
    if path.exists():
        out=read(path);assert out['protocol']==fp(p) and sha(ROOT/out['ledger_file'])==out['ledger_sha'];return out
    old_attempts=[json.loads(x) for x in (ROOT/'attempts.jsonl').read_text(encoding='utf8').splitlines()] if (ROOT/'attempts.jsonl').exists() else []
    assert not any(x.get('name')==name for x in old_attempts),'Incomplete attempt: register bounded recovery before rerunning'
    env=world(case,arm);x=np.asarray(read(ROOT/'static.json')[arm]['layout']['matrix'],bool)
    cls=MeasuredMultistageSimulator if arm=='multi' else MeasuredMonolithicSimulator
    sim=cls(env,x,HeuristicScheduler(env.w),0,0,False);sim.trace_enabled=True
    started=time.perf_counter();rows=[];cohorts=[];budget=read(ROOT/'budget.json')
    if budget['started'] is None:budget['started']=now()
    append(ROOT/'attempts.jsonl',dict(event='start',name=name,time=now(),protocol=fp(p)))
    for i in range(case['h']):
        assert budget['attempted_gs']<p['hard_attempted_gs']
        budget['attempted_gs']+=1;write(ROOT/'budget.json',budget)
        if i:env.w.advance()
        env.w.t=i*24;sim.refresh_pressure();arr=env.w.arrivals(i*24,(i+1)*24,np.random.default_rng(key(case['arrivals'],i)))
        begin=len(sim.requests);before=np.asarray([r.served for r in sim.cpu]);beforelink=np.asarray([r.served for r in sim.wired])
        sim.add_arrivals(arr);sim.run_until((i+1)*24);err=sim.verify()
        cohort=sim.requests[begin:];assert len(cohort)==len(arr);cohorts.append(cohort)
        rows.append(dict(step=i+1,start=i*24,end=(i+1)*24,deadline=(i+1)*24+8,
          lifecycle=env.w.lifecycle_audit(),demand=env.w.audit_state(),theoretical_rate=float(env.w.rates(env.w.t).sum()),
          requests=len(cohort),holding_cost=sim.holding_cost(),initial_cost=switch_cost(env,np.zeros_like(x),x) if i==0 else 0.,
          cpu_work=sum(r.outstanding() for r in sim.cpu),link_work=sum(r.outstanding() for r in sim.wired),backlog=sim.active_requests,
          cpu_util=((np.asarray([r.served for r in sim.cpu])-before)/(env.w.nodes[:,0]*24)).tolist(),
          link_util=((np.asarray([r.served for r in sim.wired])-beforelink)/(sim.link_capacity*24)).tolist(),conservation=list(err)))
        budget['completed_gs']+=1;write(ROOT/'budget.json',budget)
        elapsed=time.perf_counter()-started;rate=elapsed/(i+1);remaining=(p['planned_gs']-budget['completed_gs'])*rate
        write(ROOT/'progress.json',dict(time=now(),name=name,step=i+1,horizon=case['h'],completed_gs=budget['completed_gs'],
            seconds_per_gs=rate,eta_beijing=(datetime.now(timezone(timedelta(hours=8)))+timedelta(seconds=remaining)).isoformat(timespec='seconds')))
    sim.run_until(case['h']*24+8);sim.verify();budget['tail_seconds']+=8
    ledger=[]
    for row,group in zip(rows,cohorts):
        m=request_metrics(group,row['deadline'],env.failure_penalty)
        row.update({k:v for k,v in m.items() if k not in ('completed_delays','penalized_delays','censored_requests')})
        row['penalized_sum']=sum(m['penalized_delays']);done=[r for r in group if r.finish is not None]
        row['true_completed']=len(done);row['completed_sum']=sum(r.finish-r.arrival.time for r in done)
        row['true_e2e']=row['completed_sum']/len(done) if done else None
        row['reward_raw']=-(10*(row['e2e_penalized'] or 0)+row['holding_cost']+row['initial_cost'])
        for r,pdelay in zip(group,m['penalized_delays']):
            trace=[list(t) for t in r.trace]
            parts=dict(wireless=None,wired=None,compute=None)
            if r.finish is not None:
                parts['wireless']=r.first_ready-r.arrival.time
                parts['wired']=sum(trace[j+1][2]-trace[j][2] for j in range(0,len(trace),3))
                parts['compute']=sum(trace[j+2][2]-trace[j+1][2] for j in range(0,len(trace),3))
                assert abs(sum(parts.values())-(r.finish-r.arrival.time))<1e-7
            ledger.append(dict(id=r.id,user=int(r.arrival.user),arrival=r.arrival.time,service=r.arrival.service,access=r.arrival.access,
              finish=r.finish,deadline=row['deadline'],penalized_delay=pdelay,censored=r.finish is None or r.finish>row['deadline'],trace=trace,**parts))
    local=f'ledgers/{name}.json';write(ROOT/local,ledger)
    summary=series_summary(ledger,rows,sim)
    assert summary['parameter_updates']==0 and len(sim.transitions)==0
    if arm=='mono':assert sim.internal_wire==0 and all(len(r.trace)<=3 for r in sim.requests)
    output=dict(name=name,protocol=fp(p),case=case,arm=arm,rows=rows,summary=summary,
      trace_hash=fp([[r['id'],r['user'],r['arrival'],r['service'],r['access']] for r in ledger]),
      plan_identity=env.w.user_plan.identity,matrix_sha=fp(x.astype(int).tolist()),ledger_file=local,ledger_sha=sha(ROOT/local),
      telemetry=sim.telemetry(),elapsed_seconds=time.perf_counter()-started)
    write(path,output);budget['wall_seconds']+=output['elapsed_seconds'];budget['events']+=sim.events;write(ROOT/'budget.json',budget)
    append(ROOT/'attempts.jsonl',dict(event='complete',name=name,time=now(),gs=case['h'],tail=8,events=sim.events,elapsed=output['elapsed_seconds']))
    other=ROOT/f"compact/{case['id']}.{'mono' if arm=='multi' else 'multi'}.json"
    if other.exists():assert read(other)['trace_hash']==output['trace_hash'] and read(other)['plan_identity']==output['plan_identity']
    print(json.dumps(dict(name=name,gs=case['h'],e2e_ms=summary['completed_e2e']*1000,penalty_ms=summary['penalized_e2e']*1000,
         censor=summary['censor'],severe=summary['severe'],elapsed=output['elapsed_seconds']),ensure_ascii=False),flush=True)
    return output

def run(smoke=False):
    p=verify();lock=ROOT/'running.lock'
    fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
    try:
        for case in p['cases'][:1] if smoke else p['cases']:
            for arm in p['arms']:run_case(case,arm)
    except BaseException as exc:
        append(ROOT/'errors.jsonl',dict(time=now(),error=repr(exc)));raise
    finally:lock.unlink()

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--phase',choices=['prepare','static','smoke','run','report'],required=True)
    args=parser.parse_args()
    if args.phase=='prepare':register()
    elif args.phase=='static':static()
    elif args.phase in ('smoke','run'):run(args.phase=='smoke')
    else:
        from scripts.exp113_report import report
        report()
if __name__=='__main__':main()
