"""EXP095: read-only EXP094 policy, preregistered frozen physical evaluation."""
import sys
from pathlib import Path
if __package__ in (None, ''): sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse, json, os, subprocess, time, traceback
from copy import deepcopy
from datetime import datetime, timedelta
import numpy as np
import torch
from scripts import exp094_run as prior
from scripts.exp094_run import r, ds, physics, statistics, Agent, RunFiles, run_lock

ROOT=Path('runs/results/EXP095'); DOC=Path('research/EXP095'); OLD=Path('runs/results/EXP094')
GRID=[1,10,42,84,125,167]; POLICIES=['last','2h','24h']
FILES={'runs/results/EXP093/seed20261113/last.pt':'5fe8c9ee792fbc0c977a11d6bda326641696334782e07cd41b3fee0eac77b016',
       'runs/results/EXP094/last.pt':'e433ac4499823cf8f79d8036f91bfdd9743031fa0ca8b960df537e44d6c6679a'}
THASH='61bcd519edf80440ea4f98c01708d3d7485d6e3492ee2db0aed1c65809c90c95'

def load_agent():
    p=r.read(OLD/'protocol.json'); a=prior.agent(p)
    prior.restore_agent(OLD/'last.pt',a,p)
    assert r.old.weights_digest(a.online.state_dict())==THASH
    assert a.updates==1336 and a.lam==1 and a.scales==r.read(OLD/'scales.json')
    a.online.eval().requires_grad_(False); a.target.eval().requires_grad_(False)
    return a

def register():
    ROOT.mkdir(parents=True,exist_ok=True)
    for name,digest in FILES.items(): assert r.digest(Path(name))==digest, name
    old=r.read(OLD/'protocol.json'); source=r.read(prior.SOURCE/'learning_plan.json')
    assert r.dependencies()==old['dependencies']
    assert r.digest(prior.SOURCE/'seed20261113/train.jsonl')==r.read(OLD/'scales.json')['source_sha256']
    assert r.read(prior.SOURCE/'seed20261113/proof.json')['files']['last']==FILES['runs/results/EXP093/seed20261113/last.pt']
    cases=[dict(id=f'independent.{i:02d}',seed=20261113,index=i,part='EXP095_test',slots=168,split='holdout',
        **{k:r.stable_seed('EXP095-v1',i,k) for k in ('population','scene','decoder')}) for i in range(3)]
    used=source['cases']+old['cases']+[old['smoke']]+old['diagnostics']
    keys={v[k] for v in used for k in ('population','scene','decoder')}
    new=[v[k] for v in cases for k in ('population','scene','decoder')]
    assert len(set(new))==9 and not set(new)&keys
    deps=dict(r.dependencies())
    for f in ('scripts/exp095_run.py','scripts/exp094_run.py','scripts/exp093_run.py','scripts/exp093_learning.py',
              'scripts/exp088_run.py','scripts/exp090_run.py','scripts/exp085_run.py','scripts/exp084_run.py',
              'edge_joint/constrained_timing.py','research/EXP095/PROTOCOL.md'):
        deps[f]=r.digest(Path(f))
    inputs={str(p):r.digest(p) for p in [OLD/'protocol.json',OLD/'scales.json',OLD/'training_proof.json',OLD/'completion_audit.json',
        OLD/'diagnostic_repair.json',OLD/'sessions.json',OLD/'compact/test.last.json',prior.SOURCE/'learning_plan.json',prior.SOURCE/'contract.json']}
    plan=dict(baseline='a93ce61ee0026948334518e9e85725c7abebf732',cases=cases,policies=POLICIES,h_grid=GRID,
        models=FILES,T_online=THASH,source_inputs=inputs,dependencies=deps,candidate=source['candidate'],
        plan_gs=1512,hard_gs=1680,active_limit=5400,gradient_limit=0,macro_seconds=7200,micro_seconds=24,tail_seconds=8,
        criteria=dict(pooled_completed_ratio=1.01,pooled_penalized_ratio=1.01,per_world_reliability=True,
                      pooled_fewer_changes=True,pooled_less_switch=True,pooled_total_nonincrease=True),
        segments=[[1,84],[85,156],[157,168]],original_protocol_hash=r.fp(old),
        prior_active_seconds=old['prior_active_seconds']+r.read(OLD/'sessions.json')['active_seconds'])
    dest=ROOT/'protocol.json'
    if dest.exists():assert r.read(dest)==plan,'Registered identity changed; do not reuse scientific cache'
    else:r.write(dest,plan)
    return plan

def timing_audit(a,rows,name):
    detailed=[]; maxerr=0.; matched=0; near=0
    for z in rows:
        p=z['period']
        if p==1:continue
        x=z['timing_observation']; assert len(x)==53
        h=169-p
        act,q,_=a.act([*x,h/167],0.)
        saved=np.asarray(z['q_centered']); err=float(np.max(np.abs(np.asarray(q)-saved)))
        maxerr=max(maxerr,err); matched+=int(act==z['t_action']); near+=int(abs(q[1]-q[0])<=1e-6)
        assert np.allclose(q,saved,atol=1e-6,rtol=1e-5) and act==z['t_action'],(name,p,err)
        for gh in GRID:
            ga,gq,_=a.act([*x,gh/167],0.)
            detailed.append(dict(period=p,original_h=h,original_action=act,h=gh,q=gq,Q=[v+gh*a.b for v in gq],
                                 delta_q=gq[1]-gq[0],action=ga,flipped=ga!=act))
    summary={}
    for label,lo,hi in [('all',2,168),('p107_146',107,146),('p159_168',159,168)]:
        summary[label]=[]
        for h in GRID:
            v=[x for x in detailed if x['h']==h and lo<=x['period']<=hi];dq=[x['delta_q'] for x in v]
            summary[label].append(dict(h=h,n=len(v),R_fraction=float(np.mean([x['action'] for x in v])),
                flip_fraction=float(np.mean([x['flipped'] for x in v])),delta_q_quantiles=np.quantile(dq,[0,.25,.5,.75,1]).tolist()))
    out=dict(name=name,n=167,max_q_error=maxerr,action_match_rate=matched/167,near_ties=near,b=a.b,
             restored_common_offset=True,summary=summary,grid=detailed)
    r.write(ROOT/f'h/{name}.json',out);return out

def zero_audit(plan):
    a=load_agent(); before=deepcopy(a.state()); m=prior.model(r.read(OLD/'protocol.json'))
    known=r.read(OLD/'compact/test.last.json'); result=timing_audit(a,known['rows'],'EXP094')
    assert prior.state_equal(before,a.state())
    proof=r.read(OLD/'training_proof.json'); assert r.hashes(m[1],m[2])==proof['DS_hashes']
    original=r.read(OLD/'worlds/test.last.json')
    recomputed=statistics(original['rows'],original['ledger'],original['metrics']['terminal'])
    for key in ('task_e2e','task_penalized','p99','completed_p99','total','switch','changes','requests','completed'):
        assert np.isclose(recomputed[key],original['metrics'][key],atol=1e-12),key
    r.write(ROOT/'zero_audit.json',dict(models_verified=True,original_protocol_verified=True,DS=r.hashes(m[1],m[2]),
        T=THASH,original_q_error=result['max_q_error'],original_action_match=result['action_match_rate'],
        state_unchanged=True,original_statistics_reproduced=True,new_gradients=0,python=sys.version,torch=torch.__version__,threads=torch.get_num_threads(),
        git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()))

def budget():
    p=ROOT/'physical_budget.json'
    return r.read(p) if p.exists() else dict(attempted_gs=0,completed_gs=0,events=0,tail_seconds=0,D_updates=0,S_updates=0,T_updates=0)

def event(run,p,kind,**kwargs):
    b=budget()
    if kind=='start':
        assert b['attempted_gs']<1680,'Physical cap'
        b['attempted_gs']+=1
        if p==168:b['tail_seconds']+=8
    else:b['completed_gs']+=1;b['events']+=kwargs['events']
    r.write(ROOT/'physical_budget.json',b)
    z=dict(at=r.now(),run=run,period=p,kind=kind,**kwargs)
    with (ROOT/'attempts.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(z)+'\n')
    r.write(ROOT/'progress.json',z)

def run_world(plan,index,policy):
    c=plan['cases'][index];run=f'{index:02d}.{policy}';dest=ROOT/f'worlds/{run}.json'
    identity=r.fp(dict(protocol=r.fp(plan),case=c,policy=policy))
    if dest.exists():
        data=r.read(dest);assert data['identity']==identity and len(data['rows'])==168;return
    a=load_agent();before=deepcopy(a.state());m=prior.model(r.read(OLD/'protocol.json'));hashes=r.hashes(m[1],m[2]);actions=m[2].actions
    start=time.perf_counter();e=r.world(c,plan['candidate']);ctx=physics.context();sim=None;rows=[];cohorts=[]
    prepared=physics.observation(e,sim,ctx,1,c,m)
    for p in range(1,169):
        event(run,p,'start');tick=time.perf_counter();events=sim.events if sim else 0
        obs=None if p==1 else [*prepared['x'],(169-p)/167]
        if obs is not None: assert len(obs)==54 and np.isfinite(obs).all()
        action,q,_=(1,None,False) if p==1 else a.act(obs,0.)
        if policy!='last' and p>1:action=int(policy=='2h' or (p-1)%12==0);q=None
        sim,z,cohort=physics.step(e,sim,ctx,p,c,m,prepared,action,finalize=p==168)
        if rows:physics.settle(e,rows[-1],cohorts[-1])
        z.update(t_action=None if p==1 else action,q_centered=q,t_epsilon=0.,t_explored=False)
        z['legacy_r_train_unused']=z.pop('r_train');rows.append(z);cohorts.append(cohort)
        event(run,p,'end',seconds=time.perf_counter()-tick,events=sim.events-events,inflight=sim.active_requests)
        prepared=physics.observation(e,sim,ctx,p+1,c,m) if p<168 else None
        # An incomplete journal is evidence, never a reusable completed trajectory.
        with (ROOT/f'partial.{run}.jsonl').open('a',encoding='utf8') as f:
            f.write(json.dumps(dict(period=p,action=z['action'],matrix=z['active_matrix'],seconds=time.perf_counter()-tick))+'\n')
    assert max(z['conservation_error'] for z in rows)<1e-6 and max(z['capacity_error'] for z in rows)<1e-6
    ledger=ds.attach_real_completions(rows,sim);metrics=statistics(rows,ledger,sim.active_requests)
    assert metrics['requests']==len(ledger)==sum(len(z['penalized_delays']) for z in rows)
    assert metrics['completed']==sum(z['true_completed'] for z in rows)
    m[2].actions=actions
    assert hashes==r.hashes(m[1],m[2]) and prior.state_equal(before,a.state())
    c1=rows[0]['holding_cost']+rows[0]['switch_cost']
    metrics.update(completion_rate=metrics['completed']/metrics['requests'],completed_p95=float(np.quantile([v['finish']-v['arrival'] for v in ledger if v['finish'] is not None],.95)),
        utility_cost=-(metrics['total']-c1)/a.scales['C0'],utility_delay=-metrics['penalized_sum']/a.scales['P0'])
    metrics['utility']=metrics['utility_cost']+metrics['utility_delay']
    h=metrics['holding_intervals'];h['complete_ge24_time_fraction']=sum(v for v in h['complete_hours'] if v>=24)/336
    h['observed_ge24_time_fraction']=(sum(v for v in h['complete_hours'] if v>=24)+(h['right_censored_hours'] if h['right_censored_hours']>=24 else 0))/336
    data=dict(identity=identity,case=c,policy=policy,rows=rows,ledger=ledger,metrics=metrics,DS_hashes=hashes,T_hash=THASH,
        new_updates=0,T_historical_updates=a.updates,state_unchanged=True,seconds=time.perf_counter()-start,
        candidate_calls=168,candidate_seconds=sum(z['candidate_decode_seconds'] for z in rows),
        trace_hash=r.fp([[v[k] for k in ('id','arrival','service','access')] for v in ledger]))
    r.write(dest,data)
    if policy=='last':timing_audit(a,rows,run)
    compact={k:v for k,v in data.items() if k not in ('rows','ledger')}
    fields=['period','action','t_action','q_centered','timing_observation','timing_audit','reward_raw','true_completed','true_completed_sum',
        'requests','completed','censored','drops','e2e_completed','e2e_penalized','holding_cost','switch_cost','old_matrix','active_matrix',
        'candidate_matrix','candidate_decode_seconds','backlog_out','residual_requests','cpu','wired','start','end','macro_state']
    compact['rows']=[{k:z[k] for k in fields if k in z} for z in rows]
    r.write(ROOT/f'compact/{run}.json',compact)

def compare(t,b):
    checks=dict(completed_1pct=t['task_e2e']<=1.01*b['task_e2e'],penalized_1pct=t['task_penalized']<=1.01*b['task_penalized'],
        completion_rate=t['completion_rate']>=b['completion_rate'],**{k:t[k]<=b[k] for k in ('censored','dropped','terminal','severe')},
        fewer_changes=t['changes']<b['changes'],less_switch=t['switch']<b['switch'],total_nonincrease=t['total']<=b['total'])
    return dict(checks=checks,e2e_delta_ms=1000*(t['task_e2e']-b['task_e2e']),e2e_percent=100*(t['task_e2e']/b['task_e2e']-1),
        penalty_percent=100*(t['task_penalized']/b['task_penalized']-1),
        differences={k:dict(absolute=t[k]-b[k],percent=100*(t[k]/b[k]-1) if b[k] else None) for k in ('p95','p99','completed_p99','initial','holding','switch','total','changes','candidate_calls') if k in t},
        utility_difference=t['utility']-b['utility'])

def pool(data):
    additive=['requests','completed','task_completed_sum','penalized_sum','initial','holding','switch','total','changes','redeploy','noop','keep','bootstrap','censored','dropped','terminal','severe','utility','utility_cost','utility_delay']
    m={k:sum(v['metrics'][k] for v in data) for k in additive}
    m.update(task_e2e=m['task_completed_sum']/m['completed'],task_penalized=m['penalized_sum']/m['requests'],completion_rate=m['completed']/m['requests'])
    ps=[x for v in data for z in v['rows'] for x in z['penalized_delays']]
    cs=[z['finish']-z['arrival'] for v in data for z in v['ledger'] if z['finish'] is not None]
    m.update(p95=float(np.quantile(ps,.95)),p99=float(np.quantile(ps,.99)),completed_p95=float(np.quantile(cs,.95)),completed_p99=float(np.quantile(cs,.99)))
    return m

def segment(data,lo,hi):
    rows=[v for v in data['rows'] if lo<=v['period']<=hi];n=sum(v['requests'] for v in rows);nc=sum(v['true_completed'] for v in rows)
    total=sum(v['true_completed_sum'] for v in rows);pen=sum(sum(v['penalized_delays']) for v in rows)
    return dict(range=[lo,hi],requests=n,completed=nc,completed_sum=total,penalized_sum=pen,
        task_e2e=total/nc if nc else None,task_penalized=pen/n if n else None,R=sum(v['action']=='REDEPLOY' for v in rows),
        changes=sum(v['action']!='BOOTSTRAP' and v['old_matrix']!=v['active_matrix'] for v in rows),
        holding=sum(v['holding_cost'] for v in rows),switch=sum(v['switch_cost'] for v in rows),
        total=sum(v['holding_cost']+v['switch_cost'] for v in rows),censored=sum(v['censored'] for v in rows))

def summarize(plan):
    worlds={};data={};segments={}
    for i in range(3):
        if not all((ROOT/f'worlds/{i:02d}.{p}.json').exists() for p in POLICIES):continue
        group={p:r.read(ROOT/f'worlds/{i:02d}.{p}.json') for p in POLICIES}
        for p,v in group.items():
            assert v['identity']==r.fp(dict(protocol=r.fp(plan),case=plan['cases'][i],policy=p))
            assert v['trace_hash']==group['2h']['trace_hash']
            r.old.same_flow(v['rows'],group['2h']['rows'])
            assert v['rows'][0]['active_matrix']==group['2h']['rows'][0]['active_matrix']
        data[i]=group;worlds[str(i)]={p:v['metrics'] for p,v in group.items()}
        worlds[str(i)]['comparisons']={p:{b:compare(group[p]['metrics'],group[b]['metrics']) for b in ('2h','24h')} for p in ('last','24h')}
        segments[str(i)]={p:[segment(v,*s) for s in plan['segments']] for p,v in group.items()}
        t,b=group['last']['metrics'],group['2h']['metrics'];ts,bs=segments[str(i)]['last'][-1],segments[str(i)]['2h'][-1]
        delta=t['task_e2e']-b['task_e2e'];contrib=ts['completed_sum']/t['completed']-bs['completed_sum']/b['completed']
        segments[str(i)]['end_contribution']=dict(absolute_ms=1000*contrib,whole_difference_ms=1000*delta,fraction=contrib/delta if abs(delta)>1e-9 else None)
    aggregate={p:pool([v[p] for v in data.values()]) for p in POLICIES} if data else {}
    checks={};passed=False
    if len(worlds)==3:
        overall=compare(aggregate['last'],aggregate['2h'])
        checks={k:overall['checks'][k] for k in ('completed_1pct','penalized_1pct','fewer_changes','less_switch','total_nonincrease')}
        checks['per_world_reliability']=all(all(w['comparisons']['last']['2h']['checks'][k] for k in ('completion_rate','censored','dropped','terminal','severe')) for w in worlds.values())
        passed=all(checks.values())
    result=dict(execution_complete=len(worlds)==3,complete_worlds=len(worlds),worlds=worlds,pooled=aggregate,checks=checks,passed=passed,
        comparisons={p:compare(aggregate[p],aggregate['2h']) for p in ('last','24h')} if aggregate else {},segments=segments)
    r.write(ROOT/'outcome.json',result)
    return result,data

def plots(data):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=ROOT/'figures';out.mkdir(exist_ok=True)
    for i,g in data.items():
        fig,axs=plt.subplots(3,1,figsize=(12,9),sharex=True)
        for p,v in g.items():
            xs=[z['period'] for z in v['rows']]
            axs[0].plot(xs,[z['reward_raw'] for z in v['rows']],label=p,lw=.8)
            axs[1].plot(xs,[1000*z['true_completed_sum']/z['true_completed'] if z['true_completed'] else np.nan for z in v['rows']],label=p,lw=.8)
            ys=[k for k,z in enumerate(v['rows'],1) if z['action']=='REDEPLOY']
            axs[2].scatter(ys,[POLICIES.index(p)]*len(ys),s=9,label=p)
        axs[0].set_ylabel('Raw Reward');axs[1].set_ylabel('Completed cohort E2E (ms)');axs[2].set_yticks(range(3),POLICIES)
        axs[2].set_xlabel('Macro period (2h); each represents 24s physical window; R commands')
        for ax in axs:ax.legend(loc='best');ax.grid(alpha=.2)
        fig.suptitle(f'EXP095 world {i}: frozen-policy trajectories (not training)');fig.tight_layout();fig.savefig(out/f'world{i}.png',dpi=140);plt.close(fig)
    for file in sorted((ROOT/'h').glob('*.json')):
        h=r.read(file);arr=np.array([[z['delta_q'] for z in h['grid'] if z['h']==gh] for gh in GRID])
        fig,ax=plt.subplots(figsize=(11,3));im=ax.imshow(arr,aspect='auto',origin='lower',extent=[2,168,-.5,5.5],cmap='coolwarm')
        ax.set_yticks(range(6),GRID);ax.set_ylabel('Synthetic integer h');ax.set_xlabel('Original macro period (2h / 24s physical window)')
        ax.set_title(file.stem+': frozen-state Q(R)-Q(K), no physical counterfactual');fig.colorbar(im,ax=ax);fig.tight_layout();fig.savefig(out/f'h.{file.stem}.png',dpi=140);plt.close(fig)

def report(plan):
    outcome,data=summarize(plan);plots(data);b=budget();sess=r.read(ROOT/'sessions.json') if (ROOT/'sessions.json').exists() else {}
    lines=['# EXP095 冻结时机策略独立评价与剩余时域诊断','',
        f"执行：{'九条评价已完成' if outcome['execution_complete'] else '未完成'}。研究要求：{'通过本轮有界判据' if outcome['passed'] else '未通过或证据尚不完整'}。新增 D/S/T 梯度均为0。",'']
    if outcome['pooled']:
        c=outcome['comparisons']['last'];m=outcome['pooled']['last'];base=outcome['pooled']['2h']
        lines += [f"三新世界当前已完成配对汇总：T 相对2h真实完成均值 {c['e2e_percent']:+.6f}%，惩罚均值 {c['penalty_percent']:+.6f}%；实际变化 {m['changes']} 对 {base['changes']}，后续switch {m['switch']:.9f} 对 {base['switch']:.9f}，总费 {m['total']:.9f} 对 {base['total']:.9f}。",'']
        lines += ['|任务池合并|到达/完成|完成/惩罚E2E ms|完成P95/P99 ms|惩罚P95/P99 ms|总费|','|---|---|---|---|---|---:|']
        for p,z in outcome['pooled'].items():
            lines.append(f"|{p}|{z['requests']}/{z['completed']}|{z['task_e2e']*1000:.6f}/{z['task_penalized']*1000:.6f}|{z['completed_p95']*1000:.6f}/{z['completed_p99']*1000:.6f}|{z['p95']*1000:.6f}/{z['p99']*1000:.6f}|{z['total']:.9f}|")
        n_pass=sum(w['comparisons']['last']['2h']['checks']['completed_1pct'] and w['comparisons']['last']['2h']['checks']['penalized_1pct'] for w in outcome['worlds'].values())
        worst=max(w['comparisons']['last']['2h']['e2e_percent'] for w in outcome['worlds'].values())
        mismatch=sum(w['comparisons']['last']['2h']['utility_difference']>0 and not (w['comparisons']['last']['2h']['checks']['completed_1pct'] and w['comparisons']['last']['2h']['checks']['penalized_1pct']) for w in outcome['worlds'].values())
        lines += ['',f"逐世界两项1%通过 {n_pass}/{len(outcome['worlds'])}；最差完成均值相对差 {worst:+.6f}%。utility改善但1%失败重复出现于 {mismatch} 个新世界。",'']
        lines += ['若总体通过但个别世界超过1%，只能称总体通过且存在逐世界退化。下表保留所有世界，未完成世界不进入正式完整验收。','',
            '|世界|策略|到达/真实完成|完成E2E ms|惩罚E2E ms|完成P99 ms|惩罚P95/P99 ms|censor/drop/terminal/severe|实际变化/R/no-op/KEEP|初始/holding/后续switch/total|',
            '|---|---|---|---:|---:|---:|---|---|---|---|']
        for i,w in outcome['worlds'].items():
            for p in POLICIES:
                z=w[p];lines.append(f"|{i}|{p}|{z['requests']}/{z['completed']}|{z['task_e2e']*1000:.6f}|{z['task_penalized']*1000:.6f}|{z['completed_p99']*1000:.6f}|{z['p95']*1000:.6f}/{z['p99']*1000:.6f}|{z['censored']}/{z['dropped']}/{z['terminal']}/{z['severe']}|{z['changes']}/{z['redeploy']}/{z['noop']}/{z['keep']}|{z['initial']:.8f}/{z['holding']:.8f}/{z['switch']:.8f}/{z['total']:.8f}|")
        lines+=['','## 逐世界判据、成本与效用','']
        for i,w in outcome['worlds'].items():
            c=w['comparisons']['last']['2h'];a=w['last'];ref=w['24h'];h=a['holding_intervals']
            lines += [f"世界{i}：T完成均值变化 {c['e2e_delta_ms']:+.6f} ms（{c['e2e_percent']:+.6f}%），惩罚变化 {c['penalty_percent']:+.6f}%。完成/惩罚1%：{c['checks']['completed_1pct']}/{c['checks']['penalized_1pct']}。完成率 {a['completion_rate']:.9f}。风险逐项见上表，censor/drop/terminal不可相加。",
                f"T成本效用项 {a['utility_cost']:.9f}，时延效用项 {a['utility_delay']:.9f}，净U {a['utility']:.9f}；2h净U {w['2h']['utility']:.9f}，24h净U {ref['utility']:.9f}。相对2h utility改善为 {c['utility_difference']:+.9f}，不等于1%通过。",
                f"风险率：censor {a['censor_rate']:.9f}，drop {a['dropped']/a['requests']:.9f}，tail残留 {a['terminal']/a['requests']:.9f}，severe槽 {a['severe']/168:.9f}。24h相对2h完成/惩罚1%为 {w['comparisons']['24h']['2h']['checks']['completed_1pct']}/{w['comparisons']['24h']['2h']['checks']['penalized_1pct']}。",
                f"相对24h：完成时延 {1000*(a['task_e2e']-ref['task_e2e']):+.6f} ms，总费用 {a['total']-ref['total']:+.9f}，后续switch {a['switch']-ref['switch']:+.9f}，变化数 {a['changes']-ref['changes']:+d}。",
                f"完整保持段(h)：{h['complete_hours']}；均值/中位/最长 {h['mean']}/{h['median']}/{h['maximum']}，≥24h段 {h['ge24']}；完整长段时间覆盖 {h['complete_ge24_time_fraction']:.3%}，含已观察右删失长段覆盖 {h['observed_ge24_time_fraction']:.3%}。末段右删失 {h['right_censored_hours']}h，非已完成周期。",'']
        lines+=['## 固定分段与末段贡献','','|世界|策略|区间|请求数|完成E2E ms|惩罚E2E ms|R/变化|总费|','|---|---|---|---:|---:|---:|---|---:|']
        for i,g in outcome['segments'].items():
            for p in POLICIES:
                for s in g[p]:lines.append(f"|{i}|{p}|{s['range']}|{s['requests']}|{s['task_e2e']*1000:.6f}|{s['task_penalized']*1000:.6f}|{s['R']}/{s['changes']}|{s['total']:.9f}|")
            e=g['end_contribution'];lines += ['',f"世界{i}末24h对全局T−2h完成均值差的贡献为 {e['absolute_ms']:+.6f} ms；全世界差 {e['whole_difference_ms']:+.6f} ms。此为各段完成时延分子除各策略全世界完成数的差，不是分段均值简单平均。",'']
    lines+=['## h 推理诊断（零物理GS）','', '|轨迹|原Q最大误差|原动作一致率|h=1/10/42/84/125/167 的R比例|相对原h翻转比例|','|---|---:|---:|---|---|']
    for f in sorted((ROOT/'h').glob('*.json')):
        v=r.read(f);a=v['summary']['all'];lines.append(f"|{f.stem}|{v['max_q_error']:.9g}|{v['action_match_rate']:.2%}|"+'/'.join(f"{s['R_fraction']:.3f}" for s in a)+'|'+'/'.join(f"{s['flip_fraction']:.3f}" for s in a)+'|')
        for subset in ('p107_146','p159_168'):
            a=v['summary'][subset];lines.append(f"|{f.stem} {subset}|—|—|"+'/'.join(f"{s['R_fraction']:.3f}" for s in a)+'|'+'/'.join(f"{s['flip_fraction']:.3f}" for s in a)+'|')
    lines+=['','h影响动作只说明数值依赖；不能证明依赖有害。原状态与替换h的组合可能脱离训练联合分布；年龄/日相位等其他时间信息仍在53维中。没有运行固定h策略或物理反事实，不能将翻转当成真实时延收益。','',
        '## 研究背景、边界与复现','',
        'D生成唯一合法28×32候选，S逐请求逐阶段调度，T决定是否提交。源D/S是work060随机初始化后完成5040GS的新Seed13；本轮不是EXP081替代模型。EXP094完成672GS/668经验/1336更新，但独立时延422.897945ms对417.085604ms（+1.39356%），虽节省成本仍未过1%。其旧测试不并入本轮。p15恢复干预说明及时调整可避免失稳，不等于T已经学会或严重旧积压被迅速排空。',
        'work060保持32节点、28阶段、3500用户及原Finish-PF/链路/KKT/费用/截止规则。24秒是2小时宏观需求的代表窗口，不是完整7200秒事件仿真；每世界168槽末仅8秒tail。资源费用不是实测能耗或货币，未包含D推理。400ms是量级期望，不是新增硬门槛。',
        '全部策略每槽都生成一个D候选；KEEP不减少候选调用。保持段按矩阵真实变化而非命令计算。完成时延含真实tail前完成任务；惩罚口径按原截止评分，晚完成不能改写历史评分。终局残留与普通窗口边界在途不同，CPU/link end历史字段是最后普通窗口边界，不冒称tail后清空。',
        f"物理账本：尝试 {b['attempted_gs']}、完成 {b['completed_gs']} GS，事件 {b['events']}，tail已发起 {b['tail_seconds']}秒；新增梯度0；累计活动记账 {sess.get('active_seconds',0):.3f}秒（报告快照时间 {r.now()}）。进度和最终完成回执给出收尾后的计时。",'']
    for i,g in data.items():
        for p,v in g.items():lines.append(f"世界{i}/{p}：候选调用{v['candidate_calls']}，解码耗时{v['candidate_seconds']:.6f}s，轨迹墙钟{v['seconds']:.3f}s，最差Reward {v['metrics']['worst_reward']:.8f}（p{v['metrics']['worst_period']}），CPU/link峰值{v['metrics']['cpu_peak']:.6f}/{v['metrics']['link_peak']:.6f}。")
    lines+=['','EXP094耗时按其sessions最终活动1753.461409秒（约29.22分钟）单列；不使用旧报告中间快照或文件时间差。本报告用UTF-8重新说明历史结论，不覆盖旧乱码/证据。','',
        '## 下一阶段判断','',
        ('本轮总体性能、成本与逐世界可靠性支持有界目标。h敏感本身不构成阻止条件；结合逐世界和末段数据，可进入有预算的联合训练，仍须保留固定24h强参照和未使用的确认数据。' if outcome['passed'] else
         '当前不能以效用或部署节省替代时延/可靠性验收。优先在独立的训练与验证数据上处理T的任务时延约束目标表达，保留成熟D/S和封存环境；本轮三个世界不得调参后再次称为未见测试。若尚未完成，方向仅为待完整结果确认的暂定判断。'),
        '只有三个新需求世界、一个冻结训练种子，不能宣称统计收敛、无限期可靠或普遍泛化。正式判据与完整负结果保存于outcome.json。','',
        '命令：`C:\\tool\\python\\python.exe scripts/exp095_run.py --phase all`；只重建报告：`--phase report`。分支exp095-frozen-t-generalization。代码提交及归档提交见backup_receipt.json/运行身份。',
        '本地完整账本：runs/results/EXP095/worlds/；可复算逐槽compact：compact/；请求/成本分子、模型和代码哈希：protocol.json、manifest.json；h逐点明细：h/；原始图：figures/；失败/重试：attempts.jsonl、sessions.json。模型权重只读，不上传、不ZIP。','']
    for f in sorted((ROOT/'figures').glob('*.png')):lines.append(f"![{f.stem}](../../{f.as_posix()})")
    DOC.mkdir(exist_ok=True);(DOC/'AI_RESEARCH_REVIEW.md').write_text('\n'.join(lines),encoding='utf8')
    r.write(ROOT/'manifest.json',{p.as_posix():dict(bytes=p.stat().st_size,sha256=r.digest(p)) for p in (ROOT/'worlds').glob('*.json')})
    r.write(ROOT/'completion_audit.json',dict(at=r.now(),execution_complete=outcome['execution_complete'],research_passed=outcome['passed'],
        physical=b,new_gradients=0,source_models_unchanged=all(r.digest(Path(p))==h for p,h in FILES.items()),elapsed_snapshot=sess.get('active_seconds',0)))

def backup():
    # Only this experiment's code, reports and lightweight evidence; never weights/full ledgers.
    files=[Path(__file__),DOC/'PROTOCOL.md',DOC/'AI_RESEARCH_REVIEW.md']
    files += list(ROOT.glob('*.json'))+list((ROOT/'compact').glob('*.json'))+list((ROOT/'h').glob('*.json'))+list((ROOT/'figures').glob('*.png'))
    files += [ROOT/'attempts.jsonl'] if (ROOT/'attempts.jsonl').exists() else []
    files=[str(p) for p in files if p.exists()]
    def git(*args):return subprocess.run(['git',*args],text=True,capture_output=True,timeout=60,check=True)
    try:
        git('add','-f','--',*files)
        git('commit','-m','EXP095 archive frozen independent evaluation and h sensitivity evidence')
        sha=git('rev-parse','HEAD').stdout.strip()
        git('push','-u','origin','exp095-frozen-t-generalization')
        r.write(ROOT/'backup_receipt.json',dict(at=r.now(),commit=sha,branch='exp095-frozen-t-generalization',pushed=True))
    except Exception as e:r.write(ROOT/'backup_receipt.json',dict(at=r.now(),pushed=False,error=str(e)))

def all_phases():
    ROOT.mkdir(parents=True,exist_ok=True)
    with run_lock(RunFiles(ROOT,nested=True)):
        start=time.perf_counter();sp=ROOT/'sessions.json'
        s=r.read(sp) if sp.exists() else dict(active_seconds=0.,jobs=[],status='preparing',at=r.now())
        if s.get('running'):
            # A crashed supervisor cannot prove unused reservation: charge conservatively.
            s['active_seconds']+=s['running']['reserved_seconds'];s['jobs'].append(dict(**s.pop('running'),status='interrupted_conservative_charge'))
        base=s['active_seconds']
        def account():
            s['active_seconds']=base+time.perf_counter()-start;r.write(sp,s)
        try:
            plan=register();zero_audit(plan);account()
            limit=min(5400,43200-plan['prior_active_seconds'])
            for i in range(3):
                for p in POLICIES:
                    dest=ROOT/f'worlds/{i:02d}.{p}.json'
                    if dest.exists():
                        assert r.read(dest)['identity']==r.fp(dict(protocol=r.fp(plan),case=plan['cases'][i],policy=p));continue
                    account();remaining=limit-s['active_seconds']-180
                    completed=list((ROOT/'worlds').glob('*.json'));observed=[r.read(x)['seconds']/168 for x in completed]
                    rate=max(observed) if observed else 1.5
                    todo=9-len(completed);estimate=rate*168*todo
                    r.write(ROOT/'estimate.json',dict(at=r.now(),remaining_trajectories=todo,seconds_per_gs=rate,estimated_seconds=estimate,
                        beijing_low=(datetime.now().astimezone()+timedelta(seconds=estimate)).isoformat(),beijing_high=(datetime.now().astimezone()+timedelta(seconds=estimate*1.75)).isoformat()))
                    if remaining<max(240,estimate*1.25) or budget()['attempted_gs']+168>1680:raise RuntimeError('Remaining hard budget does not support registered work; stopped at boundary')
                    if (ROOT/'PAUSE_REQUESTED').exists():raise RuntimeError('Paused at world boundary')
                    log=ROOT/f'worker.{i:02d}.{p}.log';command=[sys.executable,__file__,'--phase','worker','--index',str(i),'--policy',p]
                    with log.open('a',encoding='utf8') as f:
                        child=subprocess.Popen(command,stdout=f,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                        tick=time.perf_counter();s['running']=dict(index=i,policy=p,pid=child.pid,reserved_seconds=remaining,at=r.now());s['status']='running';account()
                        print(f"Started {i}/{p} PID={child.pid}; remaining activity {remaining:.0f}s; estimate {estimate:.0f}–{estimate*1.75:.0f}s",flush=True)
                        while child.poll() is None:
                            if time.perf_counter()-tick>=remaining:
                                subprocess.run(['taskkill','/PID',str(child.pid),'/T','/F'],capture_output=True);child.wait();break
                            time.sleep(2);account()
                        job=s.pop('running');job.update(seconds=time.perf_counter()-tick,exit_code=child.returncode);s['jobs'].append(job);account()
                        if child.returncode!=0:raise RuntimeError(f'Worker failed: {i}/{p}; see {log}')
                # Exact same-flow checks after the first complete three-arm world, then ETA refresh.
                summarize(plan);account()
            s['status']='evaluation_complete';account();report(plan);account()
            s['status']='complete';account();report(plan);account()
            if limit-s['active_seconds']>120:backup()
            account();r.write(ROOT/'final_receipt.json',dict(at=r.now(),active_seconds=s['active_seconds'],status=s['status'],physical=budget()))
        except BaseException as e:
            s['status']='stopped';s['error']=str(e);account()
            r.write(ROOT/'failure.json',dict(at=r.now(),error=str(e),traceback=traceback.format_exc()))
            if (ROOT/'protocol.json').exists():report(r.read(ROOT/'protocol.json'))
            raise
        finally:account()

def main():
    torch.set_num_threads(1)
    ap=argparse.ArgumentParser();ap.add_argument('--phase',choices=['all','register','audit','worker','report'],default='all');ap.add_argument('--index',type=int);ap.add_argument('--policy',choices=POLICIES);a=ap.parse_args()
    if a.phase=='all':all_phases()
    elif a.phase=='register':register()
    elif a.phase=='audit':zero_audit(register())
    elif a.phase=='worker':run_world(register(),a.index,a.policy)
    else:report(r.read(ROOT/'protocol.json'))

if __name__=='__main__':main()
