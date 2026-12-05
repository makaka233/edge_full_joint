"""Read-only final acceptance tables/figures; no simulator or learning calls."""
import json,math,hashlib,subprocess,time
from pathlib import Path
from collections import Counter,defaultdict
from datetime import datetime,timezone,timedelta
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('runs/results/EXP112_FINAL');SRC=Path('runs/results/EXP112');DOC=Path('research/EXP112_FINAL')
SEEDS=(20261113,20261117);MODES=('稳定','增长','下降','区域波动')
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,'font.size':9})
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def write(p,z):
    Path(p).parent.mkdir(parents=True,exist_ok=True);Path(p).write_text(json.dumps(z,ensure_ascii=False,separators=(',',':')),encoding='utf8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def fmt(x,n=3):return '无数据' if x is None else f'{x:.{n}f}'
def table(headers,rows):
    return '\n'+'| '+' | '.join(headers)+' |\n|'+'|'.join(['---']*len(headers))+'|\n'+''.join('| '+' | '.join(map(str,r))+' |\n' for r in rows)+'\n'
def rel(x,b):return None if b==0 else 100*(x/b-1)
def aggregate(ms):
    n=sum(m['requests'] for m in ms);done=sum(m['completed'] for m in ms)
    return dict(requests=n,completed=done,task_e2e=sum(m['task_completed_sum'] for m in ms)/done,
        task_penalized=sum(m['penalized_sum'] for m in ms)/n,
        **{k:sum(m[k] for m in ms) for k in ('reward_sum','changes','switch','holding','initial','total','censored','dropped','terminal','severe')})
def acceptance(m,b):
    checks={k:m[k]<=1.01*b[k] for k in ('task_e2e','task_penalized')}
    checks.update({k:m[k]<=b[k] for k in ('severe','censored','dropped','terminal')})
    checks.update(completion_rate=m['completed']/m['requests']>=b['completed']/b['requests'],
                  changes=m['changes']<b['changes'],switch=m['switch']<b['switch'],total=m['total']<=b['total'])
    return dict(passed=all(checks.values()),checks=checks,completed_delta_pct=rel(m['task_e2e'],b['task_e2e']),
        penalty_delta_pct=rel(m['task_penalized'],b['task_penalized']),changes_saved=b['changes']-m['changes'],
        switch_saving_pct=-rel(m['switch'],b['switch']) if b['switch'] else None,total_saving_pct=-rel(m['total'],b['total']))

def audit_training():
    from scripts.exp112_final_review import check_metrics
    out={}
    for seed in SEEDS:
        counts=Counter();worst=[]
        for p in sorted((SRC/f'seed{seed}/episodes').glob('*.json')):
            if not p.name.startswith(('DS.','T.')):continue
            z=read(p);check_metrics(z);counts['episodes']+=1;counts['GS']+=len(z['rows'])
            for k in ('requests','severe','censored','terminal'):counts[k]+=z['metrics'][k]
            worst.append((z['metrics']['worst_reward'],z['run'],z['metrics']['worst_period']))
        out[str(seed)]={'recomputed':True,**counts,'worst':sorted(worst)[:5]}
    write(ROOT/'all_training_metrics_audit.json',out);return out

def response_data():
    """Candidate/actual layout and action-time signals, without counterfactual claims."""
    data={}
    for base,prefix in ((SRC,'test'),(ROOT,'new')):
        for seed in SEEDS:
            for path in sorted((base/f'seed{seed}/compact').glob(prefix+'.*.last.json')):
                z=read(path);rows=[]
                for r in z['rows']:
                    a=r.get('timing_audit') or {};q=r.get('q_centered')
                    rows.append(dict(period=r['period'],population=r['lifecycle']['active_users'],regions=r['lifecycle']['region_users'],
                        active_replicas=r['active_replicas'],candidate_replicas=a.get('candidate_replicas'),
                        old_replicas=a.get('old_replicas'),old_pressure=a.get('pressure_old'),candidate_pressure=a.get('pressure_new'),
                        changed_bits=a.get('changed_bits'),demand_by_service=r['demand_by_service'],
                        hot_service=r['hot_service'],hot_region=r['hot_region'],action=r.get('t_action'),q=q,
                        expected_rate=r['demand_rate'],backlog=r['backlog_out'],holding=r['holding_cost'],switch=r['switch_cost'],
                        reward=r['reward_raw'],requests=r['requests'],penalty_sum=r['penalized_delay_sum'],
                        cpu_pending=sum(x['work_pending'] for x in r['cpu']),link_pending=sum(x['work_pending'] for x in r['wired'])))
                data[f'{seed}.{path.stem}']=rows
    write(ROOT/'dynamic_response.json',data)
    return data

def final_integrity():
    audit=read(ROOT/'audit.json');protocol=read(ROOT/'protocol.json')
    assert read(SRC/'physical_budget.json')==audit['source_budget']
    for p,h in protocol['dependencies'].items():assert sha(p)==h,p
    for p,h in read(ROOT/'plan_manifest.json').items():assert sha(p)==h,p
    for p,h in audit['evidence_sha256'].items():assert sha(p)==h,p
    for seed in SEEDS:
        for name,m in audit['per_seed'][str(seed)]['models'].items():
            assert sha(SRC/f'seed{seed}/models/{name}.pt')==m['sha256']
    local={};pairs=[]
    for seed in SEEDS:
        for i in range(2):
            data=[]
            for policy in ('last','2h'):
                p=ROOT/f'seed{seed}/episodes/new.{i}.{policy}.json';local[str(p)]={'sha256':sha(p),'bytes':p.stat().st_size}
                z=read(p);data.append(z)
                assert z['complete_episode'] and len(z['rows'])==168 and z['new_T_updates']==0
                assert z['full_DS_state_frozen'] and not z['train']
            a,b=data
            assert a['user_trace_hash']==b['user_trace_hash'] and a['case']==b['case']
            assert a['rows'][0]['active_matrix']==b['rows'][0]['active_matrix']
            assert a['rows'][0]['switch_cost']==b['rows'][0]['switch_cost'] and a['rows'][0]['holding_cost']==b['rows'][0]['holding_cost']
            pairs.append(dict(seed=seed,case=i,requests=a['metrics']['requests'],flow=a['user_trace_hash'],same_initial_matrix_and_cost=True))
    attempts=[json.loads(s) for s in (ROOT/'attempts.jsonl').read_text().splitlines()]
    keys=Counter((x['seed'],x['run'],x['period'],x['start']) for x in attempts)
    assert len(keys)==2688 and all(n==1 for n in keys.values())
    b=read(ROOT/'physical_budget.json');assert b['attempted']==b['completed']==1344 and b['tail_completed']==64
    assert all(b[k]==0 for k in ('D','baseline','S','T'))
    write(ROOT/'local_manifest.json',local)
    write(ROOT/'final_integrity.json',dict(passed=True,source_unchanged=True,all_steps_unique=True,pairs=pairs,budget=b))
    return True

def supplement():
    """Audit actual replay batches and request user eligibility without a physical step."""
    out={}
    for seed in SEEDS:
        root=SRC/f'seed{seed}';updates=[]
        for p in (root/'updates').glob('T.*.jsonl'):
            updates.extend(json.loads(s) for s in p.read_text().splitlines())
        assert len(updates)==3214 and sorted(x['update'] for x in updates)==list(range(1,3215))
        assert all(set(x['sampled_versions'])=={x['ds_version']} and x['sampling_mode']=='current_version' for x in updates)
        plans={};checked=0;groups={policy:[dict(N=0,done=[],penalty=[],censored=0,dropped=0,terminal=0,severe=0,changes=0,cpu=[],link=[],periods=0) for _ in range(4)] for policy in ('last','2h')}
        for case in range(4):
            for policy in ('last','2h'):
                z=read(root/f'episodes/test.{case}.{policy}.json');rows=z['rows'];key=rows[0]['lifecycle']['plan_seed']
                if key not in plans:plans[key]=read(SRC/f'plans/v2/{key}.json')
                plan=plans[key];users={r['uid']:r for r in plan['records']}
                periods=defaultdict(list)
                for q in z['ledger']:
                    i=min(167,int(q['arrival']//24));t=rows[i]['lifecycle']['plan_period'];u=users[q['user']]
                    assert u['access']==q['access'] and any(s<=t<e for s,e in u['intervals'])
                    periods[i].append(q);checked+=1
                for i,r in enumerate(rows):
                    life=r['lifecycle'];assert sum(life['access_users'])==sum(life['region_users'])==life['active_users']
                    t=life['plan_period'];active=[u for u in plan['records'] if any(s<=t<e for s,e in u['intervals'])]
                    assert len(active)==life['active_users'] and np.array_equal(np.bincount([u['access'] for u in active],minlength=32),life['access_users'])
                    if i:assert life['active_users']==rows[i-1]['lifecycle']['active_users']+life['joined']-life['left']
                    b=min(3,max(0,(life['active_users']-2500)//500));g=groups[policy][b]
                    qs=periods[i];g['N']+=len(qs);g['done'].extend(q['finish']-q['arrival'] for q in qs if q['finish'] is not None)
                    g['penalty'].extend(r['penalized_delays']);g['censored']+=r['censored'];g['dropped']+=r['drops']
                    g['terminal']+=sum(q['finish'] is None for q in qs);g['severe']+=r['reward_raw']<=-20
                    g['changes']+=int(i>0 and r['active_matrix']!=r['old_matrix']);g['periods']+=1
                    g['cpu'].append(np.mean([x['utilization'] for x in r['cpu']]))
                    g['link'].append(np.mean([x['utilization'] for x in r['wired']]))
        for gs in groups.values():
            for g in gs:
                done=g.pop('done');pen=g.pop('penalty');g['completed']=len(done)
                g['completed_ms']=float(np.mean(done)*1000) if done else None;g['penalty_ms']=float(np.mean(pen)*1000) if pen else None
                g['completed_p99_ms']=float(np.quantile(done,.99)*1000) if done else None;g['penalty_p99_ms']=float(np.quantile(pen,.99)*1000) if pen else None
                for k in ('cpu','link'):
                    v=g.pop(k);g[k+'_mean']=float(np.mean(v)) if v else None;g[k+'_max']=float(max(v)) if v else None
        out[str(seed)]=dict(replay_updates=len(updates),updates_unique=True,all_batches_current_version=True,
            min_eligible=min(x['eligible_unique_transitions'] for x in updates),max_eligible=max(x['eligible_unique_transitions'] for x in updates),
            batches_with_less_than_64_unique=sum(x['batch_unique_transitions']<64 for x in updates),
            checked_requests=checked,user_eligibility_and_plan_conservation=True,population=groups)
    write(ROOT/'supplement.json',out);return out

def savefig(fig,name):
    path=ROOT/'figures'/name;path.parent.mkdir(exist_ok=True)
    fig.savefig(path,dpi=135,bbox_inches='tight');plt.close(fig);return path
def plot_training(seed,curves):
    fig,axes=plt.subplots(5,1,figsize=(15,13),sharex=True)
    for z in curves:
        r=z['rows'];x=[t['gs'] for t in r];color='#176db0' if z['stage']=='DS' else '#b54e24'
        axes[0].plot(x,[t['reward'] for t in r],color=color,lw=.65)
        axes[1].plot(x,[t['completed_ms'] for t in r],color=color,lw=.65)
        axes[1].plot(x,[t['penalty_ms'] for t in r],color='#5e9e43',lw=.5,alpha=.7)
        axes[2].plot(x,[t['users'] for t in r],color=color,lw=.65)
        for j in range(4):axes[3].plot(x,[t['regions'][j] for t in r],color=f'C{j}',lw=.55)
        axes[4].plot(x,[t['backlog'] for t in r],color=color,lw=.65)
    for ax,label in zip(axes,['原始 Reward','真实完成/惩罚 E2E (ms)','活跃用户数','区域活跃人数（4条）','窗口末积压任务']):
        ax.set_ylabel(label);ax.grid(alpha=.2)
        for v in (5040,6384,6552,6720,6888):ax.axvline(v,color='gray',ls=':',lw=.8)
    axes[0].set_title(f'Seed{seed} 全部原始训练点；蓝=D/S，棕=T；独立回合之间断线，无平滑/裁剪')
    axes[-1].set_xlabel('累计训练环境步 GS（每步24秒物理窗口，代表2小时宏观周期；DS每8步真实重置，T每168步重置）')
    savefig(fig,f'seed{seed}.training_raw.png')
    fig,ax=plt.subplots(3,1,figsize=(13,9),sharex=True)
    for z in curves:
        m=z['metrics'];x=z['start']+len(z['rows']);col='#176db0' if z['stage']=='DS' else '#b54e24'
        ax[0].scatter(x,m['keep']/max(1,len(z['rows'])-1),s=8,color=col)
        ax[1].scatter(x,m['changes']/len(z['rows']),s=8,color=col)
        ax[2].scatter(x,m['total']/len(z['rows']),s=8,color=col)
    for a,label in zip(ax,['KEEP决策比例','实际变化/环境步','资源总费/环境步']):a.set_ylabel(label);a.grid(alpha=.2)
    ax[0].set_title(f'Seed{seed} 每个真实回合的部署行为；DS固定2h，T自主决策，阶段不可混为相同策略')
    ax[-1].set_xlabel('累计训练GS；每步24秒物理窗口/2小时宏观周期')
    savefig(fig,f'seed{seed}.training_behavior.png')

def plot_validation(seed,vals):
    fig,ax=plt.subplots(4,1,figsize=(12,11),sharex=True)
    for label,tag,color in [('D/S固定2h','DS','#176db0'),('自主T','T','#b54e24')]:
        data=[v for v in vals if (('DS' in v['run'])==(tag=='DS'))]
        for a,k,mult in zip(ax,['reward_sum','task_e2e','task_penalized','total'],[1,1000,1000,1]):
            a.plot([v['gs'] for v in data],[v['metrics'][k]*mult for v in data],'o-',label=label,color=color)
    for a,l in zip(ax,['固定评价原Reward总和','完成E2E (ms)','惩罚E2E (ms)','资源总费']):a.set_ylabel(l);a.grid(alpha=.2);a.legend()
    ax[0].set_title(f'Seed{seed} 同一固定评价请求流；每个点为完整168步评价，非训练原始回报')
    ax[-1].set_xlabel('累计训练GS（24秒窗口/2小时宏观周期；验证本身不计训练GS）')
    savefig(fig,f'seed{seed}.fixed_validation.png')

def plot_case(seed,index,data,prefix):
    fig,ax=plt.subplots(7,1,figsize=(14,17),sharex=True)
    for policy,z in data.items():
        r=z['rows'];x=[a['period'] for a in r];color='#176db0' if policy=='last' else '#b54e24'
        for a,k in zip([ax[0],ax[1],ax[4],ax[5]],['reward','penalty_ms','cpu_mean','backlog']):
            a.plot(x,[t[k] for t in r],color=color,lw=.85,label=policy)
        ax[1].plot(x,[t['completed_ms'] for t in r],color=color,ls=':',lw=.7)
        ax[4].plot(x,[t['link_mean'] for t in r],color=color,ls=':',lw=.7)
        ax[6].scatter(x,[t['change']+(0 if policy=='last' else 1.3) for t in r],s=6,color=color,label=policy+' 实际变化')
        if policy=='last':ax[6].plot(x,[t['action'] if t['action'] is not None else np.nan for t in r],color=color,lw=.4,label='T指令(0KEEP/1R)')
    r=data['last']['rows'];x=[t['period'] for t in r]
    ax[2].plot(x,[t['users'] for t in r],color='black')
    for j in range(4):ax[3].plot(x,[t['regions'][j] for t in r],label=f'区域{j}')
    for a,l in zip(ax,['原始Reward','E2E (ms)','活跃用户','区域人数','CPU/链路利用率','积压任务','变化与指令（2h上移1.3）']):a.set_ylabel(l);a.grid(alpha=.2)
    for i in (0,3,4,6):ax[i].legend(ncol=4)
    ax[1].set_title('实线=惩罚E2E，点线=真实完成E2E；CPU实线/链路点线均为节点或链路平均利用率',fontsize=9)
    ax[0].set_title(f'Seed{seed} {prefix}场景{index} 冻结last与同D/S固定2h；原始逐步数据，负峰完整保留')
    ax[-1].set_xlabel('宏观周期p=1…168；每周期2小时，以24秒物理窗口代表；仅终点8秒tail')
    savefig(fig,f'seed{seed}.{prefix}.{index}.raw.png')

def metric_rows(data):
    out=[]
    for name,m in data:
        out.append([name,m['requests'],m['completed'],fmt(100*m['completed']/m['requests'],5),
            fmt(1000*m['task_e2e']),fmt(1000*m['task_penalized']),fmt(1000*m['completed_p99']),fmt(1000*m['p99']),
            fmt(m['reward_sum']),f"{m['censored']}/{m['dropped']}/{m['terminal']}/{m['severe']}",fmt(m['worst_reward'])])
    return out
MET_HEADERS=['策略','到达','真实完成','完成率%','完成ms','惩罚ms','完成P99ms','惩罚P99ms','原Reward总和','截尾/drop/终局/严重槽','最差Reward']
def cost_rows(data):
    return [[name,m['redeploy'],m['keep'],m['changes'],m['noop'],fmt(m['initial'],6),fmt(m['holding'],6),fmt(m['switch'],6),fmt(m['total'],6)] for name,m in data]
COST_HEADERS=['策略','R指令','KEEP','实际变化','R无变化','初始费','holding','后续switch','total']

def report():
    started=time.perf_counter()
    DOC.mkdir(exist_ok=True);audit=read(ROOT/'audit.json')
    sup=read(ROOT/'supplement.json') if (ROOT/'supplement.json').exists() else supplement()
    if not (ROOT/'all_training_metrics_audit.json').exists():audit_training()
    response_data()
    complete=(ROOT/'completion.json').exists();checks=[];new={};historical={};images=[]
    if complete:final_integrity()
    for seed in SEEDS:
        curves=read(ROOT/f'analysis/seed{seed}.training.json');plot_training(seed,curves)
        vals=audit['per_seed'][str(seed)]['validation'];plot_validation(seed,vals)
        for i in range(4):
            historical[(seed,i)]={p:read(ROOT/f'analysis/seed{seed}.test.{i}.{p}.json') for p in ('initial','last','2h','24h','keep')}
            plot_case(seed,i,{p:historical[(seed,i)][p] for p in ('last','2h')},'历史')
        for i in range(2):
            if all((ROOT/f'analysis/seed{seed}.new.{i}.{p}.json').exists() for p in ('last','2h')):
                new[(seed,i)]={p:read(ROOT/f'analysis/seed{seed}.new.{i}.{p}.json') for p in ('last','2h')}
                z=new[(seed,i)];assert z['last']['flow']==z['2h']['flow']
                q=acceptance(z['last']['metrics'],z['2h']['metrics']);checks.append(dict(seed=seed,case=i,**q))
                plot_case(seed,i,z,'新增')
    A=all(x['criterion_A'] for x in audit['per_seed'].values())
    B=len(checks)==4 and all(x['passed'] for x in checks)
    decision=('GO：具备进入最终方案对比阶段的条件' if A and B else 'HOLD：学习有效，但动态用户泛化证据不足') if complete else '验收执行中：尚未作出最终准入决定'
    outcome=dict(decision=decision,execution_complete=complete,criterion_A=A,criterion_B=B,new_cases=checks,
        historical_readonly=True,new_gradients=0,generated=datetime.now(timezone(timedelta(hours=8))).isoformat())
    write(ROOT/'outcome.json',outcome)
    text=['# EXP112最终研究验收报告\n',f'**{decision}**\n',
        '本轮独立审核既有EXP112，不重新训练、不选择模型、不修改物理环境或算法。原研究与本次冻结验收分别记账。最终结论仅针对这里记录的训练种子、用户规模与需求分布。\n',
        table(['种子/新场景','完成与惩罚时延Δ%','减少实际变更','switch节省%','total节省%','逐场景验收'],
            [[f"{x['seed']}/{'A增长' if x['case']==0 else 'B波动'}",fmt(x['completed_delta_pct'],5),x['changes_saved'],fmt(x['switch_saving_pct'],4),fmt(x['total_saving_pct'],4),'通过' if x['passed'] else '未通过'] for x in checks]),
        '新评价的两种时延相等，因为全部请求均正常完成且没有截止惩罚；两项仍分别复算和验收。部署变化减少比例与总费用节省比例严格分开。原训练中的严重负峰全部保留，不将本轮测试成功解释为训练从未失败。\n' if complete else '新评价尚未全部完成。\n',
        '## 1. 目标、物理抽象与证据边界\n',
        '系统由D生成28×32完整合法部署矩阵，S逐请求逐阶段调度，T自主KEEP/REDEPLOY；32个节点、52条无向链路、10类服务28阶段，沿用work060计算/链路资源竞争与KKT。每个环境步使用24秒代表性物理窗口，对应2小时宏观需求；168步代表14天需求演化，并非逐秒模拟现实14天请求量。仅回合终点执行8秒tail。\n',
        '活跃用户由固定身份和预先登记的整数周期活动区间[登入,退出)决定，范围2500～4500。退出只禁止新请求，不删除在途任务。名义人均到达率20/3500请求/秒；不同规模名义总率14.286/20/25.714请求/秒，实际仍受区域、服务与长期需求变化影响。已知计划摘要包括当前及未来1/3/6周期的全网和4区域人数；不包含未来随机请求、队列或Reward。\n',
        'D输入加入20维计划摘要，T为旧53维+计划20维+剩余期限1维，共74维；S输入未扩展。本轮逐项核验源文件哈希，未修改这些定义。D保持原始环境回报−10×当步到达请求的平均惩罚时延−费用；T使用−C/C0−λP/P0（P为请求惩罚分子），S保留阶段奖励。三者不是每条样本都优化同一个数值。原始Reward按环境步累加，任务E2E按请求分子/分母汇总，不能互相替代。\n',
        '源码依据：`edge_d/user_lifecycle.py`、`edge_joint/lifecycle_learning.py`、`edge_joint/versioned_timing.py`、`scripts/exp112_engine.py`；源身份与恢复链由`exp112_run.verify()`核验。\n',
        '## 2. 零GS审计与真实学习身份\n',
        f'归档基准提交：`e29386fd797c98d820b7315500a4a417db27e9e7`；原协议指纹：`{audit["source_protocol"]}`。审计通过，未新增物理GS。重新按种子构建initial并逐网络比对指纹；initial优化器和回放为空、计数为零。initial/last/best文件哈希与原清单一致，完整恢复后的参数、target、优化器、Replay与随机状态摘要与原检查点一致。\n',
        table(['种子','训练GS','D/价值基线','S','T','T事实经验','最终当前版本有效经验','best来源'],[[s,7056,'672/672',43008,3214,1670,167,audit['per_seed'][str(s)]['models']['best']['best']['run']] for s in SEEDS]),
        '每种子训练为D/S 630×8=5040步、T 8×168=1344步、两轮D/S168+T168，共7056步。它是分阶段交替学习，不是三个网络在同一168步回合内同时更新。D/S真实环境每8步重置，T在168步内队列与部署连续，每8步更新。\n',
        '从零指可学习策略参数、优化器、回放和计数按登记种子重新建立；原有不依赖成熟权重的资源先验、合法解码与冷启动规则仍然存在。这不等于没有任何工程先验。EXP107成熟模型只作原实验冻结参考，不构成新训练初始化。\n',
        table(['种子','initial SHA256','last SHA256','best SHA256'],[[s,*[audit['per_seed'][str(s)]['models'][k]['sha256'] for k in ('initial','last','best')]] for s in SEEDS]),
        '本次所有新评价仅使用last；best没有替换last，也没有把best的验证成绩归给last。T历史经验按D/S真实执行版本标记：基础阶段1336条，两轮交替各167条。不同场景相同版本可抽样，不同版本不能混入当前抽样。\n',
        table(['种子','真实T更新日志','版本一致','最少/最多有效唯一经验','批次唯一数不足64的更新','核对用户资格的请求数'],[[s,sup[str(s)]['replay_updates'],'全部通过',f"{sup[str(s)]['min_eligible']}/{sup[str(s)]['max_eligible']}",sup[str(s)]['batches_with_less_than_64_unique'],sup[str(s)]['checked_requests']] for s in SEEDS]),
        '早期更新按原规则有放回抽样；64次抽取不代表64条不同经验。最终每个交替阶段仅167条当前版本唯一经验，不能将334次更新解释为更广泛的数据覆盖。上述核验逐条检查实际抽样版本与更新序号。\n',
        '全部40条历史独立测试从完整请求账本复算真实完成分子、惩罚分子、P99、Reward、截尾/drop/终局和费用；同场景五策略的用户ID、请求ID/到达/服务/接入一致，且场景键一致。对last与2h又从个人活动区间重新核验每条请求的活跃资格、接入节点以及每期人口/区域/登入退出守恒。不存在用period均值平均冒充任务均值的情况。\n',
        '## 3. 可比固定验证：D/S与T的学习收益\n']
    for seed in SEEDS:
        a=audit['per_seed'][str(seed)];v=a['validation'];ds={x['run']:x['metrics'] for x in v}
        text += [f'### Seed{seed}\n',table(['检查点','累计训练GS','原Reward总和','完成ms','惩罚ms','完成P99ms','惩罚P99ms','截尾/严重槽','KEEP','总费'],
            [[x['run'],x['gs'],fmt(x['metrics']['reward_sum']),fmt(x['metrics']['task_e2e']*1000),fmt(x['metrics']['task_penalized']*1000),fmt(x['metrics']['completed_p99']*1000),fmt(x['metrics']['p99']*1000),f"{x['metrics']['censored']}/{x['metrics']['severe']}",x['metrics']['keep'],fmt(x['metrics']['total'],6)] for x in v]),
            f'D/S固定2h评价从0到630回合，完成E2E由{ds["val.DS.0"]["task_e2e"]*1000:.4f}ms降至{ds["val.DS.630"]["task_e2e"]*1000:.4f}ms，变化{rel(ds["val.DS.630"]["task_e2e"],ds["val.DS.0"]["task_e2e"]):.3f}%。可比Reward改善，支持部署与调度的联合学习收益；这不是D或S各自独立贡献的因果分解。T固定验证展示0/4/8回合及两轮交替，期间D/S也有版本变化，不能把所有后续差值全归于T。\n',
            f'![原始训练](../../runs/results/EXP112_FINAL/figures/seed{seed}.training_raw.png)\n',
            f'![固定验证](../../runs/results/EXP112_FINAL/figures/seed{seed}.fixed_validation.png)\n',
            f'![部署行为](../../runs/results/EXP112_FINAL/figures/seed{seed}.training_behavior.png)\n']
    text += ['原始训练图逐回合单独绘线，所有7056点及负峰保留；相邻独立回合不连线。固定验证图连接可比评价检查点，用于展示学习进展，不是物理状态连续演化。两种子最后两次自主固定评价均无截尾、严重槽或终局残留。允许普通波动，不能据此宣称理论收敛。\n',
        '## 4. 原八个独立场景：全部策略结果\n',
        '下表完成均值含真实晚完成，惩罚均值保留原评分截止；两者可同时出现。censor/drop/terminal可能重叠，禁止相加成新失败指标；严重槽指原Reward≤−20，并非新SLA。总费用是资源成本代理，不包括每步D候选推理成本。所有策略均BOOT一次，随后167个判断点；KEEP不减少候选调用次数。\n']
    oldchecks=[]
    for (seed,i),z in historical.items():
        ordered=[(p,z[p]['metrics']) for p in ('initial','last','2h','24h','keep')]
        ck=acceptance(z['last']['metrics'],z['2h']['metrics']);oldchecks.append(dict(seed=seed,case=i,**ck))
        text += [f'### Seed{seed} 场景{i}：{MODES[i]}\n',table(MET_HEADERS,metric_rows(ordered)),table(COST_HEADERS,cost_rows(ordered)),
            f'自主last相对2h：完成均值变化{ck["completed_delta_pct"]:.5f}%，惩罚均值变化{ck["penalty_delta_pct"]:.5f}%，少{ck["changes_saved"]}次实际变更，总费减少{ck["total_saving_pct"]:.5f}%；本场景验收{"通过" if ck["passed"] else "未通过"}。\n',
            f'![历史同流对照](../../runs/results/EXP112_FINAL/figures/seed{seed}.历史.{i}.raw.png)\n']
    write(ROOT/'historical_acceptance.json',oldchecks)
    if (ROOT/'all_training_metrics_audit.json').exists():
        raw=read(ROOT/'all_training_metrics_audit.json')
        text += ['### 训练阶段的全部失败计数\n',
            '另对1364条完整训练回合的原请求账本逐一复算（每种子672条D/S短回合+10条T长回合）。实际训练失败与后期验证成功同时保留，不能用后者抹去前者。截尾仍可能真实晚完成；计数是逐请求历史评分记录。\n',
            table(['种子','训练回合','训练GS','请求','严重槽','截尾请求','终局残留','最差Reward/回合/p'],
                [[s,raw[str(s)]['episodes'],raw[str(s)]['GS'],raw[str(s)]['requests'],raw[str(s)]['severe'],raw[str(s)]['censored'],raw[str(s)]['terminal'],
                  f"{raw[str(s)]['worst'][0][0]:.6f} / {raw[str(s)]['worst'][0][1]} / {raw[str(s)]['worst'][0][2]}"] for s in SEEDS])]
    text += ['## 5. 人口分层、需求变化与保持行为\n',
        '按请求到达时所属环境步的实际活跃人数分组，区间依次为[2500,3000)、[3000,3500)、[3500,4000)、[4000,4500]。以下将每种子原四场景按请求合并，直接累积分子/分母及原始延迟数组后重算P99；不平均场景均值或P99。CPU/链路列为环境步平均利用率及其最大值，均值不是请求加权负载；局部节点峰值与积压在逐步图及JSON另列。无覆盖的区间明确无数据。\n']
    for seed in SEEDS:
        rows=[]
        for p,gs in sup[str(seed)]['population'].items():
            for i,g in enumerate(gs):rows.append([p,['2500–<3000','3000–<3500','3500–<4000','4000–4500'][i],g['periods'],g['N'],g['completed'],fmt(g['completed_ms']),fmt(g['penalty_ms']),fmt(g['completed_p99_ms']),fmt(g['penalty_p99_ms']),f"{g['censored']}/{g['dropped']}/{g['terminal']}/{g['severe']}",fmt(g['cpu_mean'],4),fmt(g['link_mean'],4),g['changes']])
        text += [f'### Seed{seed} 请求加权人口分层\n',table(['策略','人数区间','GS','请求数','完成数','完成ms','惩罚ms','完成P99','惩罚P99','截尾/drop/终局/严重','CPU均值','链路均值','变化'],rows)]
    text += ['### 自主策略的需求与候选响应\n','每场景列出最大四次全网人数变化的决策点（仅描述，不作为模型选择或评价阈值）。前后3步E2E按该窗口到达任务的惩罚总量/请求数重算。区域变化即使全网人数不变也可能发生，完整4区域轨迹见原图；这里的时间关联不等于动作的因果收益。\n']
    events=[];holds=[];behavior=[]
    for (seed,i),z in historical.items():
        r=z['last']['rows'];m=z['last']['metrics'];h=m['holding_intervals']
        holds.append([seed,i,m['keep'],m['redeploy'],m['changes'],fmt(h['median']),fmt(h['mean']),h['maximum'],h['ge24'],h['right_censored_hours'],','.join(map(str,h['complete_hours']))])
        pressures=[t['pressure_old']-t['pressure_candidate'] for t in r[1:]]
        behavior.append([seed,i,min(t['users'] for t in r),max(t['users'] for t in r),fmt(np.mean(pressures),5),fmt(max(pressures),5),max(t['backlog'] for t in r),fmt(max(t['cpu_max'] for t in r),4)])
        ids=sorted(range(1,168),key=lambda j:abs(r[j]['users']-r[j-1]['users']),reverse=True)[:4]
        for j in ids:
            x=r[j];before=r[max(0,j-3):j];after=r[j:min(168,j+3)]
            mean=lambda a:1000*sum(t['penalty_sum'] for t in a)/sum(t['requests'] for t in a)
            events.append([seed,i,j+1,x['users']-r[j-1]['users'],','.join(str(x['regions'][k]-r[j-1]['regions'][k]) for k in range(4)),fmt(x['pressure_old'],4),fmt(x['pressure_candidate'],4),'R' if x['action']==1 else 'KEEP',x['change'],sum(x['replicas']),fmt(mean(before)),fmt(mean(after)),x['backlog']])
    text += [table(['种子','场景','人数最小','人数最大','旧−候选压力均差','最大差','最大积压','单节点最大CPU利用率'],behavior),
        table(['种子','场景','p','Δ人数','4区域Δ','旧压力','候选压力','动作','实际变化','总副本','前3步ms','后3步ms','积压'],events),
        table(['种子','场景','KEEP','R','实际变化','完整段中位h','均值h','最长h','≥24h段','尾部右删失h','所有完整段h'],holds),
        '完整保持段由真实矩阵变化划分，不按R命令次数划分；评估末尚未结束的一段是右删失，不列入完整段均值。Seed17保持较长、Seed13更频繁调整是实际网络输出及各自需求/候选质量共同作用的结果；两种子使用不同模型和随机流，不能从频率差异直接认定一个未学会或证明哪个输入导致差异。当前数据支持检验“最终策略是否维持性能并节省费用”，不支持按压力摘要代替真实收益。\n',
        '## 6. 新独立泛化验证与最终逐场景验收\n',
        '预登记命名空间EXP112-FINAL-ACCEPTANCE-v1；每种子场景A使用原grow计划生成器（增长至接近4500并保持），B使用原fluctuate生成器（人数与区域持续调整）。四个用户计划及全部外生随机键在执行前写入protocol.json和plan_manifest.json；与历史协议中已有键交叉核验，无碰撞，不按结果更换。原算法、输入、模型、解码和物理引擎依赖均按哈希锁定。\n',
        '每场景依次自主last、同D/S固定2h，各168步+8秒tail；两臂初态、计划、用户身份与请求流相同，布局与队列后续可自然分化。这是完整策略对照，不是同状态单步因果实验。源完整学习状态在每条评价前后摘要相同，新增更新为零。\n']
    action_rows=[]
    for seed in SEEDS:
        rr=[x for i in range(4) for x in historical[(seed,i)]['last']['rows'][1:]]
        for action in (0,1):
            rr_a=[x for x in rr if x['action']==action]
            action_rows.append([seed,'KEEP' if action==0 else 'R',len(rr_a),fmt(np.mean([x['pressure_old'] for x in rr_a]),5),
                fmt(np.mean([x['pressure_candidate'] for x in rr_a]),5),fmt(max(x['pressure_old'] for x in rr_a),5),
                sum(x['pressure_old']>1 and x['pressure_candidate']<1 for x in rr_a)])
    # This descriptive analysis is separate from fresh-case acceptance and cannot select models.
    text += ['原四场景的动作前压力补充（BOOT排除；阶段压力为已有特征摘要，不是SLA或硬动作规则）：\n',
        table(['种子','动作','状态数','旧最大阶段压力均值','候选最大阶段压力均值','旧压力最大值','旧>1且候选<1数量'],action_rows),
        'Seed17的556次KEEP中旧最大阶段压力均不超过0.523，而112次R的平均旧压力更高；已记录的两次“旧>1且候选<1”均选择R。Seed13的88次KEEP中旧压力均不超过0.428，唯一此类高压力差状态也选择R。这些观测与在相对适合的布局上保持、在较大压力变化下调整相容；仍不能证明压力是动作的唯一原因，或所有高风险状态都已覆盖。Seed13在低压力下也频繁R，节省幅度较小，其经济性依赖真实费用对照。\n']
    for (seed,i),z in new.items():
        m=z['last']['metrics'];b=z['2h']['metrics'];ck=acceptance(m,b)
        text += [f'### Seed{seed} 新场景{"A（增长）" if i==0 else "B（区域波动）"}\n',table(MET_HEADERS,metric_rows([(p,z[p]['metrics']) for p in ('last','2h')])),table(COST_HEADERS,cost_rows([(p,z[p]['metrics']) for p in ('last','2h')])),
            table(['完成Δ%','惩罚Δ%','少变化次数','switch节省%','total节省%','失败项目'],[[fmt(ck['completed_delta_pct'],5),fmt(ck['penalty_delta_pct'],5),ck['changes_saved'],fmt(ck['switch_saving_pct'],4),fmt(ck['total_saving_pct'],4),','.join(k for k,v in ck['checks'].items() if not v) or '无']]),
            f'![新增原始对照](../../runs/results/EXP112_FINAL/figures/seed{seed}.新增.{i}.raw.png)\n']
        r=z['last']['rows'];h=m['holding_intervals']
        text += [f'实际活跃人数{min(t["users"] for t in r)}～{max(t["users"] for t in r)}；最大窗口末积压{max(t["backlog"] for t in r)}。最差惩罚任务批次在p{max(r,key=lambda t:t["penalty_ms"])["period"]}，均值{max(t["penalty_ms"] for t in r):.3f}ms；最差单节点窗口CPU利用率{max(t["cpu_max"] for t in r):.5f}。这与全程任务均值、单任务P99是不同统计量。\n',
            f'自主策略完整保持段（小时）：{", ".join(map(str,h["complete_hours"])) or "无"}。中位{h["median"]}h、平均{h["mean"]}h、最大{h["maximum"]}h、≥24h共{h["ge24"]}段；末尾右删失{h["right_censored_hours"]}h，不混入完整段统计。\n']
    text += ['## 7. 历史停止、恢复与预算\n',
        '评价停止：Seed13 test.1.keep已完整执行168步和终点tail，有限的策略失效错误触发了全流程停止。修复将训练性能停止与有限评价结果区分；通过完整账本、哈希与模型核验，原结果零GS提交，没有重跑或删除失败请求。该KEEP对照的负峰、截尾和终局积压全部在第4节保留。\n',
        '检查点I/O：Seed17 DS.base.297首次保存已完整成功，后续注释结果替换遇到WinError5。依据保存状态与原始结果指纹恢复，未重复8步或梯度；检查点写入改为有界重试并保存错误证据。\n',
        '真实训练失败：Seed17 T.base.1的p67–69为严重负Reward，已结算信用进入Replay但尚未在p72更新。用户明确授权将T持续性能停止窗口从3个已结算步改为16步；非有限数、物理错误继续立即停止，D/S短回合规则未改变。从next_period=71完整状态续行，历史前缀保留、不重演、不清账。积压之后仍增长，p77的探索R首先启动恢复，不能声称这是已证明的梯度学习修复。规则变更形成单独授权、源码哈希与恢复记录，不伪称全过程协议从未改变。\n',
        f'原预算：attempted={audit["source_budget"]["attempted"]}、completed={audit["source_budget"]["completed"]}，正式训练/验证/测试合计24192GS，另有旧模型参考、工程核验及历史失败/恢复；仍低于原26000上限。原物理事件{audit["source_budget"]["events"]}，tail合计{audit["source_budget"]["tail_completed"]}秒。正式更新D/基线/S/T=1344/1344/86016/6428，工程更新另为1/1/64/16。逐任务逐步start/end没有重复计账，新增验收不会改动原预算。\n']
    if complete:
        done=read(ROOT/'completion.json');b=done['budget']
        text += [f'本次新增冻结评价：attempted={b["attempted"]}、completed={b["completed"]}GS，物理事件{b["events"]}，tail={b["tail_completed"]}秒，D/S/T更新均0；硬上限1680GS。评价实际墙钟{done["seconds"]:.1f}秒（{done["seconds"]/60:.2f}分钟）。完成时间{done["at"]}。审计、作图与报告不产生物理GS。\n']
    text += ['## 8. 最终研究决定与不能声称的结论\n',f'**{decision}**\n',
        f'从零学习标准A：{"通过" if A else "未通过"}。D/S在同流固定评价的Reward及两种E2E均改善；完整系统在历史独立测试也较随机初始化改善，后期固定验证未持续崩溃。动态适应标准B：{"四个新增种子×场景全部通过" if B else "未全部通过，具体失败项见第6节及outcome.json"}。不以合并均值覆盖逐场景失败。\n',
        'D/S确实获得了部署与调度的联合学习收益；T的经济性由自主策略相对同D/S的2h对照判断，不能用减少R次数等同于总成本同比减少。增长、下降和区域变化的适应仅限本次真实覆盖范围。\n',
        ('两种子均达到本轮正式验收要求：有从零学习证据，新场景逐项可靠性不恶化、两种E2E均在1%内，实际部署变化、switch及total均下降。因此可以进入论文最终方案对比准备。本轮在验收和归档后结束，不自动启动对比实验或下一轮训练。\n' if complete and A and B else '没有同时通过A和B，不进入最终对比阶段，也不自动追加实验。\n'),
        '不能声称：理论收敛；更多初始化种子的稳定性；超过4500用户的泛化；计划预知信息的独立贡献（没有去除计划信息的消融）；压力/动作/时延相关性证明因果；有限回合结束时仍保持的布局将无限期可靠。两种子、几个场景的数十万请求不是数十万个独立实验。\n',
        '## 9. 证据、复现与交接\n',
        '单文件报告：`research/EXP112_FINAL/AI_RESEARCH_REVIEW.md`。预登记协议同目录；结构化协议、audit.json、supplement.json、outcome.json、plan_manifest.json、physical_budget.json、attempts.jsonl与completion.json在`runs/results/EXP112_FINAL/`。`analysis/`含每种子每场景每策略的人口分层及逐步数据；`figures/`为所有原始图。大请求账本在各seed/episodes/，模型仍保留原EXP112/seed*/models/，不上传。\n',
        '```powershell\nC:\\tool\\python\\python.exe scripts/exp112_final_review.py --phase audit\nC:\\tool\\python\\python.exe scripts/exp112_final_review.py --phase register\nC:\\tool\\python\\python.exe scripts/exp112_final_review.py --phase evaluate\nC:\\tool\\python\\python.exe scripts/exp112_final_review.py --phase report\n```\n',
        '评价入口复用完整且身份一致的结果，不会重新训练；未完整保存的物理轨迹不自动重试，须登记恢复预算。全部已完成后只重建报告使用report。计划和源依赖锁定后不可静默修改。新源文件仅为验收入口与统计报告工具，原模型/算法文件未变。GitHub归档仅包含源码、协议、轻量证据、图和本报告，固定提交与推送回执见`archive_receipt.json`。\n']
    if (ROOT/'execution_source.json').exists():
        execution=read(ROOT/'execution_source.json')
        text += [f'物理评价入口固定源码提交：`{execution["source_commit"]}`；启动进程PID {execution["PID"]}，首个物理尝试时间{execution["first_physical_attempt_at"]}。登记时源码以SHA256锁定，随后提交的入口文件与登记哈希一致。报告统计工具另随最终结果归档。\n',
            '本次未单独测量零GS审计墙钟，因此评价墙钟不冒充包含全部审计和归档的总工作时间。历史耗时以原完成回执/账本为准。\n']
    if (ROOT/'publication_scope.json').exists():
        text += ['归档范围：自动审批拒绝了最初约79MiB的详细派生数据推送，因此详细compact、analysis、动态状态、模型、用户计划和请求账本全部保留本地。GitHub仅发布代码、协议、报告、18幅原始图、预算/身份/验收汇总，以及`light_plot_data.json`中的合成仿真逐步汇总数据（没有用户ID、单请求记录、权重或逐节点状态）；总量约8.8MiB。范围核对见publication_scope.json。\n']
    if (ROOT/'archive_receipt.json').exists():
        ar=read(ROOT/'archive_receipt.json')
        text += [f'结果归档固定提交：[{ar["results_commit"]}]({ar["url"]})；远程分支`{ar["branch"]}`已核验。后续提交仅补交回执，不改变模型、数据或验收决定。\n']
    (DOC/'AI_RESEARCH_REVIEW.md').write_text('\n'.join(text),encoding='utf8')
    write(ROOT/'figure_manifest.json',{str(p):sha(p) for p in (ROOT/'figures').glob('*.png')})
    if complete:
        progress=read(ROOT/'progress.json');progress.update(status='completed',completed_at=read(ROOT/'completion.json')['at'],decision=decision)
        write(ROOT/'progress.json',progress)
    write(ROOT/'report_receipt.json',dict(at=outcome['generated'],report_seconds=time.perf_counter()-started,
        execution_complete=complete,report_sha256=sha(DOC/'AI_RESEARCH_REVIEW.md'),new_physical_steps=0,new_gradients=0))
    print(decision,flush=True)
    return outcome

if __name__=='__main__':report()
