"""EXP097 reporting only; never performs physical or optimizer work."""
from pathlib import Path
import numpy as np
from scripts import exp097_run as x
r=x.r;ROOT=x.ROOT;DOC=x.DOC

def build(plan):
    branch=r.read(ROOT/'budget_branch.json') if (ROOT/'budget_branch.json').exists() else None
    states={}
    for arm in x.ARMS:
        if not (ROOT/f'{arm}/resume_latest.pt').exists():continue
        b=x.load(plan,arm);m,a,_=x.models(b)
        states[arm]=dict(worlds=b['worlds'],D_new=b['D_new'],S_new=b['S_new'],T_new=b['T_new'],EMA=len(b['ds_worlds']),
            ds_worlds=b['ds_worlds'],pending=b['work'],DS=r.hashes(m[1],m[2]),T=r.old.weights_digest(a.online.state_dict()),
            T_total=a.updates,S_total=m[2].updates,T_active=len(a.replay),archived_T=[z['replay_count'] for z in b['T_history']])
    validation={f.stem:r.read(f)['metrics'] for f in (ROOT/'compact').glob('validation*.json')}
    worlds={};pools={p:[] for p in x.POLICIES}
    for i in range(3):
        if not all((ROOT/f'worlds/test.{i}.{p}.json').exists() for p in x.POLICIES):continue
        g={p:r.read(ROOT/f'worlds/test.{i}.{p}.json') for p in x.POLICIES}
        for p,v in g.items():
            joint=p in ('joint','2h_joint_DS','24h_joint_DS')
            x.same_flow(v,g['2h_original_DS'],same_ds=not joint)
            if joint:x.same_flow(v,g['2h_joint_DS'])
        worlds[str(i)]={p:v['metrics'] for p,v in g.items()}
        for p,v in g.items():pools[p].append(v)
    pooled={p:x.review.pool(v) for p,v in pools.items()} if worlds else {}
    for p,z in pooled.items():z['utility_all']=sum(v['metrics']['utility_all'] for v in pools[p])
    checks={};comparisons={}
    if len(worlds)==3:
        for arm in x.ARMS:
            comparisons[arm]={ref:x.review.compare(pooled[arm],pooled[ref]) for ref in ('before','2h_original_DS','2h_joint_DS','24h_original_DS','24h_joint_DS')}
            c=comparisons[arm]['2h_original_DS']['checks'];ch={k:c[k] for k in ('completed_1pct','penalized_1pct','fewer_changes','less_switch','total_nonincrease')}
            ch['per_world_reliability']=all(all(x.review.compare(w[arm],w['2h_original_DS'])['checks'][k] for k in ('completion_rate','censored','dropped','terminal','severe')) for w in worlds.values())
            checks[arm]=dict(checks=ch,passed=all(ch.values()))
        comparisons['joint_vs_t_only']=x.review.compare(pooled['joint'],pooled['t_only'])
    complete=bool(branch and len(worlds)==3 and all(v['worlds']==branch['worlds'] and v['pending'] is None for v in states.values()) and len(states)==2)
    if complete:
        n=branch['worlds'];assert states['joint']['D_new']==n-1 and states['joint']['T_new']==n*334 and states['t_only']['T_new']==n*334
        assert states['t_only']['D_new']==states['t_only']['S_new']==0
        assert states['joint']['S_new']>0 and states['joint']['DS']['D']!=states['t_only']['DS']['D'] and states['joint']['DS']['S_online']!=states['t_only']['DS']['S_online']
    out=dict(execution_complete=complete,branch=branch,states=states,worlds=worlds,pooled=pooled,validation=validation,checks=checks,comparisons=comparisons)
    r.write(ROOT/'outcome.json',out);figures(out)
    receipt=r.read(ROOT/'final_receipt.json') if (ROOT/'final_receipt.json').exists() else r.read(ROOT/'sessions.json')
    budget=x.budget();lines=['# EXP097 首次持久部署 D/S/T 联合训练','',
        f"执行状态：{'完成登记分支与三fresh世界七策略测试' if complete else '未完成，以下只报告已获得证据'}。预算分支：{branch['worlds'] if branch else '尚未决定'}世界。",'']
    for arm,s in states.items():lines.append(f"{arm}：新增D/S/T梯度={s['D_new']}/{s['S_new']}/{s['T_new']}；B EMA={s['EMA']}；T累计{s['T_total']}、S累计{s['S_total']}，当前T活跃Replay={s['T_active']}。历史/之前世界经验归档数={s['archived_T']}，不参与当前采样。")
    if comparisons:
        c=comparisons['joint_vs_t_only'];lines+=['',f"joint相对同预算t_only：完成均值 {c['e2e_delta_ms']:+.6f}ms（{c['e2e_percent']:+.6f}%），惩罚 {c['penalty_percent']:+.6f}%，总费 {c['differences']['total']['absolute']:+.9f}，实际变化 {c['differences']['changes']['absolute']:+d}。"]
        for arm in x.ARMS:
            c=comparisons[arm]['2h_original_DS'];same=comparisons[arm]['2h_joint_DS']
            lines.append(f"{arm}固定原DS锚点验收：{'通过' if checks[arm]['passed'] else '未通过'}，两均值相对差{c['e2e_percent']:+.6f}%/{c['penalty_percent']:+.6f}%；对最终joint DS的2h诊断为{same['e2e_percent']:+.6f}%/{same['penalty_percent']:+.6f}%，不叠加新门槛。")
        j,t=pooled['joint'],pooled['t_only'];safe=all(all(w['joint'][k]<=w['t_only'][k] for k in ('censored','dropped','terminal','severe')) for w in worlds.values())
        if j['task_e2e']<t['task_e2e'] and j['task_penalized']<=t['task_penalized'] and safe and j['total']<=pooled['2h_original_DS']['total']:
            decision='观察到联合路径的真实时延改善且保留相对固定锚点的费用边界，可另行登记扩大有界联合训练；仍需检查改善是否主要靠更频繁R，D仅少量更新不称收敛。'
        else:decision='没有充分证据宣布joint优于同预算t_only。优先检查D完整未来信用在极少actor更新下与S前缀更新的版本协调，保留证据更好的简单系统；不自动扫λ、换环境或继续扩训。'
        lines+=['',f'研究方向：{decision}','']
    lines+=['## 目标、物理抽象与来源','','最终目标是D合法完整部署、S逐请求逐阶段调度、T适时保持与调整，在原Finish-PF/KKT及链路竞争下以低任务时延和可靠性减少费用。work060保持32节点、28阶段、3500用户。每24秒物理代表窗对应2宏观小时，168槽是14宏观日抽象，不是完整逐秒仿真；唯一终点tail为8秒，队列不中途重置。400ms只是期望量级。',
        f"DS完整来源 `{x.DS_PATH}`，SHA256={x.DS_SHA}；T来源 `{x.T_PATH}`，SHA256={plan['source_T']['sha256']}。完整DS的D/S online与授权last逐项相等；S恢复真实target/Adam/40320历史更新/actions，不伪装成冻结评价中复制online的target。D保留权重，新Adam lr3e-4，clip5。λ*={x.LAMBDA}，T固定b0={x.prev.B0}，内部arm=B。",'',
        '## 信用、采集与恢复契约','','每世界权重固定，但专用适配收集原Simulator真实S阶段记录。D单次Gaussian候选先给T观察，实际提交仅此候选；所有168候选含KEEP都用实际完整未来回报参与score-function，无虚构部署效果。首槽费用归D、T排除；上一cohort延迟在真实截止后释放，末槽包含最后两cohort，恒等式逐世界校验。D baseline先用旧值一次actor更新，再EMA /16；与T固定坐标独立。',
        'S按每槽已完成前缀落盘，保留pending。每次更新块空Replay起步，按原顺序add/prune/sample/update；dispatch时钟从5040续增，采集版本不回写。tail后end_replay新增记录按原PeriodUpdates时序排除并单列。S每前缀保存模型/优化器/采样RNG/游标，恢复按不可变分片重建有界环形Replay；不重复保存整个阶段数据。',
        'T每世界只用当前167条事实，旧2004条及之前世界封存，权重/target/Adam/RNG/累计计数保持，每世界边界同步后334次更新。最后适配世界不再更新DS。初始、best和last均完整配对，测试统一last。','',
        '## 三fresh世界七策略绝对结果','','|世界|策略|到达/完成|完成/惩罚E2E ms|完成P99/惩罚P95/P99 ms|censor/drop/terminal/severe|变化/R/no-op/KEEP|initial/holding/switch/total|U_all_eval|','|---|---|---|---|---|---|---|---|---:|']
    for i,w in [*worlds.items(),('pooled',pooled)]:
        for p,z in w.items():lines.append(f"|{i}|{p}|{z['requests']}/{z['completed']}|{z['task_e2e']*1000:.6f}/{z['task_penalized']*1000:.6f}|{z['completed_p99']*1000:.6f}/{z['p95']*1000:.6f}/{z['p99']*1000:.6f}|{z['censored']}/{z['dropped']}/{z['terminal']}/{z['severe']}|{z['changes']}/{z['redeploy']}/{z['noop']}/{z['keep']}|{z['initial']:.8f}/{z['holding']:.8f}/{z['switch']:.8f}/{z['total']:.8f}|{z['utility_all']:.9f}|")
    lines+=['','合并均值与P95/P99来自请求级分子/分母及样本，不平均各世界/槽均值或P99。跨DS的主total保留首槽费用；U_all_eval不减不同c1，固定λ_eval=1只作统计，不改T模型λ。对同DS时机代价和跨DS绝对改善分别解释。','',
        '## 固定验证学习证据','','|检查点|完成/惩罚ms|总费用|变化|censor/drop/terminal/severe|','|---|---|---:|---:|---|']
    for name,m in sorted(validation.items()):lines.append(f"|{name}|{m['task_e2e']*1000:.6f}/{m['task_penalized']*1000:.6f}|{m['total']:.9f}|{m['changes']}|{m['censored']}/{m['dropped']}/{m['terminal']}/{m['severe']}|")
    lines+=['','## 保持、资源与失败定位','']
    for i,w in worlds.items():
        for p,m in w.items():
            h=m['holding_intervals'];comp=x.review.compare(m,w['2h_original_DS']);lines.append(f"世界{i}/{p}：相对固定锚点完成时延{comp['e2e_percent']:+.6f}%，完成率{m['completion_rate']:.9f}；完整保持{h['complete_hours']}h，中位/均值/最长={h['median']}/{h['mean']}/{h['maximum']}，≥24h段{h['ge24']}；右删失{h['right_censored_hours']}h；CPU/链路峰值{m['cpu_peak']:.6f}/{m['link_peak']:.6f}，最差Reward={m['worst_reward']:.6f}(p{m['worst_period']})。")
    # First two observed risk states per trajectory are descriptive, never action labels.
    risk={}
    for file in (ROOT/'compact').glob('train*.json'):
        v=r.read(file);rr=[z for z in v['rows'][1:] if max(z['timing_audit']['pressure_old'])>1 and max(z['timing_audit']['pressure_new'])<1]
        risk[file.stem]=dict(count=len(rr),KEEP=sum(z['t_action']==0 for z in rr),R=sum(z['t_action']==1 for z in rr),first_periods=[z['period'] for z in rr[:2]])
    r.write(ROOT/'risk_coverage.json',risk)
    lines+=['','只读风险标签统计（旧压力>1且候选<1）：'+', '.join(f"{k}: {v['count']}" for k,v in risk.items())+'。零命中不代表缺陷已解决；压力不足1也可能持续有时延差。没有追加特制数据或物理分叉。',
        '真实部署变化创建新deployment_id，R/no-op不重置。保持账本不是隔离S与旧积压的纯因果效果。候选调用每槽一次；减少变更不等于减少D推理。费用为资源代理，不是实测能耗/货币。', '', '## 实际学习、分片与预算证据','']
    shard_manifest=[]
    for file in (ROOT/'compact').glob('train*.json'):
        v=r.read(file);inc=sum(q['count'] for q in v['S_shards'] if not q['excluded']);exc=sum(q['count'] for q in v['S_shards'] if q['excluded'])
        shard_manifest+=v['S_shards'];lines.append(f"{file.stem}：S真实决策{v['s_decisions']}，完成前缀{inc}，原终点额外排除{exc}，总计{inc+exc}；采集墙钟{v['seconds']:.3f}s，D候选{v['candidate_calls']}次/解码{v['candidate_seconds']:.3f}s。")
    r.write(ROOT/'S_manifest.json',shard_manifest)
    for file in sorted((ROOT/'updates').glob('D.*.json')):
        v=r.read(file);lines.append(f"{file.stem}：actor loss={v['loss']:.8f}，裁剪前梯度={v['grad']:.8f}，168候选全部参与，参数{v['before']}→{v['after']}，B EMA一次。")
    for file in sorted((ROOT/'updates').glob('S.*.json')):
        v=r.read(file);lines.append(f"{file.stem}：真实新增{v['new_updates']}次，累计{v['total_updates']}，顺序前缀{v['prefixes']}，墙钟{v['seconds']:.3f}s。")
    lines+=['',f"物理尝试/完成{budget['attempted_gs']}/{budget['completed_gs']}GS，事件{budget['events']}，tail{budget['tail_seconds']}秒；梯度执行尝试{budget['gradient_attempts']}（D/S/T={budget['roles']['D']}/{budget['roles']['S']}/{budget['roles']['T']}），有效更新见开头，B EMA单列。累计活动快照{receipt['active_seconds']:.3f}秒；最终含归档回执final_receipt.json。",'',
        '普通恢复命令：`C:\\tool\\python\\python.exe scripts/exp097_run.py --phase all`；只报告：`--phase report`。分支exp097-joint-persistent-deployment；源码与归档SHA见backup_receipt.json及zero_audit.json。大S分片在shards/，D动作前原件D_samples/，完整请求账本worlds/，哈希和大小见manifest.json/S_manifest.json。模型只留本机，不上传、不ZIP。',
        '本轮最多3次D更新，仅为首次小步联合试验。三新世界不是三个独立训练种子，不能宣称收敛或长期普遍可靠。成功、阶段进展与未满足项分别保留；不自动启动下一实验。','']
    for f in sorted((ROOT/'figures').glob('*.png')):lines.append(f"![{f.stem}](../../{f.as_posix()})")
    (DOC/'AI_RESEARCH_REVIEW.md').write_text('\n'.join(lines),encoding='utf8')
    files=[p for sub in ('worlds','D_samples','joint','t_only') for p in (ROOT/sub).glob('*') if p.is_file()]
    r.write(ROOT/'manifest.json',{str(p):dict(bytes=p.stat().st_size,sha256=r.digest(p)) for p in files})
    r.write(ROOT/'completion_audit.json',dict(at=r.now(),execution_complete=complete,states=states,checks=checks,budget=budget,
        source_DS_unchanged=r.digest(x.DS_PATH)==x.DS_SHA,source_T_unchanged=r.digest(x.T_PATH)==plan['source_T']['sha256'],active_seconds=receipt['active_seconds']))

def figures(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    dest=ROOT/'figures';dest.mkdir(exist_ok=True)
    fig,axs=plt.subplots(2,1,figsize=(13,7),sharex=True)
    for arm in x.ARMS:
        rows=[]
        for i in range(out['states'].get(arm,{}).get('worlds',0)):
            for z in r.read(ROOT/f'compact/train.{i}.{arm}.json')['rows']:rows.append((i*168+z['period'],z))
        axs[0].plot([p for p,z in rows],[z['reward_raw'] for p,z in rows],label=arm,lw=.7)
        axs[1].plot([p for p,z in rows],[1000*z['true_completed_sum']/z['true_completed'] if z['true_completed'] else np.nan for p,z in rows],label=arm,lw=.7)
    for ax in axs:
        for p in (168,336,504):ax.axvline(p,color='grey',alpha=.4)
        ax.legend();ax.grid(alpha=.2)
    axs[0].set_ylabel('Raw Reward');axs[1].set_ylabel('Completed cohort E2E ms');axs[1].set_xlabel('Training GS (2h macro / 24s micro); worlds separated, not convergence')
    fig.tight_layout();fig.savefig(dest/'training.png',dpi=140);plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(13,4))
    for arm in x.ARMS:
        pts=[(0,out['validation']['validation.0.before'])] if 'validation.0.before' in out['validation'] else []
        pts += [(n,out['validation'][f'validation.0.{arm}.{n}']) for n in (2,4) if f'validation.0.{arm}.{n}' in out['validation']]
        for ax,key in zip(axs,('task_e2e','total','censored')):ax.plot([n for n,v in pts],[v[key] for n,v in pts],'-o',label=arm);ax.set_title(key);ax.legend()
    fig.suptitle('Same validation world, paired checkpoints');fig.tight_layout();fig.savefig(dest/'validation.png',dpi=140);plt.close(fig)
    for i in out['worlds']:
        fig,axs=plt.subplots(3,1,figsize=(13,10),sharex=True)
        for pol in x.POLICIES:
            rows=r.read(ROOT/f'compact/test.{i}.{pol}.json')['rows'];ps=[v['period'] for v in rows]
            axs[0].plot(ps,[v['reward_raw'] for v in rows],label=pol,lw=.7)
            axs[1].plot(ps,[1000*v['true_completed_sum']/v['true_completed'] if v['true_completed'] else np.nan for v in rows],label=pol,lw=.7)
            axs[2].plot(ps,np.cumsum([v['action']!='BOOTSTRAP' and v['old_matrix']!=v['active_matrix'] for v in rows]),label=pol)
        for ax in axs:ax.legend(fontsize=7);ax.grid(alpha=.2)
        axs[0].set_ylabel('Raw Reward');axs[1].set_ylabel('Completed cohort E2E ms');axs[2].set_ylabel('Actual changes');axs[2].set_xlabel('Macro period (2h); 24s physical representative window')
        fig.tight_layout();fig.savefig(dest/f'test{i}.png',dpi=140);plt.close(fig)
