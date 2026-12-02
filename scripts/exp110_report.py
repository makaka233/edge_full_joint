"""Offline EXP110 evidence and handoff. No simulation, optimizer or model selection."""
from collections import Counter
from pathlib import Path
import time
import numpy as np
from scripts import exp110_run as e
from scripts.exp109_report import aggregate, assessment
c, ROOT, DOC = e.c, e.ROOT, e.DOC


def load_results():
    return {f.stem:c.read(f) for f in (ROOT/'episodes').glob('*.json') if f.stem.startswith(('test.','regression.'))}


def audit(p,results):
    trajectories={};portable=ROOT/'published_compact';portable.mkdir(exist_ok=True)
    fields=('period','requests','score_deadline','reward_raw','e2e_penalized','true_completed','true_completed_sum',
        'holding_cost','switch_cost','t_action','q_centered','action','demand_rate','demand_by_service','hot_service',
        'backlog_in','backlog_out','censored','released_P','released_N','released_cohorts','credit_available_micro',
        'utility_train','timing_observation','stage_replicas','candidate_decode_seconds','old_matrix','active_matrix','candidate_matrix')
    all_data={f'collect.{i}':c.read(e.HISTORY/f'episodes/collect.{i}.json') for i in range(3)}
    all_data.update(results)
    for name,z in all_data.items():
        m=z['metrics'];rows=z['rows'];ledger=z['ledger']
        complete=[q['finish']-q['arrival'] for q in ledger if q['finish'] is not None]
        penalties=[v for row in rows for v in row['penalized_delays']]
        assert len(ledger)==m['requests']==len(penalties) and len(complete)==m['completed']
        assert np.isclose(sum(complete),m['task_completed_sum']) and np.isclose(sum(penalties),m['penalized_sum'])
        assert np.isclose(np.quantile(penalties,.99),m['p99']) and np.isclose(np.quantile(complete,.99),m['completed_p99'])
        assert z['new_T_updates']==0 and z['T_initial']==z['T_final']
        slim=[]
        for row in rows:
            v={k:row[k] for k in fields if k in row};v['P']=sum(row['penalized_delays'])
            v['cpu_work']=[q['work_pending'] for q in row['cpu']];v['link_work']=sum(q['work_pending'] for q in row['wired'])
            v['actual_change']=row['action']!='BOOTSTRAP' and row['old_matrix']!=row['active_matrix']
            v['old_pressure_max']=max(row['timing_audit']['pressure_old']) if row['timing_audit'] else None
            v['candidate_pressure_max']=max(row['timing_audit']['pressure_new']) if row['timing_audit'] else None
            slim.append(v)
        c.write(portable/f'{name}.json',dict(case=z['case'],metrics=m,rows=slim,trace=z['trace_hash'],T=z['T_final'],
            reused_from_EXP109=name.startswith('collect.')))
        trajectories[name]=dict(recomputed=True,P99_request_level=True,requests=m['requests'],trace=z['trace_hash'])
    for i in range(2):
        group=[z for n,z in results.items() if n.startswith(f'test.{i}.')]
        if group:
            assert len({z['trace_hash'] for z in group})==1 and len({z['metrics']['requests'] for z in group})==1
            assert len({z['rows'][0]['active_matrix'] for z in group})==1
    logs={a:e.physics.rows_read(ROOT/f'updates/{a}.jsonl') for a in ('control','ranking')}
    matching=all(a['indices']==b['indices'] and a['content_hash']==b['content_hash'] for a,b in zip(logs['control'],logs['ranking']))
    assert matching
    updates=dict(counts={a:len(v) for a,v in logs.items()},matching_common_prefix=True,
        full_equal_1002=all(len(v)==1002 for v in logs.values()),
        index_hashes={a:c.r.fp([r['indices'] for r in v]) for a,v in logs.items()})
    if updates['full_equal_1002']:assert updates['index_hashes']['control']==updates['index_hashes']['ranking']
    c.write(ROOT/'sampling_exposure.json',{a:dict(Counter(i for r in v for i in r['indices'])) for a,v in logs.items()})
    e.old.verify(p)
    c.write(ROOT/'statistics_audit.json',dict(trajectories=trajectories,updates=updates,source_unchanged=True,
        initial_layout_same=True,requests_id_arrival_service_access_same=True))
    manifest={}
    for directory in ('episodes','states','models'):
        for f in (ROOT/directory).glob('*'):
            if f.is_file():manifest[str(f)]=dict(bytes=f.stat().st_size,sha256=c.sha(f))
    c.write(ROOT/'local_manifest.json',dict(files=manifest,weights_and_full_ledger_local_only=True))
    return all_data,logs,updates


def figures(data,labels,logs,p):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False})
    out=ROOT/'figures';out.mkdir(exist_ok=True)
    for prefix,title in [('collect.','EXP109事实经验：本轮复用，不是新增训练轨迹'),('test.0.','独立评价场景0'),
                         ('test.1.','独立评价场景1'),('regression.','已见失败场景：回归结果')]:
        group={n:z for n,z in data.items() if n.startswith(prefix)}
        if not group:continue
        fig,axes=plt.subplots(7,1,figsize=(14,16),sharex=True,layout='constrained')
        for name,z in group.items():
            rows=z['rows'];offset=int(name.split('.')[1])*168 if prefix=='collect.' else 0
            x=[r['period']+offset for r in rows]
            values=[[r['reward_raw'] for r in rows],
                [1000*r['true_completed_sum']/r['true_completed'] if r['true_completed'] else np.nan for r in rows],
                [1000*r['e2e_penalized'] for r in rows],[r['demand_rate'] for r in rows],
                [sum(q['work_pending'] for q in r['cpu']) for r in rows],
                [np.nan if r['period']==1 else r['t_action'] for r in rows],
                [np.nan if r['q_centered'] is None else r['q_centered'][1]-r['q_centered'][0] for r in rows]]
            for ax,y in zip(axes,values):ax.plot(x,y,'.-',ms=1.6,lw=.7,label=name);ax.grid(alpha=.2)
            if prefix=='collect.':
                for ax in axes:ax.axvline(offset+.5,color='gray',ls=':',lw=.7)
        for ax,label in zip(axes,['原始Reward','完成E2E/ms','惩罚E2E/ms','需求：请求/秒','CPU剩余工作','动作0=K/1=R','qR−qK']):ax.set_ylabel(label)
        axes[0].legend();axes[0].set_title('EXP110 '+title)
        axes[-1].set_xlabel('环境步；每步24秒代表窗口=2宏观小时；168步终点8秒tail；独立回合断线')
        fig.savefig(out/(prefix.rstrip('.')+'.png'),dpi=130);plt.close(fig)
    if labels:
        fig,axes=plt.subplots(3,1,figsize=(13,10),layout='constrained')
        for i,pair in enumerate(labels):
            for a in ('K','R'):
                m=pair[a];axes[0].scatter(i+(-.12 if a=='K' else .12),m['P']/m['request_n']*1000,label=a if i==0 else None)
                axes[1].scatter(i+(-.12 if a=='K' else .12),m['cost'],label=a if i==0 else None)
            axes[2].bar(i,pair['delta_utility'])
        axes[0].legend();axes[0].set_title('同状态单动作干预：8步+1普通结算；不是完整回合最优Q')
        for ax,y in zip(axes,['八批请求惩罚E2E/ms','八步资源费','U_R−U_K']):ax.set_ylabel(y);ax.grid(alpha=.2)
        axes[2].set_xticks(range(len(labels)),[x['id'] for x in labels]);axes[2].axhline(0,color='gray',lw=.6)
        fig.savefig(out/'paired_training.png',dpi=140);plt.close(fig)
        fig,axes=plt.subplots(6,2,figsize=(14,16),layout='constrained')
        for i,point in enumerate(p['points']):
            for a in (0,1):
                z=c.read(ROOT/f'episodes/pair.{i}.{a}.json');rows=[r for r in z['rows'] if point['period']<=r['period']<point['period']+8]
                axes[i,0].plot([r['period'] for r in rows],[r['reward_raw'] for r in rows],'.-',label='KEEP' if a==0 else 'REDEPLOY')
                axes[i,1].plot([r['period'] for r in rows],[1000*r['e2e_penalized'] for r in rows],'.-')
            axes[i,0].set_title(point['id']);axes[i,0].set_ylabel('原始Reward');axes[i,1].set_ylabel('惩罚E2E/ms')
        axes[0,0].legend();fig.supxlabel('原回合环境步；分支之间断线，每步24秒代表窗口，无新增tail')
        fig.savefig(out/'paired_raw.png',dpi=130);plt.close(fig)
    if any(logs.values()):
        fig,axes=plt.subplots(3,1,figsize=(13,10),sharex=True,layout='constrained')
        for arm,rows in logs.items():
            if not rows:continue
            x=[r['new_update'] for r in rows]
            axes[0].plot(x,[r['loss'] for r in rows],lw=.65,label=arm)
            axes[1].plot(x,[r['rank_loss'] for r in rows],lw=.65,label=arm)
            for j in range(len(rows[0]['rank_gap'])):axes[2].plot(x,[r['rank_gap'][j] for r in rows],lw=.6,label=f'{arm} 点{j}')
        for ax,label in zip(axes,['实际总损失','未乘权重排序损失','训练点qR−qK']):ax.set_ylabel(label);ax.grid(alpha=.2)
        axes[0].legend();axes[2].legend(ncol=3,fontsize=7);axes[0].set_title('离线参数更新；不等同于物理回报改善或收敛')
        axes[-1].set_xlabel('本轮真实T梯度更新次数');fig.savefig(out/'updates.png',dpi=140);plt.close(fig)


def metric_table(results):
    lines=['|轨迹|完成/惩罚E2E ms|原Reward和|完成/惩罚P99 ms|到达/完成|截尾/drop/终局/严重|BOOT/R/KEEP/变化/no-op|初始/holding/switch/总费|',
           '|---|---|---:|---|---|---|---|---|']
    for n,z in results.items():
        m=z['metrics'];lines.append(f'|{n}|{m["task_e2e"]*1000:.6f}/{m["task_penalized"]*1000:.6f}|{m["reward_sum"]:.6f}|{m["completed_p99"]*1000:.6f}/{m["p99"]*1000:.6f}|{m["requests"]}/{m["completed"]}|{m["censored"]}/{m["dropped"]}/{m["terminal"]}/{m["severe"]}|{m["bootstrap"]}/{m["redeploy"]}/{m["keep"]}/{m["changes"]}/{m["noop"]}|{m["initial"]:.6f}/{m["holding"]:.6f}/{m["switch"]:.6f}/{m["total"]:.6f}|')
    return lines


def report(p):
    tick=time.perf_counter();results=load_results();data,logs,updates=audit(p,results)
    labels=c.read(ROOT/'labels.json')['pairs'] if (ROOT/'labels.json').exists() else []
    figures(data,labels,logs,p)
    b=e.prior.Engine(ROOT,p,ROOT).budget();progress=c.read(ROOT/'progress.json') if (ROOT/'progress.json').exists() else {}
    status=progress.get('status','registered');complete=all(f'test.{i}.{a}' in results for i in range(2) for a in p['evaluation']['test_arms'])
    outcomes={};comparison={};per_scene={}
    if complete:
        base=[results[f'test.{i}.2h'] for i in range(2)]
        for arm in ('before','control','ranking'):
            candidate=[results[f'test.{i}.{arm}'] for i in range(2)];outcomes[arm]=assessment(candidate,base)
            per_scene[arm]=[assessment([x],[y]) for x,y in zip(candidate,base)]
        rank=[results[f'test.{i}.ranking'] for i in range(2)];control=[results[f'test.{i}.control'] for i in range(2)]
        comparison=assessment(rank,control)
    passed=complete and outcomes['ranking']['passed']
    benefit=complete and comparison['reliable'] and all(comparison[k]<=0 for k in ('completed_delta_pct','penalized_delta_pct','total_delta_pct')) and any(comparison[k]<-1e-8 for k in ('completed_delta_pct','penalized_delta_pct','total_delta_pct'))
    formal=updates['full_equal_1002'];finished=status=='complete' and complete and formal and 'regression.0.ranking' in results
    c.write(ROOT/'outcome.json',dict(status=status,execution_complete=finished,formal_training_complete=formal,
        independent_complete=complete,outcomes=outcomes,per_scene=per_scene,ranking_vs_control=comparison,
        ranking_main_pass=passed,ranking_pareto_evidence_vs_control=benefit,budget=b))
    audit0=c.read(ROOT/'zero_audit.json');runtime=sum(x['seconds'] for x in e.physics.rows_read(ROOT/'sessions.jsonl'))
    report_seconds=time.perf_counter()-tick
    c.write(ROOT/'runtime.json',dict(supervised_sessions_seconds=runtime,report_seconds=report_seconds,
        current_total_seconds=runtime+report_seconds,at=c.now().isoformat(),implementation_time_not_in_process_timer=True))
    verdict=('执行完整完成。Ranking独立主验收'+('通过' if passed else '未通过')+'；相对同数据Control，'+('存在两项时延与总费不劣且至少一项改善的证据。' if benefit else '没有同时改善性能与费用的独立证据，具体取舍见表。')) if finished else f'执行状态为{status}；已完成量见下表，尚不作完整修复成功结论。'
    lines=['# EXP110：扩大自然状态覆盖并验证T动作排序学习','',verdict,'',
        '本轮检验一次已登记辅助损失是否产生真实独立收益。EXP109三回合501条事实经验完整复用；根据动作前压力差选出六点，既不重复随机搜索稀有风险，也不按反事实收益过滤标签。EXP107及EXP109原始模型、协议和结果保持只读。','',
        '## 研究对象与学习边界','',
        'D生成唯一合法28×32部署矩阵，S逐请求逐阶段调度，T自主KEEP/REDEPLOY。work060、32节点、3500用户、Finish-PF及链路竞争均不变；每环境步24秒代表2宏观小时，168步有限回合末仅8秒tail，并非逐秒仿真14天实际请求量。','',
        f'源完整检查点：`{e.SOURCE}/models/last.pt`，SHA256 `{audit0["source_sha"]}`。按原EXP107协议恢复完整网络、target、Adam、Replay和随机状态。源D/S版本 `{p["source_DS_version"]}`。原T历史3214更新不计入本轮；本轮D/S更新0，T每臂1002次。','',
        f'源501个动作/Q的零GS复现：动作匹配{audit0["action_matches"]}/{audit0["decisions"]}，Q最大误差{audit0["max_Q_error"]}。完整状态往返及原事实轨迹因果效用守恒通过。EXP109已执行的3次丢弃副本工程更新仅作已存测试证据，本轮新增工程更新0。','',
        '两臂内部均为arm=B，u=−cost/C0−lambda×released_P/P0，保持lambda=1、gamma=1及固定中心化b0。原始Reward仍为历史环境的逐槽平均惩罚时延与资源费用加权，与T实际训练效用分开，不重命名。S阶段奖励及D/S完全冻结。','',
        f'C0={p["source_scales"]["C0"]}，P0={p["source_scales"]["P0"]}；没有利用新测试调整尺度。Control与Ranking继承相同原1670条Replay，加入501条已有事实及96条新分支普通转移，预计总2267条，其中当前D/S版本764条可抽样。它们不是764个独立场景。','',
        'Ranking唯一差异为已有辅助目标：原DDQN Huber + 0.1×mean relu(|delta|−sign(delta)×(qR−qK))。delta由固定源T后续策略的8步物理比较给出，并非168步最优Q；第9普通步只用于原截止结算，不增加tail、不进入新Replay。受首动作影响的前一批请求惩罚也单列并计入标签。全部六个正、负、零差标签保留。网络、输入、Adam、target每64次真实更新同步、版本匹配均匀Replay规则不变。','',
        '## 封存选点及物理状态恢复','',
        '|训练回合|状态|类型|旧/候选最大压力|差值|恢复来源|','|---|---|---|---|---:|---|']
    for x in p['points']:lines.append(f'|{x["episode"]}|{x["id"]}|{x["selection"]}|{x["old_pressure"]:.6f}/{x["candidate_pressure"]:.6f}|{x["difference"]:.6f}|'+('旧完整快照' if x['existing_snapshot'] else '原流必要前缀重放')+'|')
    lines+=['','三个对照均落在p2，因为它们是最早的零压力差点；这是按事前同值规则所得，不能声称覆盖了中后期所有低风险状态。只有一个高差点满足旧压力>1且候选<1，其他高差点仍属自然训练分布。','',
        '完整快照包含环境、事件队列、请求对象、上下文、RNG、模型及唯一候选。旧p113先用EXP109协议读取，再另存EXP110身份。重放逐步核对请求id/arrival/service/access、候选、动作、Q、CPU与链路队列、成本及已经释放的信用；新快照再完整保存/加载校验。摘要不替代物理状态。','',
        '## 真实八步标签','', '|状态|K/R惩罚E2E ms|K/R费用|U_R−U_K|K/R严重/截尾|','|---|---|---|---:|---|']
    for pair in labels:
        k,r=pair['K'],pair['R'];lines.append(f'|{pair["id"]}|{1000*k["P"]/k["request_n"]:.6f}/{1000*r["P"]/r["request_n"]:.6f}|{k["cost"]:.6f}/{r["cost"]:.6f}|{pair["delta_utility"]:.10f}|{k["severe"]}/{r["severe"]}；{k["censored"]}/{r["censored"]}|')
    lines+=['','## 训练实际完成量与恢复','',f'Control/Ranking新增更新：{updates["counts"]}；完整1002次相同TD索引与内容哈希核验：{updates["full_equal_1002"]}。逐批真实索引及曝光次数已保存，不以重复抽样宣称新增覆盖。每臂最终源3214+本轮1002=4216仅在完成时成立。','',
        f'物理尝试/完成：{b["attempted"]}/{b["completed"]}GS；tail尝试/完成：{b["tail_attempted"]}/{b["tail_completed"]}秒；事件：{b["events"]}。D/S/T本轮更新：{b["D"]}/{b["S"]}/{b["T"]}。监督会话运行{runtime/60:.2f}分钟，报告本次生成{report_seconds:.2f}秒；实现编辑耗时不在子进程计时中，不将该计时宣称全部对话墙钟。','',
        f'计划新增{p["planned_GS"]}GS（前缀{sum(p["replay_ends"])}、配对108、独立1344、回归168），硬上限2200。EXP109已花费504GS另列历史，不重复记作新增训练交互。完成/失败尝试均由父入口和物理步台账记账。','',
        '## 两个新场景完整评价','']+metric_table({n:z for n,z in results.items() if n.startswith('test.')})
    lines+=['','按请求原始到达批次评分；完成时延分母为真实完成数，惩罚时延分母为全部到达数。P99由请求样本计算，不平均各槽分位数。晚完成不删除历史截尾。severe沿用原Reward≤−20，不是新增SLA；censor/drop/terminal可能重叠，不合成相加失败率。','']
    if outcomes:
        lines+=['|策略|完成相对2h %|惩罚相对2h %|总费相对2h %|时延/可靠/成本|主验收|','|---|---:|---:|---:|---|---|']
        for a,v in outcomes.items():lines.append(f'|{a}|{v["completed_delta_pct"]:.6f}|{v["penalized_delta_pct"]:.6f}|{v["total_delta_pct"]:.6f}|{v["delay"]}/{v["reliable"]}/{v["cost"]}|{v["passed"]}|')
        lines+=['',f'Ranking对Control：完成时延{comparison["completed_delta_pct"]:+.6f}%，惩罚时延{comparison["penalized_delta_pct"]:+.6f}%，总费{comparison["total_delta_pct"]:+.6f}%；逐场景可靠性不劣={comparison["reliable"]}。这是必要对照，不能仅用优于before证明辅助项有效。','',
            '|策略|场景0完成/惩罚退化%|场景1完成/惩罚退化%|逐场景1%通过数|','|---|---|---|---:|']
        for a,v in per_scene.items():lines.append(f'|{a}|{v[0]["completed_delta_pct"]:.6f}/{v[0]["penalized_delta_pct"]:.6f}|{v[1]["completed_delta_pct"]:.6f}/{v[1]["penalized_delta_pct"]:.6f}|{sum(x["delay"] for x in v)}/2|')
    lines+=['','## 已见失败场景回归','']
    regression={n:z for n,z in results.items() if n.startswith('regression.')}
    if regression:
        regression.update({f'historical.{a}':c.read(e.SOURCE/f'episodes/test.0.{a}.json') for a in ('last','2h')})
        assert len({z['trace_hash'] for z in regression.values()})==1
        lines+=metric_table(regression)
    else:lines+=['回归尚未执行。']
    lines+=['','回归使用已参与EXP108诊断的场景，不纳入两个新场景合并验收，不用于挑模型。','',
        '## 保持行为与成本边界','', '|轨迹|完整段数/中位/最长小时|≥24h完整段|末段右删失小时|候选次数/推理秒|完成率|','|---|---|---:|---:|---|---:|']
    for n,z in results.items():
        m=z['metrics'];h=m['holding_intervals'];lines.append(f'|{n}|{h["complete_count"]}/{h["median"]}/{h["maximum"]}|{h["ge24"]}|{h["right_censored_hours"]}|{m["candidate_calls"]}/{m["candidate_seconds"]:.3f}|{m["completion_rate"]:.8f}|')
    lines+=['','末段尚未发生下一次实际变化，按右删失单列，不当完成保持周期。KEEP不减少D候选调用数；total为归一化资源代理，不含候选推理耗时，不称能耗或货币。','',
        '## 原始图','', '各图全部原始点保留，不平滑、不裁剪负峰；物理回合断线。离线更新不产生新的物理Reward点，故使用独立评价检验学习收益，不伪造逐更新环境回报。']
    for f in sorted((ROOT/'figures').glob('*.png')):lines+=['',f'![{f.stem}](../../{f.as_posix()})']
    lines+=['','## 结论与结束','',verdict,'',
        '六个训练状态及两个新需求场景只能支持有界机制判断，不能证明跨初始化泛化或收敛。8步标签与长期DDQN价值目标存在时域差异，压力差也不是物理优势的保证。若Ranking未优于Control，不追加辅助权重、场景或训练搜索；保留原算法和EXP107成熟成果，本轮结束。','',
        '## 命令与证据','', '```powershell',r'C:\tool\python\python.exe scripts/exp110_run.py --phase all',r'C:\tool\python\python.exe scripts/exp110_run.py --phase pause',r'C:\tool\python\python.exe scripts/exp110_run.py --phase resume',r'C:\tool\python\python.exe scripts/exp110_run.py --phase report','```','',
        '暂停在当前完整任务结束后生效，避免未完成评价浪费预算；恢复只接受同协议和源依赖身份。物理前缀/分支保留完整状态，评价按完整回合缓存。梯度每16次原子保存；异常造成未提交的已执行更新时明确阻断自动重做，不能声称任意崩溃无损。','',
        'protocol.json、selection_sealed.json与selection_candidates.json保留事前选点；replay_audit和restored_points保存实际重放及快照证据；pair_metrics与pair_transitions保存物理标签和原始信用；updates与sampling_exposure保存真实更新及抽样；statistics_audit与local_manifest用于复算和定位。完整请求日志与模型留在本地，不ZIP、不上传权重。','',
        '代码登记提交见code_receipt.json；最终GitHub结果及远端核验见backup_receipt.json。completion_receipt.json仅在本次最终汇总后写入。']
    if (ROOT/'error.json').exists():lines+=['','## 失败记录','', '```',c.read(ROOT/'error.json')['trace'],'```']
    DOC.mkdir(exist_ok=True,parents=True);(DOC/'AI_RESEARCH_REVIEW.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    assert b['attempted']<=2200 and b['D']==b['S']==0 and b['T']<=2004
    if status in ('complete','incomplete'):
        c.write(ROOT/'completion_receipt.json',dict(status=status,execution_complete=finished,at=c.now().isoformat(),budget=b,
            formal_training_complete=formal,independent_evaluation_complete=complete,research_passed=passed,
            ranking_benefit_vs_control=benefit,source_unchanged=True,next_action='none; no automatic additional experiment'))


if __name__=='__main__':report(c.read(ROOT/'protocol.json'))
