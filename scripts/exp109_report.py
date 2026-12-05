"""EXP109 offline evidence, figures and Chinese handoff; never executes physics."""
from pathlib import Path
import numpy as np
from scripts import exp109_run as e
c=e.c;ROOT=e.ROOT;DOC=e.DOC


def evidence(p,results):
    coverage={}
    for i in range(3):
        records=e.physics.rows_read(ROOT/f'coverage/collect.{i}.jsonl')
        records=list({r['period']:r for r in records}.values())
        z=results.get(f'collect.{i}')
        coverage[str(i)]=dict(decisions=len(records),risk_states=sum(r['risk'] for r in records),
            selected=sum(r['selected'] for r in records),max_old_pressure=max((r['old_pressure'] for r in records),default=None),
            selected_periods=[r['period'] for r in records if r['selected']],
            demand_changes=sum(r['drift']>.1 for r in records),
            factual_actions={} if not z else {a:sum(r['action']==a for r in z['rows']) for a in ('KEEP','REDEPLOY')})
    c.write(ROOT/'coverage_summary.json',coverage)
    portable=ROOT/'published_compact';portable.mkdir(exist_ok=True)
    audited={}
    fields=('period','start','end','score_deadline','requests','reward_raw','e2e_penalized','true_completed','true_completed_sum',
        'holding_cost','switch_cost','t_action','q_centered','action','old_matrix','active_matrix','candidate_matrix',
        'demand_rate','demand_by_service','hot_service','backlog_in','backlog_out','censored','released_P','released_N',
        'released_cohorts','credit_available_micro','utility_train','timing_observation','stage_replicas','candidate_decode_seconds')
    for name,z in results.items():
        m=z['metrics'];rows=z['rows'];ledger=z['ledger']
        complete=[q['finish']-q['arrival'] for q in ledger if q['finish'] is not None]
        penalties=[v for row in rows for v in row['penalized_delays']]
        assert len(ledger)==m['requests']==len(penalties) and len(complete)==m['completed']
        assert np.isclose(sum(complete),m['task_completed_sum']) and np.isclose(sum(penalties),m['penalized_sum'])
        assert np.isclose(np.quantile(penalties,.99),m['p99'])
        assert np.isclose(np.quantile(complete,.99),m['completed_p99'])
        assert z['new_T_updates']==0 and z['T_initial']==z['T_final']
        slim=[]
        for row in rows:
            v={k:row[k] for k in fields if k in row}
            v['P']=sum(row['penalized_delays']);v['cpu_work']=[q['work_pending'] for q in row['cpu']]
            v['link_work']=sum(q['work_pending'] for q in row['wired'])
            v['actual_change']=row['action']!='BOOTSTRAP' and row['old_matrix']!=row['active_matrix']
            v['old_pressure_max']=max(row['timing_audit']['pressure_old']) if row['timing_audit'] else None
            v['candidate_pressure_max']=max(row['timing_audit']['pressure_new']) if row['timing_audit'] else None
            slim.append(v)
        c.write(portable/f'{name}.json',dict(case=z['case'],metrics=m,rows=slim,trace=z['trace_hash'],T=z['T_final']))
        audited[name]=dict(requests=m['requests'],requests_recomputed=True,P99_request_level=True,frozen=True,trace=z['trace_hash'])
    for i in range(2):
        group=[z for n,z in results.items() if n.startswith(f'test.{i}.')]
        if group:assert len({z['trace_hash'] for z in group})==1
    control=e.physics.rows_read(ROOT/'updates/control.jsonl');ranking=e.physics.rows_read(ROOT/'updates/ranking.jsonl')
    comparison=dict(control_updates=len(control),ranking_updates=len(ranking),identical_indices=None)
    if control and ranking:
        assert len(control)==len(ranking)==1002
        assert all(a['indices']==b['indices'] and a['content_hash']==b['content_hash'] for a,b in zip(control,ranking))
        comparison.update(identical_indices=True,index_sequence_hash=c.r.fp([x['indices'] for x in control]),
            control_source_versions=list(control[-1]['sampled_versions']),ranking_source_versions=list(ranking[-1]['sampled_versions']))
    e.verify(p)
    c.write(ROOT/'statistics_audit.json',dict(trajectories=audited,same_flow_checked=True,training=comparison,source_unchanged=True))
    files={}
    for directory in ('episodes','states','models'):
        for file in (ROOT/directory).glob('*'):
            if file.is_file():files[str(file)]=dict(bytes=file.stat().st_size,sha256=c.sha(file))
    c.write(ROOT/'local_manifest.json',dict(files=files,large_files_local_only=True))
    return coverage,comparison


def aggregate(group):
    n=sum(z['metrics']['requests'] for z in group);done=sum(z['metrics']['completed'] for z in group)
    return dict(task_e2e=sum(z['metrics']['task_completed_sum'] for z in group)/done,
        task_penalized=sum(z['metrics']['penalized_sum'] for z in group)/n,
        **{k:sum(z['metrics'][k] for z in group) for k in ('requests','completed','reward_sum','total','holding','initial','switch','changes','severe','censored','dropped','terminal')})


def assessment(candidate,baseline):
    a,b=aggregate(candidate),aggregate(baseline)
    reliable=all(all(x['metrics'][k]<=y['metrics'][k] for k in ('severe','censored','dropped','terminal')) and
        x['metrics']['completion_rate']>=y['metrics']['completion_rate'] for x,y in zip(candidate,baseline))
    delay=all(a[k]<=1.01*b[k] for k in ('task_e2e','task_penalized'))
    cost=a['changes']<b['changes'] and a['switch']<b['switch'] and a['total']<=b['total']
    return dict(passed=reliable and delay and cost,reliable=reliable,delay=delay,cost=cost,
        completed_delta_pct=100*(a['task_e2e']/b['task_e2e']-1),penalized_delta_pct=100*(a['task_penalized']/b['task_penalized']-1),
        total_delta_pct=100*(a['total']/b['total']-1),aggregate=a)


def figures(results,labels):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False})
    folder=ROOT/'figures';folder.mkdir(exist_ok=True)
    for prefix,title in [('collect.','真实训练数据采集（冻结采集策略，不是更新收敛曲线）'),('test.0.','独立场景0'),('test.1.','独立场景1'),('regression.','旧故障场景回归')]:
        group={n:z for n,z in results.items() if n.startswith(prefix)}
        if not group:continue
        fig,axes=plt.subplots(6,1,figsize=(14,14),sharex=True,layout='constrained')
        for name,z in group.items():
            rows=z['rows'];offset=int(name.split('.')[1])*168 if prefix=='collect.' else 0
            x=[r['period']+offset for r in rows]
            for ax,v in zip(axes,[[r['reward_raw'] for r in rows],
                [r['true_completed_sum']/r['true_completed']*1000 if r['true_completed'] else np.nan for r in rows],
                [r['e2e_penalized']*1000 for r in rows],
                [r['demand_rate'] for r in rows],[sum(q['work_pending'] for q in r['cpu']) for r in rows],
                [np.nan if r['period']==1 else r['t_action'] for r in rows]]):
                ax.plot(x,v,'.-',lw=.7,ms=1.5,label=name);ax.grid(alpha=.2)
            if prefix=='collect.':
                for ax in axes:ax.axvline(offset+.5,color='gray',ls=':',lw=.6)
        for ax,label in zip(axes,['原始Reward','到达批次真实完成E2E/ms','到达批次惩罚E2E/ms','需求强度/请求每秒','CPU剩余工作','T动作 0 KEEP / 1 R']):ax.set_ylabel(label)
        axes[0].legend();axes[0].set_title('EXP109 '+title)
        axes[-1].set_xlabel('环境步；每步24秒代表窗口=2宏观小时，完整168步末8秒tail；回合边界断线')
        fig.savefig(folder/(prefix.rstrip('.')+'.png'),dpi=140);plt.close(fig)
    if labels:
        fig,axes=plt.subplots(2,1,figsize=(12,8),layout='constrained')
        for i,pair in enumerate(labels):
            for a in ('K','R'):
                m=pair[a];axes[0].scatter(i+(-.12 if a=='K' else .12),m['P']/m['request_n']*1000,label=a if i==0 else None)
            axes[1].bar(i,pair['delta_utility'])
        axes[0].legend();axes[0].set_ylabel('八步任务惩罚E2E/ms');axes[1].set_ylabel('有限比较 U_R−U_K');axes[1].axhline(0,color='gray',lw=.7)
        axes[1].set_xticks(range(len(labels)),[x['id'] for x in labels]);axes[0].set_title('真实训练状态物理对照；不是完整回合最优Q标签')
        fig.savefig(folder/'paired_training.png',dpi=140);plt.close(fig)


def report(p):
    results={f.stem:c.read(f) for f in (ROOT/'episodes').glob('*.json') if not f.stem.startswith('pair.')}
    labels=c.read(ROOT/'labels.json')['pairs'] if (ROOT/'labels.json').exists() else []
    coverage,update_audit=evidence(p,results)
    figures(results,labels)
    budget=e.prior.Engine(ROOT,p,ROOT).budget();progress=c.read(ROOT/'progress.json') if (ROOT/'progress.json').exists() else {}
    status=progress.get('status','running');complete=all(f'test.{i}.{a}' in results for i in range(2) for a in p['evaluation']['test_arms'])
    stop_text={
        'stopped_insufficient_coverage':'三个预登记训练场景已执行，但没有达到“至少两个回合各提供自然风险状态”的条件。因此未运行配对分支、正式参数更新或独立评价；本轮未取得训练修复，不能称为研究成功。',
        'stopped_no_physical_support':'预登记风险状态已经完成物理对照，但没有提供至少一个REDEPLOY正收益标签；按协议停止。本轮未进行正式参数更新或独立评价。',
        'incomplete':'执行发生异常，已完成物理量和错误记录保留。本轮未完成研究要求，禁止把部分结果视为验收。'}
    outcomes={}
    if complete:
        base=[results[f'test.{i}.2h'] for i in range(2)]
        for arm in ('before','control','ranking'):outcomes[arm]=assessment([results[f'test.{i}.{arm}'] for i in range(2)],base)
    c.write(ROOT/'outcome.json',dict(status=status,independent_evaluation_complete=complete,outcomes=outcomes,budget=budget))
    audit=c.read(ROOT/'zero_audit.json')
    lines=['# EXP109：真实物理对照辅助T动作价值学习','',
        f'当前执行状态：`{status}`。生成时间：{c.now().isoformat()}。', '',
        '## 结论','',
        ('已完成真实训练与两个新独立场景评价。修改方案主验收'+('通过。' if outcomes['ranking']['passed'] else '未通过。') if complete else
         stop_text.get(status,'当前执行尚未结束，不能给出完整修复验收结论。')),'',
        '目标是在请求时延与可靠性得到维持时，由T自主保持或提交D生成的唯一候选，减少部署变化和资源成本。本轮冻结EXP107 Seed13最终D/S，保留work060、32节点、28阶段、3500用户、原Reward、Finish-PF与链路分配。每步24秒代表窗口对应2宏观小时，168步末仅8秒tail。', '',
        '## 观测与身份核验','',
        f'源完整检查点：`{e.SOURCE}/models/last.pt`，SHA256 `{audit["source_sha"]}`。D/S、target、价值基线、优化器及Replay均按原EXP107协议恢复。T历史3214次更新、1670条Replay完整继承，两训练臂独立复制。', '',
        '54维输入已包含旧/候选阶段压力分位数及差异、需求强度与变化、CPU/链路积压、上一请求批次未完成数和剩余时域。p19原观测反变换得到旧最大压力1.1827865、候选0.3542118、动作前在途5；原Q和KEEP动作复现。该输入没有具体阶段/节点身份，也不是完整物理状态。本轮未增加观测。', '',
        '## 固定实验设计','',
        '三个新训练回合由源冻结贪心T采集；选择规则是自然旧最大阶段压力>1且候选<1、每回合最多2点、间隔16步、全轮最多4点，至少两个回合各有一点才继续。规则只选择离线采样位置，不改变主轨迹动作。开口列表在任何分支之前封存，所有分支结果保留。', '',
        '每点保存完整环境/队列/外部上下文/RNG/唯一候选。K/R仅首动作不同，此后同一冻结源贪心策略，八步物理比较加一个普通结算步；不加tail。标签delta=U_R−U_K，其中U包括八步费用、八批新到达请求的惩罚总量及前一批次受影响信用。它是有限续策的比较，不是168步最优Q。', '',
        '两臂使用相同新事实及分支普通一步转移、相同旧Replay和索引序列，每臂1002次DDQN更新。公共离线更新日程用于隔离辅助损失，并非原在线训练日程的精确复现。control辅助权重0；ranking权重0.1，loss=原Huber TD loss+0.1×mean relu(|delta|−sign(delta)×(qR−qK))。lambda=1、C0/P0、固定b0、gamma=1、每64次target同步及Adam配置不变。', '',
        '该间隔监督的结构参考[Hester等，Deep Q-learning from Demonstrations](https://arxiv.org/abs/1704.03732)。本轮并非DQfD复现，有限物理标签不保证长期最优；0.1为事前一次性工程权重，没有搜索。推理仅由原T网络贪心选择，辅助项不参与动作过滤。', '',
        '## 已执行量','',
        f'物理尝试/完成：{budget["attempted"]}/{budget["completed"]}GS；上限2200。tail尝试/完成：{budget["tail_attempted"]}/{budget["tail_completed"]}秒。正式T新增更新：{budget["T"]}；丢弃副本工程更新：{budget["engineering_T"]}；D/S新增：{budget["D"]}/{budget["S"]}。', '',
        '计划物理量：采集504，配对最多72，两个新场景四策略1344，原故障回归168，共最多2088GS，112GS仅必要恢复。零GS测试确认alpha=0与原DDQN一次更新的网络、target、Adam和索引逐项一致，排序梯度方向正确，完整T状态可恢复。', '',
        '工程测试的3次更新使用可丢弃副本和算术标签，参数未进入正式模型或Replay；不能计为真实物理训练成果。', '',
        '## 自然状态覆盖', '',
        '|训练回合|观察决策数|风险状态|选中开口|旧压力最大值|需求变化>10%次数|',
        '|---|---:|---:|---:|---:|---:|']
    for i,v in coverage.items():
        lines.append(f'|{i}|{v["decisions"]}|{v["risk_states"]}|{v["selected"]}|{v["max_old_pressure"]}|{v["demand_changes"]}|')
    lines += ['',
        '## 完整评价与采集结果','',
        '|轨迹|完成/惩罚E2E ms|原Reward和|P99 ms|到达/完成|截尾/drop/终点/严重|实际变化/R/KEEP|初始/holding/switch/总费|',
        '|---|---|---:|---:|---|---|---|---|']
    for name,z in results.items():
        m=z['metrics'];lines.append(f'|{name}|{m["task_e2e"]*1000:.6f}/{m["task_penalized"]*1000:.6f}|{m["reward_sum"]:.6f}|{m["p99"]*1000:.6f}|{m["requests"]}/{m["completed"]}|{m["censored"]}/{m["dropped"]}/{m["terminal"]}/{m["severe"]}|{m["changes"]}/{m["redeploy"]}/{m["keep"]}|{m["initial"]:.6f}/{m["holding"]:.6f}/{m["switch"]:.6f}/{m["total"]:.6f}|')
    lines += ['', '## 真实训练状态配对', '', '|开口|K八步惩罚ms|R八步惩罚ms|K/R费用|U_R−U_K|K/R严重槽|','|---|---:|---:|---|---:|---|']
    for pair in labels:
        k,r=pair['K'],pair['R'];lines.append(f'|{pair["id"]}|{k["P"]/k["request_n"]*1000:.6f}|{r["P"]/r["request_n"]*1000:.6f}|{k["cost"]:.6f}/{r["cost"]:.6f}|{pair["delta_utility"]:.9f}|{k["severe"]}/{r["severe"]}|')
    if outcomes:
        lines += ['', '## 两新场景合并主验收', '', '|策略|完成时延差%|惩罚时延差%|总费差%|时延/可靠性/成本|总判定|','|---|---:|---:|---:|---|---|']
        for name,v in outcomes.items():lines.append(f'|{name}|{v["completed_delta_pct"]:.6f}|{v["penalized_delta_pct"]:.6f}|{v["total_delta_pct"]:.6f}|{v["delay"]}/{v["reliable"]}/{v["cost"]}|{v["passed"]}|')
        lines += ['', '合并时延按请求分子与对应分母重算，未平均环境步或场景均值。可靠性逐场景对照，费用与部署按两场景总和。原失败回归不并入独立验收。训练损失或排序吻合不能替代该验收。']
    lines += ['', '## 图与复现', '',
        '原始点全部保留，独立回合断线。完整请求账本与状态位于本地episodes/states，图及轻量证据随Git提交。冻结采集曲线不是学习收敛曲线；参数更新图与物理曲线分开。', '',
        '```powershell','C:\\tool\\python\\python.exe scripts/exp109_run.py --phase all','C:\\tool\\python\\python.exe scripts/exp109_run.py --phase resume','C:\\tool\\python\\python.exe scripts/exp109_run.py --phase report','```','',
        'resume校验协议、源模型及源码身份，不重置预算。采集保存完整物理边界；梯度每16次原子提交，未提交的已执行梯度不默默重做。完整评价按回合缓存恢复，未完整回合的重放仍须重新计账。']
    for f in sorted((ROOT/'figures').glob('*.png')):lines += ['',f'![{f.stem}](../../{f.as_posix()})']
    lines += ['', '## 本轮边界与结束决定', '',
        '没有更换需求种子、降低风险门槛或扩展算法。风险覆盖不足只说明本轮预登记采集没有提供足够训练证据，不证明排序辅助损失无效；如果完成评价仍失败，也不通过继续调权重寻找有利结果。本轮到此停止，后续改变采集设计或训练规则需要新的授权。', '',
        '源码预登记提交为86d1d3b，结果归档提交及远端核验见runs/results/EXP109/backup_receipt.json。完整本地文件哈希见local_manifest.json，原始统计与同流、更新索引核验见statistics_audit.json。']
    DOC.mkdir(exist_ok=True,parents=True);(DOC/'AI_RESEARCH_REVIEW.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    if status!='running':
        assert budget['attempted']<=2200 and budget['D']==budget['S']==0
        c.write(ROOT/'completion_receipt.json',dict(status=status,at=c.now().isoformat(),budget=budget,
            formal_training_complete=budget['T']==2004,independent_evaluation_complete=complete,
            research_passed=complete and outcomes['ranking']['passed'],source_unchanged=True,
            next_action='none; no automatic search or additional experiment'))
