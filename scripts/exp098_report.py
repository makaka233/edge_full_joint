"""Rebuild EXP098 figures and Chinese handoff using saved measurements only."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scripts import exp093_run as r

ROOT=Path('runs/results/EXP098');DOC=Path('research/EXP098')
POLICIES=['initial','last','last_2h','last_24h','original_2h']
NAMES=dict(initial='随机初始化',last='联合训练last',last_2h='last D/S固定2h',last_24h='last D/S固定24h',original_2h='原EXP093 D/S固定2h')

def aggregate(values):
    n=sum(m['requests'] for m in values);done=sum(m['completed'] for m in values)
    return dict(task_e2e=sum(m['task_completed_sum'] for m in values)/done if done else None,
        task_penalized=sum(m['penalized_sum'] for m in values)/n if n else None,
        requests=n,completed=done,completion_rate=done/n if n else None,
        **{k:sum(m[k] for m in values) for k in ('reward_sum','holding','initial','switch','total','changes','redeploy','noop','keep','censored','dropped','terminal','severe')})

def table(values):
    out=['|评价回合/策略|回报总和|完成均值ms|惩罚均值ms|完成率|删失/drop/末端/severe|变化/R/no-op|初始费|holding|后续switch|total|',
         '|---|---:|---:|---:|---:|---|---|---:|---:|---:|---:|']
    for label,m in values:
        out.append(f"|{label}|{m['reward_sum']:.5f}|{1000*m['task_e2e']:.5f}|{1000*m['task_penalized']:.5f}|{100*m['completion_rate']:.5f}%|"
                   f"{m['censored']}/{m['dropped']}/{m['terminal']}/{m['severe']}|{m['changes']}/{m['redeploy']}/{m['noop']}|"
                   f"{m['initial']:.6f}|{m['holding']:.6f}|{m['switch']:.6f}|{m['total']:.6f}|")
    return '\n'.join(out)

def report(plan):
    DOC.mkdir(parents=True,exist_ok=True);figdir=ROOT/'figures';figdir.mkdir(parents=True,exist_ok=True)
    files=sorted((ROOT/'compact').glob('*.json'))
    data={p.stem:r.read(p) for p in files}
    trains=sorted([v for k,v in data.items() if k.startswith('train.')],key=lambda v:v['episode'])
    vals=sorted([v for k,v in data.items() if k.startswith('validation.')],key=lambda v:v['training_steps'])
    tests={k:v for k,v in data.items() if k.startswith('test.')}
    session=r.read(ROOT/'sessions.json') if (ROOT/'sessions.json').exists() else {}
    budget=r.read(ROOT/'physical_budget.json') if (ROOT/'physical_budget.json').exists() else {}
    init=r.read(ROOT/'initialization.json') if (ROOT/'initialization.json').exists() else {}
    receipt=r.read(ROOT/'backup_receipt.json') if (ROOT/'backup_receipt.json').exists() else None
    stop=r.read(ROOT/'training_stop.json') if (ROOT/'training_stop.json').exists() else None
    n=len(trains);counts=trains[-1]['updates_after'] if trains else dict(D=0,V=0,S=0,T=0)
    all_tests=len(tests)==15;pooled={};flow={};checks={}
    for i in range(3):
        group=[tests.get(f'test.{i}.{p}') for p in POLICIES]
        if all(group):
            flow[str(i)]=len({z['trace_hash'] for z in group})==1
            assert flow[str(i)],'Different exogenous request flow'
            same=[tests[f'test.{i}.{p}']['rows'][0]['active_matrix'] for p in ['last','last_2h','last_24h']]
            assert len(set(same))==1,'Same D/S initial deployment mismatch'
    for p in POLICIES:
        values=[tests[f'test.{i}.{p}']['metrics'] for i in range(3) if f'test.{i}.{p}' in tests]
        if len(values)==3:pooled[p]=aggregate(values)
    if all_tests:
        base=pooled['original_2h'];last=pooled['last']
        for i in range(3):
            b=tests[f'test.{i}.original_2h']['metrics'];m=tests[f'test.{i}.last']['metrics']
            checks[str(i)]=dict(delay_ok=m['task_e2e']<=1.01*b['task_e2e'] and m['task_penalized']<=1.01*b['task_penalized'],
                reliable=all(m[k]<=b[k] for k in ('censor_rate','dropped','terminal','severe')) and m['completion_rate']>=b['completion_rate'],
                mean_change_pct=100*(m['task_e2e']/b['task_e2e']-1))
        passed=last['task_e2e']<=1.01*base['task_e2e'] and last['task_penalized']<=1.01*base['task_penalized'] and all(v['reliable'] for v in checks.values()) and last['changes']<base['changes'] and last['switch']<base['switch'] and last['total']<=base['total']
        learned=last['reward_sum']>pooled['initial']['reward_sum'] and last['task_e2e']<pooled['initial']['task_e2e']
    else:passed=learned=None
    audit=dict(at=r.now(),planned_training_episodes=32,completed_training_episodes=n,training_steps=n*168,
        validation_checkpoints=[v['training_steps']//168 for v in vals],test_episodes=len(tests),
        execution_complete=n==32 and len(vals)==8 and all_tests,applicable_tests_complete=all_tests,
        task_passed=passed,learning_gain=learned,updates=counts,physical=budget,sessions=session,
        same_flow=flow,per_case_checks=checks,stop=stop)
    r.write(ROOT/'outcome.json',dict(aggregate=pooled,per_case=checks,learning_gain=learned,task_passed=passed))
    r.write(ROOT/'completion_audit.json',audit)
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False})
    if trains:
        fig,ax=plt.subplots(2,1,figsize=(11,7),sharex=True)
        xs=[v['training_steps'] for v in trains]
        ax[0].plot(xs,[v['metrics']['reward_sum'] for v in trains],'o-',ms=4)
        ax[0].set_ylabel('原始回合总回报 G_episode')
        ax[1].plot(xs,[v['metrics']['task_e2e']*1000 for v in trains],'o-',label='真实完成任务均值')
        ax[1].plot(xs,[v['metrics']['task_penalized']*1000 for v in trains],'o-',label='全请求惩罚均值')
        ax[1].set_ylabel('端到端时延（ms）');ax[1].set_xlabel('累计训练环境步（每168步一个训练回合）');ax[1].legend()
        for aa in ax:aa.grid(alpha=.2)
        fig.suptitle(f'EXP098 从随机初始化联合训练：{n}个回合；D/V/S/T更新 {counts["D"]}/{counts["V"]}/{counts["S"]}/{counts["T"]}')
        fig.tight_layout();fig.savefig(figdir/'training.png',dpi=160);plt.close(fig)
    if vals:
        fig,ax=plt.subplots(2,1,figsize=(10,7),sharex=True);xs=[v['training_steps'] for v in vals]
        ax[0].plot(xs,[v['metrics']['reward_sum'] for v in vals],'o-');ax[0].set_ylabel('原始回合总回报')
        ax[1].plot(xs,[v['metrics']['task_e2e']*1000 for v in vals],'o-');ax[1].set_ylabel('任务加权完成时延（ms）')
        ax[1].set_xlabel('累计训练环境步');fig.suptitle('EXP098 固定验证场景评价（无探索、无参数更新）')
        for aa in ax:aa.grid(alpha=.2)
        fig.tight_layout();fig.savefig(figdir/'validation.png',dpi=160);plt.close(fig)
    if all_tests:
        fig,axes=plt.subplots(1,3,figsize=(16,5))
        for i,ax in enumerate(axes):
            ms=[tests[f'test.{i}.{p}']['metrics']['task_e2e']*1000 for p in POLICIES]
            ax.bar(range(5),ms);ax.set_xticks(range(5),[NAMES[p] for p in POLICIES],rotation=35,ha='right');ax.set_title(f'独立评价场景{i+1}');ax.set_ylabel('真实完成任务均值（ms）')
        fig.suptitle('EXP098 独立测试：全部预登记策略');fig.tight_layout();fig.savefig(figdir/'test.png',dpi=160);plt.close(fig)
    status='完整执行32回合主计划及独立测试' if audit['execution_complete'] else f'已完成{n}/32个训练回合、{len(vals)}/8个验证检查点、{len(tests)}/15个测试回合；计划未全部完成'
    first=['# EXP098：从随机初始化开始的 D/S/T 联合训练', '', f'执行状态：**{status}**。',
        f'最终任务验收：**{"通过" if passed else "未通过" if passed is False else "尚无完整测试，不能判定"}**。',
        f'实际D/V/S/T更新：**{counts["D"]}/{counts["V"]}/{counts["S"]}/{counts["T"]}**；训练环境步{n*168}。',
        f'相对随机初始化的独立测试回报与时延同时改善：**{"是" if learned else "否" if learned is False else "尚不能判定"}**。', '',
        '## 研究目标与算法', '',
        'D生成合法28×32部署，S逐阶段调度，T选择KEEP/REDEPLOY。目标为低时延和可靠性下减少部署与资源费用。本轮D/S/T学习参数重新初始化；未加载旧学习权重作为训练起点。保留S固定资源先验、D既有结构化初始化。初始指纹、空优化器和计数见initialization.json。', '',
        'D采用8步Actor–Critic，独立V隐藏层64/32；输入完整动作前D特征展平加12维运行信息。D/T gamma=1，直接优化原系统回报r=−(10μ+holding+switch)，不使用C0/P0/λ/b0。S沿用原局部阶段时延奖励，与系统目标的数值不完全相同。每8步冻结版本采集后更新，回合内队列不重置。T下一观察等待更新后唯一实际候选；V非终止bootstrap用更新前网络。', '',
        'work060：32节点、28阶段、3500用户，原Finish-PF/KKT和链路竞争。24秒物理窗代表2小时宏观需求；168步为14天需求抽象，不是逐秒模拟现实14天的全部请求。只有回合末做8秒有限结算。资源费用是代理量，未包含推理能耗。', '',
        '## 固定验证与学习证据','',table([(f"验证回合{v['training_steps']//168}",v['metrics']) for v in vals]),'']
    if vals:
        best=max(vals,key=lambda z:(z['metrics']['reward_sum'],z['training_steps']))
        v0,vf=vals[0]['metrics'],vals[-1]['metrics'];recent=vals[-min(4,len(vals)):]
        first += [f"固定验证best位于训练回合{best['training_steps']//168}。best只按验证回报选择，不替换last测试。",
            f"固定验证从初始点至最新点：回报{v0['reward_sum']:.5f}→{vf['reward_sum']:.5f}，变化{vf['reward_sum']-v0['reward_sum']:+.5f}；完成均值{v0['task_e2e']*1000:.5f}→{vf['task_e2e']*1000:.5f}ms。",
            '最近固定验证回报依次为：'+ '、'.join(f"{z['metrics']['reward_sum']:.5f}" for z in recent)+'；完成均值依次为：'+ '、'.join(f"{z['metrics']['task_e2e']*1000:.5f}ms" for z in recent)+'。',
            f"最近{len(recent)}个固定验证点的回报极差为{np.ptp([z['metrics']['reward_sum'] for z in recent]):.5f}，完成时延极差为{1000*np.ptp([z['metrics']['task_e2e'] for z in recent]):.5f}ms。",
            '趋稳结论：以上为有限检查点的实测波动，不能仅凭末点或loss确认收敛。训练回合难度不同，训练点的升降也不能单独证明收敛。单个训练种子不支持跨初始化稳定性结论。','']
    if trains:
        latter=trains[len(trains)//2:];earlier=trains[:max(1,len(trains)//2)]
        first += [f"训练前半段原回合回报均值{np.mean([z['metrics']['reward_sum'] for z in earlier]):.5f}，后半段{np.mean([z['metrics']['reward_sum'] for z in latter]):.5f}；后半段标准差{np.std([z['metrics']['reward_sum'] for z in latter]):.5f}。这是不同训练场景的描述，学习判断优先使用固定验证和独立测试。",'']
    first += ['## 独立测试逐场景结果','',table([(f"场景{i+1} / {NAMES[p]}",tests[f'test.{i}.{p}']['metrics']) for i in range(3) for p in POLICIES if f'test.{i}.{p}' in tests]),'',
        '## 三场景按真实任务分子分母汇总','',table([(NAMES[p],pooled[p]) for p in POLICIES if p in pooled]),'']
    if all_tests:
        last=pooled['last'];base=pooled['original_2h'];initial=pooled['initial']
        first += [f"last相对原成熟D/S固定2h：完成均值变化{100*(last['task_e2e']/base['task_e2e']-1):.5f}%，惩罚均值变化{100*(last['task_penalized']/base['task_penalized']-1):.5f}%；总费用变化{100*(last['total']/base['total']-1):.5f}%。",
            f"相对随机初始化：三测试回合回报总和变化{last['reward_sum']-initial['reward_sum']:.5f}，完成任务均值变化{(last['task_e2e']-initial['task_e2e'])*1000:.5f}ms。",
            '逐场景性能与可靠性：'+ '；'.join(f"场景{int(i)+1}：两项1%{'通过' if c['delay_ok'] else '未通过'}，可靠性{'不劣' if c['reliable'] else '退化'}，完成时延{c['mean_change_pct']:+.5f}%" for i,c in checks.items()),'']
    first += ['## 尾部、失败、成本与保持时间','',
        '|场景/策略|惩罚P95/P99 ms|完成P99 ms|最差槽回报|CPU/链路末工作|完整保持段h|末尾右删失|',
        '|---|---|---|---:|---|---|---|']
    for k,z in tests.items():
        m=z['metrics'];hi=m['holding_intervals']
        first.append(f"|{k}|{m['p95']*1000:.4f}/{m['p99']*1000:.4f}|{m['completed_p99']*1000:.4f}|{m['worst_reward']:.5f}|{m['cpu_end']:.5f}/{m['link_end']:.5f}|{hi['complete_hours']}|{hi['right_censored_hours']}h|")
    first += ['', '删失、drop、末端残留可能重叠，未相加。severe仍为reward_raw≤−20的槽数。完成任务均值包含实际晚完成，惩罚均值保留原cohort绝对截止。P99来自请求样本，不平均槽P99；所有原始负峰保留。R命令、实际矩阵变化、no-op分别统计；右删失段不是完整周期。', '',
        '## 执行预算与恢复','',f"本轮活动时间{session.get('active_seconds',0):.2f}秒；前序累计{plan['prior_active_seconds']:.2f}秒；总上限43200秒。",
        f"物理尝试{budget.get('attempted',0)}、完成{budget.get('completed',0)}环境步，事件{budget.get('events',0)}，有限尾部{budget.get('tail_seconds',0)}秒。计划9240步、尝试硬上限9576步。",
        f"梯度尝试（失败批次保守预记）：{budget.get('gradient_attempts',{})}；成功模型累计更新以报告首部计数为准。",
        f"停止原因：{stop['reason'] if stop else session.get('status','尚未生成停止回执')}。支持完整回合边界恢复；中途失败不宣称无损恢复，未提交计算仍计尝试量。",
        f"运行错误：{session.get('error','无已记录运行错误')}。", '',
        '## 文件与复现','',
        '`C:\\tool\\python\\python.exe scripts/exp098_run.py --phase all`；同命令或`--phase resume`按完整回合恢复；`--phase report`只重建报告，不运行物理。', '',
        '协议与配置：research/EXP098/PROTOCOL.md、runs/results/EXP098/protocol.json；初始化/源码：initialization.json、execution_manifest.json；本地完整请求账本：episodes/*.json；轻量逐步记录：compact/*.json；梯度日志：updates.jsonl；尝试台账：attempts.jsonl、physical_budget.json；last.pt含模型/target/Adam/回放/RNG及计数，best.pt为验证选择。权重不上传。', '',
        f"基准提交：{plan['baseline']}。归档提交：{receipt['commit'] if receipt else '本报告生成后归档，以backup_receipt.json回执为准'}。", '',
        '![原始训练回报](../../runs/results/EXP098/figures/training.png)',
        '![固定验证](../../runs/results/EXP098/figures/validation.png)',
        '![独立测试](../../runs/results/EXP098/figures/test.png)', '',
        '## 研究判断与下一步','']
    if not all_tests:first += ['尚未形成完整独立测试，不能宣布达到任务要求。应先完成已登记评价或明确预算阻断，不扩展算法。']
    elif passed:first += ['本次单种子结果支持任务目标；是否收敛仍须结合全部验证点，不作理论或跨初始化保证。后续优先独立训练种子复核，本轮不自动执行。']
    elif learned:first += ['真实交互与梯度更新带来独立测试学习收益，但最终性能/可靠性/费用约束尚未全部满足。下一步优先依据固定验证和last固定周期对照定位T贡献与D/S能力，不通过修改物理或验收口径制造通过。本轮不自动扩训或扫参。']
    else:first += ['本次没有获得回报与时延同时改善的完整证据。不能把梯度执行、loss下降或少部署当作成功；下一步优先复核8步信用与多模块目标的实际行为后果，本轮不自动追加算法。']
    (DOC/'AI_RESEARCH_REVIEW.md').write_text('\n'.join(first)+'\n',encoding='utf8')
    manifest={}
    for p in (ROOT/'episodes').glob('*.json'):manifest[str(p)]=dict(bytes=p.stat().st_size,sha256=r.digest(p))
    for p in [ROOT/'last.pt',ROOT/'best.pt']:
        if p.exists():manifest[str(p)]=dict(bytes=p.stat().st_size,sha256=r.digest(p))
    r.write(ROOT/'local_manifest.json',manifest)
