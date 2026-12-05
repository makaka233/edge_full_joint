"""UTF-8 handoff and unsmoothed data plots. No model or request-ledger publication."""
from pathlib import Path
import subprocess
import numpy as np
from scripts import exp112_engine as e
from scripts.exp107_report import offset
c=e.c;ROOT=e.ROOT;DOC=Path('research/EXP112')

def metric(value,scale=1,digits=4):
    return '未定义' if value is None or not np.isfinite(value) else f'{value*scale:.{digits}f}'

def protocol_doc(p):
    DOC.mkdir(parents=True,exist_ok=True)
    text='''# EXP112 预登记协议

本轮只自动执行工程核验、80步可丢弃学习烟测、24步物理检查和8条旧模型冻结参考。正式双种子训练由用户本地启动。旧实验只读。

基准为 exp111-ranking-cross-seed / 44e7ce18b9c914e74e7875c7988f491401fceba7。使用同一源码目录的新分支 exp112-dynamic-user-lifecycle。

## 环境与个人计划

固定32节点、52无向链路、10服务、28阶段、work060工作量、资源、Finish-PF/KKT、最短路、即时部署及原截止规则。1步代表24物理秒与2宏观小时；168步代表14天需求形状，不是连续模拟14天请求。独立8步D/S回合和168步T回合仅在真实终点增加8秒tail。

初始3500、范围2500—4500。用户ID由独立计划种子及注册顺序组成。身份、区域、接入节点和个人五类偏好保持不变；活动区间为整数[s,e)，退出不清队列。每次登入先确定8—36周期时长，至少离线2周期后可重返；新登入人数中最多35%复用已离线身份。

波动计划的目标人数在2500—4500均匀抽取，目标保持12—30周期，每周期目标迁移不超过100人；退出只能按既有个人期限，不能提前取消。注册/重返填补到目标的缺口，因此实际下降可能晚于目标下降。区域登入热点每次目标切换重抽，权重4；基础节点权重对数正态sigma0.43、个人偏好混合Dirichlet alpha2。没有固定锯齿。稳定场景人数3500但仍有人员更替；增长/下降场景从3500向4500/2500推进，目标第84周期到达，允许个人期限造成下降滞后。完整参数在 configs/exp112_lifecycle.json。

计划跨度182期，在物理执行前生成并封存JSON与SHA256，支持case.lifecycle.plan_file指定外部计划，缺失则报错。D/S短回合从预登记0—159偏移处截取8期，场景类型按稳定/增长/下降/波动轮换。计划完整起点3500，短回合可开始于其他活跃规模。完整T回合从第1期开始。

固定人均20/3500请求/秒；无其他因子时2500/3500/4500对应14.285714/20/25.714286请求/秒。保留日内、长期强度、区域和服务偏好随机性；EXP112绕开旧work060每期总流量重归一化，人口及区域构成真实影响总负载。原场景不启用新配置。用户计划、需求创新、解码和探索使用分离随机流。

## 状态与学习

D原19维逐阶段节点特征加20维计划摘要，仍是原结构化Gaussian92维输出及合法28×32解码。T原53维加20维计划摘要加剩余期限，共74维；两者保留原隐藏层宽度。20维为当前及未来1/3/6期的全网和4区域人数，统一除以3500。摘要仅由登记计划产生，不读取未来随机业务、任务或奖励。S及D原小价值基线保持结构不变。旧EXP107参考用原D19维/T54维，丢弃新增计划信息，不改历史权重。

D原Reward=-10×period_mean惩罚时延−费用，gamma=.99；S原阶段DDQN；T=-C/C0−P/P0、lambda1、gamma1和原中心化/target规则。不同人口下D仍按环境步均值而T使用请求总量，目标不是完全相同；本轮披露差别而不修改权重。C0/P0仅用本种子5040步D/S训练数据封存为每步平均分子×168，后续固定。人口变化不会在T单步内重新归一化消除。

每种子D/S630×8，T8×168，再两次(D/S21×8+T168)，7056训练步。预期D/原价值基线各672，S43008，T3214真实更新。各阶段保留优化器、target、回放与RNG；T经验只抽取实际D/S版本相符样本，同版本不同场景可共用，记录唯一经验与真实抽样次数。无排序辅助项。分阶段交替更新不等于同一连续回合同步更新三模块。

## 数据、验收与预算

两种子20261113/20261117，独立EXP112命名空间。固定验证D/S0/315/630回合、T0/4/8回合及两轮交替各阶段末，共10×168步/种子。四类未见测试各168步，对照initial、last、同last D/S固定2h、固定24h和KEEP。相同外生用户及请求流逐条哈希核对，后继物理队列允许因策略不同分化。验证best按原Reward最大、并列取晚；测试统一last。

正常总量：正式训练14112 + 固定验证3360 + 测试6720 + 冻结旧模型参考1344 + 烟测80 + 检查24 =25640GS。硬上限26000，额外360只用于明确登记的工程失败/恢复尝试，禁止自动重试或追加算法。tail和事件另记。第一种子完整执行且未触发安全停止才进入第二种子，普通1%波动不设额外准入门槛。

非有限数、身份/资源守恒错误停止；连续3个已结算严重槽(原Reward≤−20)或大量截尾槽(≥10且≥1%)并伴随积压增长，停止后续运行。独立失败槽保留，不据此删点或调参。评价使用同一持续严重失效规则。失败后不自动重启。

最终逐种子、逐场景报告请求加权真实完成/惩罚均值、P99、截尾/drop/终局残留/完成率/severe；重叠失败计数不相加。相对同模型2h两项均值≤1.01，可靠性不降低、实际变化及switch严格减少、total不增加。400ms仅是期望量级。跨场景重新汇总分子分母，不能平均均值掩盖失败。

## 恢复与运行

DS只支持真实8步边界提交；T保存完整物理队列、环境、pending信用、下一实际候选和学习状态，可在请求暂停时恢复。未提交异常前缀保留并计账，不伪称任意断电无损，不自动重做梯度。预算文件与协议共同校验，不能换目录清零。

在项目根目录执行 C:\\tool\\python\\python.exe scripts/exp112_run.py --phase prepare，然后 --phase smoke。工程完成后等待用户运行 --phase train；--phase pause 请求安全暂停，--phase resume 仅接受明确暂停状态，--phase report 重建报告，--phase backup 仅归档轻量证据。正式训练完成自动报告与GitHub备份，权重/计划全表/完整请求账本/物理快照留本机。
'''
    text+='\n已更正预算中的tail纯算术：正常计划11464物理秒；三个8步检查前缀没有tail。\n'
    if p.get('preparation_execution_commit'):
        text+=f"\n已执行烟测与冻结参考源码提交：`{p['preparation_execution_commit']}`；协议原件为preparation_revisions/002/protocol.json。随后只完善恢复账本保护、观测日志、图表与入口，不改变动作、Reward、物理流或优化器规则。新增2GS用于保存状态的真实下一步恢复一致性，不加入正式训练。\n"
    (DOC/'PROTOCOL.md').write_text(text,encoding='utf8')

def curves(root):
    from scripts.exp112_figures import curves as render
    return render(root,c)


def report(p):
    protocol_doc(p);DOC.mkdir(parents=True,exist_ok=True)
    budget=e.Engine(ROOT/'accounting',p).budget();zero=c.read(ROOT/'zero_checks.json') if (ROOT/'zero_checks.json').exists() else {}
    ready=(ROOT/'preparation.json').exists() and c.read(ROOT/'preparation.json')['complete']
    lines=['# EXP112 动态终端用户生命周期与分阶段D/S/T训练','',
        f"生成时间（北京时间）：{c.now().isoformat()}。基准提交 `{p['base_commit']}`；分支 `{p['branch']}`。",
        '',f"**工程准备：{'完成' if ready else '尚未全部通过'}。正式训练：{'已由用户启动，以下按实际账本报告' if (ROOT/'formal_started.json').exists() else '未启动，等待用户本地运行'}。工程核验不能替代收敛或独立研究验收。**",'',
        '目标是用户加入、退出及区域业务变化时维持低请求时延与可靠性，通过自主KEEP减少不必要的重部署和费用。D产生合法完整28×32矩阵，S逐请求逐阶段调度，T选择KEEP/REDEPLOY。保持原资源竞争与即时切换。',
        '', '## 实际修改与数学边界','',
        '旧需求路径在用户数变化时反调人均率，work060还重归一化总流量。新增独立配置绕开这两处抵消，固定人均20/3500请求/秒。节点、链路、阶段负载、原Reward及KKT没有改动。新用户ID不覆盖、不重编号；每次活动区间提前确定；用户退出只取消新的到达资格，在途任务继续执行。计划JSON及身份哈希保留本地。',
        'D增加20维计划摘要，原19维扩为39维；T从54扩为74维；S与D小价值基线不变。当前和未来1、3、6期的全网及四区域人数是已登记信息，不是未来随机请求。旧EXP107模型使用原接口，权重只读。',
        '无其他随机因子时2500/3500/4500用户对应14.285714/20/25.714286请求/秒；实际还乘原长期、日内和区域因子。D仍优化环境步平均惩罚时延，T使用全请求惩罚分子，因此跨人口规模的目标权重不完全相同。本轮不调Reward。C0/P0在各种子D/S基础训练后仅由其训练数据封存，人口增多对T惩罚总量的影响不会每期被抵消。',
        '完成E2E=真实完成时延总和/真实完成数；惩罚E2E=惩罚总和/到达数。晚完成与原截止截尾同时保留。汇总重新累加分子分母，原Reward与T训练效用分别保存。',
        '', '## 预登记执行量与恢复','',
        '每种子7056训练GS：630×8步D/S、8×168步T、两轮168步D/S与168步T。两种子正式24192GS（训练14112、固定验证3360、四场景五臂测试6720），旧模型参考1344，工程104，正常25640；尝试硬上限26000。预期每种子D/价值基线各672、S43008、T3214次更新。',
        f"实际总尝试 **{budget['attempted']}GS**，完成 **{budget['completed']}GS**；tail尝试/完成 {budget['tail_attempted']}/{budget['tail_completed']}秒；物理事件 {budget['events']}。",
        f"正式梯度 D={budget['D']}、价值基线={budget['baseline']}、S={budget['S']}、T={budget['T']}。工程梯度单列 D={budget['engineering_D']}、价值基线={budget['engineering_baseline']}、S={budget['engineering_S']}、T={budget['engineering_T']}。",
        'D/S仅在真实8步回合提交；T保存真实队列、在途请求、环境、下一候选、pending信用、target、优化器、回放与RNG。正常暂停支持恢复；异常未提交尝试仍计账，不静默重跑。不同场景同D/S版本共享有效Replay，旧版本不得重标。',
        '', '## 核验结果','',f"零GS核验：{'通过' if zero.get('passed') else '未完成'}。明细见 `runs/results/EXP112/zero_checks.json`。"]
    for name in ('smoke/result.json','physical_checks.json'):
        f=ROOT/name
        if f.exists():
            z=c.read(f);lines+=['',f'`{f}`：'+json_summary(z)]
    outcomes={};aggregate_results={}
    for root in [ROOT/'smoke',ROOT/'references',*[ROOT/f'seed{s}' for s in p['seeds']]]:
        zs=curves(root)
        if not zs:continue
        lines+=['',f'## {root.name} 实际结果','',
            '|回合/策略|到达/真实完成|完成ms|惩罚ms|惩罚/完成P99 ms|Reward总和|截尾/drop/残留/severe|变化/R/KEEP/no-op|initial/holding/switch/total|',
            '|---|---:|---:|---:|---:|---:|---|---|---|']
        chosen=[z for z in zs if not z['run'].startswith(('DS.base.','DS.alt.','T.base.','T.alt.'))]
        for z in chosen:
            m=z['metrics'];lines.append(f"|{z['run']}|{m['requests']}/{m['completed']}|{metric(m['task_e2e'],1000)}|{metric(m['task_penalized'],1000)}|{metric(m['p99'],1000,3)}/{metric(m['completed_p99'],1000,3)}|{m['reward_sum']:.5f}|{m['censored']}/{m['dropped']}/{m['terminal']}/{m['severe']}|{m['changes']}/{m['redeploy']}/{m['keep']}/{m['noop']}|{m['initial']:.5f}/{m['holding']:.5f}/{m['switch']:.5f}/{m['total']:.5f}|")
        lines+=['',f"全部逐点图与源统计位于 `{root}/figures/`、`{root}/compact/`，完整请求账本位于 `{root}/episodes/`。图不平滑、不删点、不裁负峰，回合重置断线。"]
        if root.name.startswith('seed'):
            if (root/'completion.json').exists():lines+=['',json_summary(c.read(root/'completion.json'))]
            tests={z['run']:z for z in zs if z['run'].startswith('test.')};res=[]
            for i in range(4):
                if f'test.{i}.last' in tests and f'test.{i}.2h' in tests:
                    a=c.acceptance(tests[f'test.{i}.last']['metrics'],tests[f'test.{i}.2h']['metrics']);res.append(a)
                    lines+=['',f"场景{i}最终last对同模型2h：{'通过' if a['passed'] else '未通过'}；完成时延变化{a['delay_pct']:.4f}%，total变化{a['total_pct']:.4f}%。"]
            outcomes[root.name]=res
            if len(res)==4:
                agg={label:c.summarize_evaluation([tests[f'test.{i}.{label}'] for i in range(4)]) for label in ('initial','last','2h','24h','keep')}
                c.write(root/'test_aggregate.json',agg);lines+=['',f"四场景按请求重新汇总：initial完成{agg['initial']['task_e2e']*1000:.4f}ms，last {agg['last']['task_e2e']*1000:.4f}ms，2h {agg['2h']['task_e2e']*1000:.4f}ms。各场景可靠性以表中结果为准。"]
                accepted=c.acceptance(agg['last'],agg['2h']);accepted['per_case_reliability']=all(a['checks']['reliability'] for a in res)
                accepted['passed']=accepted['passed'] and accepted['per_case_reliability']
                learned={k:agg['last'][k]<agg['initial'][k] for k in ('task_e2e','task_penalized')};learned['reward']=agg['last']['reward_sum']>agg['initial']['reward_sum']
                aggregate_results[root.name]=dict(acceptance=accepted,learning=learned)
                lines+=['',f"该种子总体任务验收：{'通过' if accepted['passed'] else '未通过'}；相对随机起点Reward是否改善：{learned['reward']}，完成/惩罚E2E是否下降：{learned['task_e2e']}/{learned['task_penalized']}。这与严格的长期收敛证明不同。"]
    finished=all((ROOT/f'seed{s}/completion.json').exists() for s in p['seeds'])
    c.write(ROOT/'outcome.json',dict(engineering=ready,research_complete=finished,per_seed=outcomes,aggregate_results=aggregate_results))
    lines+=['','## 部署保持与准备阶段失败记录','',
        '完整保持段与结束时右删失段分开计算，不能把命令次数当作矩阵变化次数，也不能把部署次数降幅当作资源费用降幅。total是原资源费用代理，不含D候选推理。每次判断仍生成一个候选。']
    for root in [ROOT/'references',*[ROOT/f'seed{s}' for s in p['seeds']]]:
        for f in sorted((root/'compact').glob('*.json')):
            z=c.read(f)
            if root.name!='references' and not z['run'].startswith('test.'):continue
            m=z['metrics'];h=m['holding_intervals']
            lines.append(f"- {root.name}/{z['run']}：完整段{h['complete_count']}，均值{metric(h['mean'],1,2)}h，中位数{metric(h['median'],1,2)}h，最长{h['maximum']}h，≥24h段{h['ge24']}；末尾右删失{h['right_censored_hours']}h。最差原Reward={m['worst_reward']:.6f}（p{m['worst_period']}），候选调用{m.get('candidate_calls','未单列')}，解码耗时{m.get('candidate_seconds',0):.3f}s。")
    lines+=['','第一版新用户ID超出原有signed64哈希接口，首个物理尝试报错：1GS尝试、0梯度；原协议、源码、初始模型和错误日志均保留。修正为32位计划键左移31位加注册顺序；修复前后初始化参数指纹完全相同，没有换种子。该失败不从预算删除。',
        '实际烟测和8条参考使用代码提交 `9314ea7df03cd785515a607dda2495e8bd3e938b`。报告/恢复保护完善后的零GS和2GS恢复验证另计。原smoke学习状态仅用于工程验证，正式两个种子重新随机初始化。',
        ('研究结果：两个种子正式执行已完成；学习和任务验收分别见逐种子表与outcome.json，不能用完成训练步数代替研究成功。' if finished else '研究结果：正式双种子训练尚未完整完成，当前不能宣布新系统学习、收敛或最终KEEP验收成功。未运行项明确保留。'),
        '旧模型增长场景曾出现严重负峰，说明历史模型的动态用户泛化并非自动成立；这不证明网络整体容量不足，也不能通过改负载隐藏。']
    recovery=ROOT/'recovery_check.json'
    if recovery.exists():lines+=['',f"最终恢复核验：{json_summary(c.read(recovery))}；详细指纹与账本保护结果见 `{recovery}`。"]
    repair=ROOT/'evaluation_repair/recovery.json'
    if repair.exists():
        a=c.read(repair)
        lines+=['','## 独立评价停止修复与续行','',
            '2026年12月3日，Seed13完整训练后，增长场景的始终KEEP对照在完成168步及8秒tail后触发了原控制器的性能停止。该对照的失败请求、严重负峰和终局积压全部保留。',
            '修订只将持续严重性能失效的停止条件限定于训练；固定评价与独立测试继续记录有限的失败结果，非有限数、物理错误和身份错误仍停止。未改变环境、Reward、学习算法、训练预算或测试场景。',
            f"零GS审计复算了完整请求账本和Reward，核对同流及模型身份。已完成的test.1.keep仅补交结果，新增物理步={a['additional_gs']}，新增梯度={a['additional_gradients']}；恢复前后完整学习状态相同。",
            '原协议及其科学身份保持不变，源码前后哈希和控制规则修订另存 evaluation_repair/revision.json。原停止回执、预算、尝试日志与检查点保存在本地 evaluation_repair/original/。',
            '原stopped.json是历史记录；当前执行状态以最新progress.json和completion_receipt.json为准。恢复不重新训练Seed13；先补齐其场景2、3，再由Seed17独立随机初始化执行原计划。',
            '一次性审计入口：`C:\\tool\\python\\python.exe scripts/exp112_run.py --phase repair-evaluation`；审计成功后续行：`C:\\tool\\python\\python.exe scripts/exp112_run.py --phase resume`。']
    lines+=['','## 当前结论与复现','',
        '只有两种子实际训练、固定评价和四场景测试完成后，才能判断学习改善、趋稳和用户规模泛化。单次烟测梯度变化仅证明链路接通。旧模型参考只检查新环境兼容及风险，不能代替新模型训练。即使完成全部步数，也不能预先宣布收敛。',
        '稳定、增长、下降、区域波动来自预登记计划；高负载失败不得通过限流、加算力或强制部署隐藏。不同请求规模仍可能主导T总惩罚梯度，需用实际分层指标判断。当前只为计划新增状态，不声称其充分表达所有未来业务。',
        '', '```powershell',r'C:\tool\python\python.exe scripts/exp112_run.py --phase prepare',r'C:\tool\python\python.exe scripts/exp112_run.py --phase smoke',r'C:\tool\python\python.exe scripts/exp112_run.py --phase train',r'C:\tool\python\python.exe scripts/exp112_run.py --phase pause',r'C:\tool\python\python.exe scripts/exp112_run.py --phase resume',r'C:\tool\python\python.exe scripts/exp112_run.py --phase report','```',
        '训练命令由用户在项目根目录主动执行。日志在 `runs/results/EXP112/logs/`，进度与ETA在 `progress.json`，失败在 `stopped.json`/工程日志，累计账本在 `physical_budget.json` 与 `attempts.jsonl`。模型不上传。']
    checkpoint_repair=ROOT/'checkpoint_repair/recovery.json'
    if checkpoint_repair.exists():
        q=c.read(checkpoint_repair)
        lines+=['','## Seed17检查点保存修复','',
            'Seed17第298个D/S回合已经完成8步物理执行及D/S更新。第一次pending检查点保存成功，增加用户/CPU统计后第二次替换文件遇到Windows WinError 5。未将此工程错误视为策略失败。',
            '零GS审计将已保存结果还原为增加统计前的JSON，其SHA256与pending绑定的原结果完全一致；模型指纹、更新计数、请求账本及Reward复算通过。直接提交已保存完整学习状态，不重复物理轨迹或梯度。',
            f"恢复新增GS={q['additional_gs']}，新增梯度={q['additional_gradients']}；完整优化器、target、Replay与RNG恢复核验={q['optimizer_target_replay_rng_roundtrip']}。Seed13完整结果保持不变。",
            'EXP112原子保存改用同目录唯一临时文件：仅序列化一次，对文件替换权限错误最多重试9次、等待总计12.75秒；持续失败仍停止，并保留原文件及新临时文件。不自动重跑环境或梯度。旧共享保存源码未修改。',
            '原停止、账本及恢复前last/pending本地归档于checkpoint_repair/original；源码身份修订与上一修订链式核验。具体执行证据见checkpoint_repair/revision.json、checks.json、recovery.json。']
    if (ROOT/'training_safety_revision/authorization.json').exists():
        lines+=['','## 经授权修改T训练停止窗口','',
            'Seed17第二个T训练回合在p67需求变化后出现真实严重失效。p67的贪心动作是REDEPLOY，探索动作却为KEEP；p68继续探索KEEP，p69贪心也选择KEEP。p67–69原Reward为−31.596、−86.872、−105.780，截止截尾36、156、223；终窗积压92、198、298。',
            '零GS审计确认D/S冻结、Replay版本、物理快照及信用总量有效。最后更新在p64；失败信用虽已入Replay，但尚无一次梯度抽到它们。原连续3步规则在下一次p72学习前停止，不能据此断言继续学习一定恢复。',
            '用户明确授权将T连续训练的持续性能停止窗口改为16个已结算步，以容纳原8步更新节奏。严重Reward阈值、截尾阈值和积压增长条件不变，非有限数和物理/身份错误仍立即停止；D/S短回合停止规则不变。未改奖励、网络、探索、动作或梯度预算。',
            '从第71步完整物理状态续行，不清队列、不重跑前70步、不补造未来信用。原3步失败、旧协议及快照保留。本次是明确登记的停止协议修订，并非证明算法性能修复；最终1%及可靠性/费用验收仍严格不变。']
    f=ROOT/'sessions.jsonl'
    if f.exists():
        import json
        sessions=[json.loads(x) for x in f.read_text(encoding='utf8').splitlines() if x.strip()]
        lines+=['',f"已登记运行活动墙钟合计：{sum(x['seconds'] for x in sessions):.3f}秒（每次kind分列在sessions.jsonl，不包含未登记人工开发时段）。"]
    smoke=ROOT/'smoke/result.json'
    if smoke.exists():
        z=c.read(smoke);rate=(z['DS_seconds']/8*10752+z['T_seconds']/72*13440)/24192
        lines+=['',f"烟测估算正式24192GS约{rate*24192/3600:.2f}小时，初步范围{rate*24192*.8/3600:.2f}—{rate*24192*1.8/3600:.2f}小时；随机模型积压可能延长，正式启动后按实测修订北京时间ETA。"]
    receipt=ROOT/'backup_receipt.json'
    if receipt.exists():lines+=['',f"最近归档回执：`{receipt}`；提交 `{c.read(receipt).get('commit','未成功')}`。"]
    (DOC/'AI_RESEARCH_REVIEW.md').write_text('\n'.join(lines)+'\n',encoding='utf8')

def json_summary(z):
    # Short factual receipt, never substitutes raw dictionaries for research explanation.
    keys=('complete','passed','physical_gs','additional_gs','wall_seconds','counts','exited_users_pending_requests','those_finished_later','models_optimizer_replay_rng_roundtrip','full_physics_fingerprint_roundtrip','next_batch_exact')
    return '；'.join(f'{k}={z[k]}' for k in keys if k in z)

def backup(p,publish=True):
    sources=['edge_d/user_lifecycle.py','edge_joint/lifecycle_learning.py','edge_joint/lifecycle_recovery.py','edge_joint/adaptive_training.py','scripts/exp088_run.py','scripts/exp106_physics.py','configs/exp112_lifecycle.json',*[f'scripts/exp112_{s}.py' for s in ('engine','checks','run','report','figures','resume_check','eval_repair','checkpoint_io','checkpoint_repair','training_safety','training_resume','training_stop_audit')]]
    files=[Path(f) for f in sources]+[DOC/n for n in ('AI_RESEARCH_REVIEW.md','PROTOCOL.md','ENGINEERING_AUDIT.md')]
    # Closed whitelist rooted at EXP112, not a recursive repository/file-size collector.
    names=('protocol.json','zero_checks.json','physical_budget.json','physical_checks.json','preparation.json','reference_complete.json',
        'outcome.json','sessions.jsonl','uid_repair_audit.json','recovery_check.json','completion_receipt.json','formal_started.json',
        'startup_eta.json','progress.json','stopped.json','worker_progress.json','engineering.log','engineering.v2.log','source_identity.json',
        'reference_recalculation.json','gradient_attempts.jsonl','attempts.jsonl')
    files.extend(ROOT/n for n in names if (ROOT/n).exists())
    for name in ('revision.json','recovery.json','checks.json','launch.json','original/stopped.json',
                 'original/completion_receipt.json','original/supervisor_error.json','original/progress.json'):
        f=ROOT/'evaluation_repair'/name
        if f.exists():files.append(f)
    if (DOC/'EVALUATION_REPAIR.md').exists():files.append(DOC/'EVALUATION_REPAIR.md')
    for name in ('revision.json','recovery.json','checks.json','launch.json','io_events.jsonl',
                 'verified_before_commit.json','original/stopped.json','original/completion_receipt.json','original/supervisor_error.json'):
        f=ROOT/'checkpoint_repair'/name
        if f.exists():files.append(f)
    if (DOC/'CHECKPOINT_REPAIR.md').exists():files.append(DOC/'CHECKPOINT_REPAIR.md')
    for name in ('revision.json','authorization.json','checks.json','launch.json','original/stopped.json','original/completion_receipt.json'):
        f=ROOT/'training_safety_revision'/name
        if f.exists():files.append(f)
    if (ROOT/'training_stop_audit/audit.json').exists():files.append(ROOT/'training_stop_audit/audit.json')
    if (DOC/'TRAINING_SAFETY_REVISION.md').exists():files.append(DOC/'TRAINING_SAFETY_REVISION.md')
    roots=[ROOT/n for n in ('smoke','physical_checks','references','seed20261113','seed20261117')]
    for folder in roots:
        for pattern in ('compact/*.json','figures/*.png','updates/*.jsonl'):
            files.extend(folder.glob(pattern))
        for name in ('result.json','initialization.json','completion.json','DS_admission.json','sealed_scales.json','DS_versions.json','test_aggregate.json','risk.jsonl'):
            if (folder/name).exists():files.append(folder/name)
    files.extend(ROOT/'preparation_revisions'/v/'protocol.json' for v in ('001','002','003'))
    manifest={}
    for folder in roots+[ROOT/'smoke.failed.001',ROOT/'recovery_check']:
        for sub in ('models','episodes','states','prefix'):
            for f in (folder/sub).glob('*'):
                if f.is_file():manifest[str(f)]=dict(bytes=f.stat().st_size,sha256=c.sha(f))
    for f in (ROOT/'plans/v2').glob('*.json'):manifest[str(f)]=dict(bytes=f.stat().st_size,sha256=c.sha(f))
    c.write(ROOT/'local_manifest.json',manifest);files.append(ROOT/'local_manifest.json')
    files=sorted(set(files));assert all(f.exists() and f.stat().st_size<30_000_000 for f in files)
    assert not any(f.suffix in ('.pt','.pkl') or any(k in f.parts for k in ('models','states','episodes','plans','prefix')) for f in files)
    c.write(ROOT/'publication_manifest.json',[dict(path=f.as_posix(),bytes=f.stat().st_size,sha256=c.sha(f)) for f in files])
    files.append(ROOT/'publication_manifest.json')
    if not publish:return files
    def git(*args):return subprocess.check_output(['git',*args],text=True,encoding='utf8',stderr=subprocess.STDOUT).strip()
    try:
        assert git('branch','--show-current')==p['branch']
        assert not git('diff','--cached','--name-only'),'Preserve pre-staged work'
        for i in range(0,len(files),70):git('add','-f','--',*[str(f) for f in files[i:i+70]])
        if git('diff','--cached','--name-only'):git('commit','-m','EXP112 dynamic users, plan observations and staged training preparation')
        sha=git('rev-parse','HEAD');git('push','-u','origin',p['branch'])
        remote=git('ls-remote','origin','refs/heads/'+p['branch']).split()[0];assert remote==sha
        c.write(ROOT/'backup_receipt.json',dict(commit=sha,remote=remote,pushed=True,at=c.now().isoformat()))
    except Exception as ex:
        c.write(ROOT/'backup_receipt.json',dict(pushed=False,error=str(ex),at=c.now().isoformat()));raise
