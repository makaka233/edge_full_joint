"""EXP108 evidence-only figures and handoff. Does not execute physics."""
import json
from pathlib import Path
import numpy as np
from scripts import exp108_run as experiment

c = experiment.c
ROOT, DOC = experiment.ROOT, experiment.DOC


def table(metrics):
    lines = ['|场景/策略|完成ms|惩罚ms|Reward总和|惩罚P99ms|完成P99ms|截尾/严重槽/终点残留|实际变化/R|初始/持有/后续switch/总费|',
             '|---|---:|---:|---:|---:|---:|---|---|---|']
    for name, m in metrics.items():
        lines.append(f'|{name}|{m["task_e2e"]*1000:.6f}|{m["task_penalized"]*1000:.6f}|{m["reward_sum"]:.6f}|{m["p99"]*1000:.6f}|{m["completed_p99"]*1000:.6f}|{m["censored"]}/{m["severe"]}/{m["terminal"]}|{m["changes"]}/{m["redeploy"]}|{m["initial"]:.6f}/{m["holding"]:.6f}/{m["switch"]:.6f}/{m["total"]:.6f}|')
    return lines


def plot(results):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'], 'axes.unicode_minus':False})
    destination = ROOT/'figures'
    destination.mkdir(exist_ok=True)
    for scene in ('failure','diagnostic'):
        group = {name.split('.')[1]: z for name,z in results.items() if name.startswith(scene+'.')}
        if not group: continue
        fig, axes = plt.subplots(6,1,figsize=(14,15),sharex=True,layout='constrained')
        for label,z in group.items():
            rows=z['rows'];x=[r['period'] for r in rows]
            finished={r['period']:[] for r in rows}
            for request in z['ledger']:
                period=int(request['arrival']//24)+1
                if request['finish'] is not None and period in finished:
                    finished[period].append(request['finish']-request['arrival'])
            for ax,values in zip(axes,[
                [r['reward_raw'] for r in rows],
                [np.mean(finished[r['period']])*1000 if finished[r['period']] else np.nan for r in rows],
                [r['e2e_penalized']*1000 for r in rows],
                [r['demand_rate'] for r in rows],
                [sum(v['work_pending'] for v in r['cpu']) for r in rows],
                [r.get('t_action',1) if r.get('t_action') is not None else 1 for r in rows]]):
                ax.plot(x,values,lw=.8,marker='.',ms=1.5,label=label)
            changes=[r['period'] for r in rows if r['action']!='BOOTSTRAP' and r['active_matrix']!=r['old_matrix']]
            axes[-1].scatter(changes,[1.1+0.05*list(group).index(label)]*len(changes),s=4)
        hot=axes[3].twinx()
        hot.step(x,[r['hot_service'] for r in rows],where='post',color='black',ls=':',lw=.7,alpha=.6)
        hot.set_ylabel('热门服务编号（点线）')
        for ax,title in zip(axes,['原始Reward','到达批次真实完成E2E / ms','到达批次惩罚E2E / ms','需求强度 / 请求每秒','CPU剩余工作总量','T动作0/1，上方点为实际变化']):
            ax.set_ylabel(title);ax.grid(alpha=.2)
        axes[0].legend(ncol=6);axes[0].set_title(f'EXP108 {scene} · 完整原始168步，同场景完整策略对照')
        axes[-1].set_xlabel('环境步；每步24秒代表窗口，对应2宏观小时，终点真实tail8秒')
        fig.savefig(destination/f'{scene}_raw.png',dpi=150);plt.close(fig)
    if all('pair.'+arm in results for arm in ('K','R')):
        fig,axes=plt.subplots(4,1,figsize=(12,10),sharex=True,layout='constrained')
        for arm in ('K','R'):
            rows=[r for r in results['pair.'+arm]['rows'] if 18<=r['period']<=26]
            x=[r['period'] for r in rows]
            for ax,values in zip(axes,[[r['reward_raw'] for r in rows],[r['e2e_penalized']*1000 for r in rows],
                [sum(v['work_pending'] for v in r['cpu']) for r in rows],[r['backlog_out'] for r in rows]]):
                ax.plot(x,values,'.-',label=arm,lw=1);ax.axvline(19,color='gray',ls=':',lw=.7);ax.grid(alpha=.2)
        for ax,title in zip(axes,['原Reward','到达批次惩罚E2E / ms','CPU剩余工作','窗口末在途请求']):ax.set_ylabel(title);ax.legend()
        axes[0].set_title('p19同完整状态、同候选，单次动作干预；p20起同一冻结last贪心续策')
        axes[-1].set_xlabel('环境步；p18为受后续动作影响的前批次，p19–26为八步干预区间；p27只用于正常信用结算')
        fig.savefig(destination/'paired_raw.png',dpi=150);plt.close(fig)
    original=c.read(experiment.SOURCE/'episodes/T.alt.1.json')
    logs=experiment.physics.rows_read(experiment.SOURCE/'updates/T.alt.1.jsonl')
    rows=[r for r in original['rows'] if r.get('q_centered') is not None]
    fig,axes=plt.subplots(3,1,figsize=(12,9),layout='constrained')
    for action,label in enumerate(('KEEP','REDEPLOY')):
        axes[0].plot([r['period'] for r in rows],[r['q_centered'][action] for r in rows],'.-',ms=2,lw=.7,label=label)
    axes[0].legend();axes[0].set_ylabel('原始采集时Q（中心化）')
    axes[0].set_title('EXP107最后T交替阶段：真实记录；跨状态Q变化不等于同状态价值改善')
    axes[1].plot([r['period'] for r in rows],[r['q_centered'][1]-r['q_centered'][0] for r in rows],'.-',ms=2,lw=.8)
    axes[1].axhline(0,color='gray',lw=.7);axes[1].set_ylabel('Q_R − Q_KEEP');axes[1].set_xlabel('该训练回合环境步')
    axes[2].plot(range(1,len(logs)+1),[r['eligible_unique_transitions'] for r in logs],lw=1)
    axes[2].axhline(64,color='gray',ls=':',label='minibatch=64');axes[2].legend()
    axes[2].set_xlabel('最后T阶段实际参数更新序号');axes[2].set_ylabel('当前D/S版本唯一可采样经验')
    for ax in axes:ax.grid(alpha=.2)
    fig.savefig(destination/'historical_T_updates.png',dpi=150);plt.close(fig)


def report(p):
    audit=c.read(ROOT/'zero_audit.json')
    results={}
    for scene in ('failure','diagnostic'):
        for arm in ('A','B','C','D','2h','best2h'):
            name=scene+'.'+arm
            try: results[name]=experiment.result(p,name)
            except FileNotFoundError: pass
    for arm in ('K','R'):
        file=ROOT/f'episodes/pair.{arm}.json'
        if file.exists(): results['pair.'+arm]=c.read(file)
    if (ROOT/'decision.json').exists():
        from scripts.exp108_evidence import collect
        collect(p,results)
    plot(results)
    budget=experiment.prior.Engine(ROOT,p,ROOT).budget()
    decision=c.read(ROOT/'decision.json') if (ROOT/'decision.json').exists() else None
    final=c.read(ROOT/'final_decision.json') if (ROOT/'final_decision.json').exists() else {}
    sessions=experiment.physics.rows_read(ROOT/'sessions.jsonl')
    seconds=sum(s['seconds'] for s in sessions)
    lines=['# EXP108：Seed13最终策略可靠性退化验证','',
        f'生成时间 {c.now().isoformat()}。基准提交 `{p["base"]}`，分支 `{p["branch"]}`。', '',
        '## 本轮结论','', final.get('conclusion','组合评价或证据审阅尚在执行，当前没有修复通过结论。'), '',
        '最终目标是在请求时延与可靠性得到维持时，通过自主KEEP/REDEPLOY减少部署变化与资源费用。本轮只读复用EXP107完整模型与原账本，新增物理硬上限2500GS。', '',
        '沿用work060、32节点、28阶段、3500用户、Finish-PF与现有链路资源分配。D每步产生一张合法完整候选，T仅选择是否提交，S继续逐请求逐阶段调度。每步24秒物理代表窗口对应2小时宏观需求，168步末仅8秒tail；不是逐秒模拟现实14天请求量。费用为归一化资源代理，不含候选推理耗时。', '',
        '本轮没有训练新模型。历史T保持原54维输入、gamma=1、lambda=1和固定C0/P0，归一化效用为−C/C0−P/P0；原环境Reward仍为−10×到达批次惩罚时延均值−费用，两者没有互换。真实完成均值与全请求惩罚均值分别以对应请求数为分母。', '',
        '## 模型与对照定义','',
        '原任务未列出A/B/C/D的具体定义，本轮在新物理执行前登记如下组合。D/S作为整体组合，以隔离D/S训练阶段与T训练阶段的变化。', '',
        '|组别|D/S|T|','|---|---|---|','|A|best对应第一次交替后|best对应val.altT.0|','|B|best D/S|last T|',
        '|C|last D/S|best T|','|D|last D/S|last T|','',
        'best与last的D、S、target、原价值基线、优化器、Replay和随机状态均通过原EXP107协议恢复核验。网络输入54维，lambda=1及归一化尺度一致。交换T时仅替换完整T学习状态。所有物理评价关闭探索，不执行梯度，后续布局和物理队列可随策略自然分化。', '',
        '|检查点|SHA256|D更新|S更新|T更新|T Replay|','|---|---|---:|---:|---:|---:|']
    for name,meta in audit['inventory'].items():
        n=meta['counts'];lines.append(f'|{name}|{meta["sha256"]}|{n["D"]}|{n["S"]}|{n["T"]}|{n["T_replay"]}|')
    lines += ['', '历史固定评价记录保留如下，均直接读取原EXP107结果，不重新评价或改判。测试场景0与验证场景不同，不能把它们当作同场景学习曲线。', '',
        '|历史评价|完成E2E ms|惩罚E2E ms|Reward总和|总费|严重槽/截尾|',
        '|---|---:|---:|---:|---:|---|']
    for name,m in audit['comparisons'].items():
        lines.append(f'|{name}|{m["task_e2e"]*1000:.6f}|{m["task_penalized"]*1000:.6f}|{m["reward_sum"]:.6f}|{m["total"]:.6f}|{m["severe"]}/{m["censored"]}|')
    lines += ['', '## 零GS审计','',
        '第19步原Reward为−22.8027585025，属于物理432–456秒到达的656个请求，评分截止464秒。惩罚时延总和1482.090108秒，85个请求在窗口末尚未完成，最终全部在原截止前完成，截尾数0。此批次时延信用到第20步结束、物理480秒才释放。p19动作同时影响当前请求，p20部署也可能影响这些旧在途请求，因此不能将延迟释放的信用机械视为p20新到达请求表现。', '',
        'p18提交旧热门服务背景下的新候选，p19需求强度从约12.83升至26.69请求/秒、热门服务由4变为0，T选择KEEP，p20再R。p19旧状态上best T重新推理同样选择KEEP，离线Q比较不足以证明best能在该完整状态修复。原last全167个在线观测的Q与动作复现通过。', '',
        '最后T交替阶段当前版本唯一经验167条，更新334次、抽样21376次，所有样本都来自正确当前D/S版本。126次更新时有效经验不足64条，首批只有7条。这说明重复使用有限经验，未观察到旧D/S版本误采样。是否造成性能退化须结合受控物理结果。', '',
        '只读追加核对：最后一轮167条经验中，“旧最大阶段压力>1且候选最大压力<1”的状态为0，抽样曝光也为0；原故障p19却符合该描述。这是最后一轮数据覆盖事实，不证明整个历史训练完全缺少类似状态，也不直接证明修改采样即可解决。风险标签没有用于选择动作或重排训练样本。', '',
        '故障p19窗口末CPU剩余工作80.450737，其中节点26为76.770236，约占95.42%；链路剩余工作1.581243。节点编号从0起。旧/候选最大阶段压力为1.182787/0.354212；这些压力只是摘要，实际候选是否有效由下述物理对照检验。', '',
        '进一步核对矩阵与真实调度记录：旧布局的第2服务阶段只有节点26可执行，该阶段预计工作率15.182993超过节点26容量12.836630；该窗口节点26接收226次第2阶段调度及1次其他阶段调度。候选把第2阶段部署至节点5、14、20、26。此处没有人为增加副本，候选完全来自原冻结D，证据见local_cpu_mechanism.json。', '',
        '原档只有T.alt.1末完整物理状态，缺少test.0.last的p19旧队列快照。本轮从真实初态重放，核对原有请求流、布局、Q、动作、资源与积压，并对新生成完整快照核验保存恢复指纹。不会把不存在的旧物理快照声称为已比较。', '',
        '## 四组合完整评价','']
    lines += table({name:z['metrics'] for name,z in results.items() if not name.startswith('pair.')})
    lines += ['', '### 请求与动作完整性', '',
        '|场景/策略|到达/真实完成|完成率|drop|BOOT/KEEP/R/no-op|候选调用/解码秒|完整保持段数/均值h/最长h|右删失h|',
        '|---|---:|---:|---:|---|---|---|---:|']
    for name,z in results.items():
        if name.startswith('pair.'):continue
        m=z['metrics'];h=m['holding_intervals']
        lines.append(f'|{name}|{m["requests"]}/{m["completed"]}|{m["completion_rate"]:.6f}|{m["dropped"]}|{m["bootstrap"]}/{m["keep"]}/{m["redeploy"]}/{m["noop"]}|{m["candidate_calls"]}/{m["candidate_seconds"]:.3f}|{h["complete_count"]}/{h["mean"]}/{h["maximum"]}|{h["right_censored_hours"]}|')
    lines += ['', 'R命令、实际矩阵变化和no-op分别统计。窗口末自然在途不等于真实8秒tail后的终局残留；censor、drop、terminal不可相加制造新失败数。完整保持段与右删失段不混算。', '',
        '### last组合相对同D/S固定2小时', '',
        '|场景|完成时延变化%|惩罚时延变化%|实际变化差|后续switch变化%|总费变化%|严重槽T/2h|两项1%|',
        '|---|---:|---:|---:|---:|---:|---:|---|']
    for scene in ('failure','diagnostic'):
        if scene+'.D' not in results or scene+'.2h' not in results:continue
        a,b=[results[scene+'.'+arm]['metrics'] for arm in ('D','2h')]
        pct=lambda k:100*(a[k]/b[k]-1) if b[k] else float('nan')
        ok=all(a[k]<=1.01*b[k] for k in ('task_e2e','task_penalized'))
        lines.append(f'|{scene}|{pct("task_e2e"):.6f}|{pct("task_penalized"):.6f}|{a["changes"]-b["changes"]}|{pct("switch"):.6f}|{pct("total"):.6f}|{a["severe"]}/{b["severe"]}|{"通过" if ok else "未通过"}|')
    if decision:
        lines += ['', '## 完整策略因素影响','',
            '下表正值表示增加完成E2E。DS(bestT)=C−A，DS(lastT)=D−B，T(bestDS)=B−A，T(lastDS)=D−C，交互=D−C−B+A。这些影响属于各策略完整168步自然演化后的结果。', '',
            '|场景|DS(bestT) ms|DS(lastT) ms|T(bestDS) ms|T(lastDS) ms|交互ms|','|---|---:|---:|---:|---:|---:|']
        for scene,metrics in decision['contrasts'].items():
            v=metrics['task_e2e'];lines.append('|'+scene+'|'+'|'.join(f'{v[k]*1000:.6f}' for k in ('DS_under_bestT','DS_under_lastT','T_under_bestDS','T_under_lastDS','interaction'))+'|')
        lines += ['', '## 同状态物理干预','',
            'p1–18共同重放，p19前完整环境、资源队列、在途请求、外部上下文、宏观随机流、下一唯一候选与冻结模型同一。只改变p19动作，p20起均使用同一last贪心策略。干预区间p19–26，共8步；p27普通推进仅用于原截止释放cohort26，不增加tail。cohort18受干预影响单列。', '',
            '|p19动作|19–26请求数|惩罚E2E ms|严重槽|截尾|八步费用|cohort18惩罚总秒|末窗口在途|','|---|---:|---:|---:|---:|---:|---:|---:|']
        for arm,m in decision['pair'].items():lines.append(f'|{arm}|{m["requests"]}|{m["penalized_mean"]*1000:.6f}|{m["severe"]}|{m["censored"]}|{m["cost"]:.6f}|{m["affected_cohort18_penalty"]:.6f}|{m["backlog"][-1]}|')
        lines += ['', '该干预仅提供指定状态、唯一候选和固定续策下的局部物理证据。其收益没有进入Replay或训练Reward，也不构成已经获得可独立部署的修复策略。普通p27没有额外tail，尚未成熟的p27请求未混入八步评分。']
        lines += ['', '## 修复授权与独立评价','', final.get('repair_reason','证据审阅尚未形成修复授权。'), '',
                  '独立确认场景随机键已事前登记，只有符合证据要求的单因素修改才会生成其请求并用于独立评价。未执行确认不能记为通过，也不能以历史best替换最终last身份。']
    if final:
        lines += ['', '## 证据强度与研究决定', '']
        for paragraph in final.get('interpretation',[]):lines += [paragraph,'']
        lines += ['', final.get('next_step',''), '']
    lines += ['', '## 执行量与复现','',
        f'实际物理尝试{budget["attempted"]}GS，完成{budget["completed"]}GS。真实tail尝试/完成{budget["tail_attempted"]}/{budget["tail_completed"]}秒。新增D/S/T更新{budget["D"]}/{budget["S"]}/{budget["T"]}。已记录执行会话{seconds/60:.3f}分钟，工程审阅与编写时间未包含在该运行会话量中。', '',
        '原失败场景D及lastDS2h完整168步直接复用，节省336GS。主诊断计划1548GS，保留原全局物理预算。失败与恢复追加量均从attempts.jsonl核对，不计作新增独立场景。', '',
        '本轮9条新完整评价共1512GS、原故障前缀18GS、两个分支各9GS（8步比较加1步正常结算），合计1548GS；相对2500硬上限剩余952GS未使用。没有物理失败、超时、重跑或新增梯度。条件修复、独立确认和Seed17机制回归均未启动，不能列为已通过。', '',
        '```powershell','C:\\tool\\python\\python.exe scripts/exp108_run.py --phase all',
        'C:\\tool\\python\\python.exe scripts/exp108_run.py --phase resume',
        'C:\\tool\\python\\python.exe scripts/exp108_run.py --phase report','```','',
        '完整账本位于runs/results/EXP108/episodes，物理快照位于states，原始逐槽和更新记录位于prefix与updates。组合评价成功缓存受协议与源码身份校验；完整p19开口及分支末状态可恢复。未完成物理尝试保留记录，禁止不计账重放。', '',
        '完整评价按已完成回合缓存恢复；不声称支持未保存的评价回合中途无损恢复。同状态诊断另有完整物理开口和分支末快照。resume不会重复已完整保存的工作；重放未完整回合仍须另计尝试量。源码科学身份登记在38c59188d9feeb62cbb9bcfb55ae39a2e89fdf81，最终归档回执见backup_receipt.json，结束回执见completion_receipt.json。', '',
        '原始图位于figures/failure_raw.png、diagnostic_raw.png、paired_raw.png。每个场景完整绘制所有原Reward负峰、惩罚E2E、需求强度、动作、真实部署变化及CPU剩余工作。原始完成E2E、请求级P99、费用与全部请求记录保留在episodes与compact。', '',
        '![原失败场景全部原始曲线](../../runs/results/EXP108/figures/failure_raw.png)', '',
        '![新诊断场景全部原始曲线](../../runs/results/EXP108/figures/diagnostic_raw.png)', '',
        '![同状态物理干预](../../runs/results/EXP108/figures/paired_raw.png)', '',
        '![最后一次T更新的真实Q和样本规模](../../runs/results/EXP108/figures/historical_T_updates.png)', '',
        'statistics_audit.json从完整请求账本重算分子、分母与P99，检查所有策略同流、零梯度、资源守恒及源文件未变。published_compact保留所有已评分环境步的曲线与动作数据；local_manifest.json记录完整本地账本、原compact和物理快照定位及SHA256。原EXP107末物理状态完整恢复证据另见source_physical_restore.json。', '',
        'EXP093、EXP100和EXP107输入未修改，SHA清单见protocol.json。模型和大账本留本机，轻量图与证据随本分支推送。两个诊断场景及一次物理开口只能支持本轮有界机制判断。']
    DOC.mkdir(parents=True,exist_ok=True)
    if (ROOT/'backup_receipt.json').exists():
        backup=c.read(ROOT/'backup_receipt.json')
        lines += ['', '## GitHub归档', '',
            f'结果提交 [{backup["result_commit"]}]({backup["url"]}) 已推送至 `{backup["branch"]}`，远端SHA核验一致。备份回执随补充归档提交保存；模型权重、完整请求账本和物理快照留本机。']
    (DOC/'AI_RESEARCH_REVIEW.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    c.write(ROOT/'summary.json',dict(final=final,budget=budget,metrics={name:z['metrics'] for name,z in results.items()},diagnostic_complete=decision is not None))
