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
        fig, axes = plt.subplots(5,1,figsize=(14,13),sharex=True,layout='constrained')
        for label,z in group.items():
            rows=z['rows'];x=[r['period'] for r in rows]
            for ax,values in zip(axes,[
                [r['reward_raw'] for r in rows],
                [r['e2e_penalized']*1000 for r in rows],
                [r['demand_rate'] for r in rows],
                [sum(v['work_pending'] for v in r['cpu']) for r in rows],
                [r.get('t_action',1) if r.get('t_action') is not None else 1 for r in rows]]):
                ax.plot(x,values,lw=.8,marker='.',ms=1.5,label=label)
            changes=[r['period'] for r in rows if r['action']!='BOOTSTRAP' and r['active_matrix']!=r['old_matrix']]
            axes[-1].scatter(changes,[1.1+0.05*list(group).index(label)]*len(changes),s=4)
        for ax,title in zip(axes,['原始Reward','到达批次惩罚E2E / ms','需求强度 / 请求每秒','CPU剩余工作总量','T动作0/1，上方点为实际变化']):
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
        '## 模型与对照定义','',
        '原任务未列出A/B/C/D的具体定义，本轮在新物理执行前登记如下组合。D/S作为整体组合，以隔离D/S训练阶段与T训练阶段的变化。', '',
        '|组别|D/S|T|','|---|---|---|','|A|best对应第一次交替后|best对应val.altT.0|','|B|best D/S|last T|',
        '|C|last D/S|best T|','|D|last D/S|last T|','',
        'best与last的D、S、target、原价值基线、优化器、Replay和随机状态均通过原EXP107协议恢复核验。网络输入54维，lambda=1及归一化尺度一致。交换T时仅替换完整T学习状态。所有物理评价关闭探索，不执行梯度，后续布局和物理队列可随策略自然分化。', '',
        '|检查点|SHA256|D更新|S更新|T更新|T Replay|','|---|---|---:|---:|---:|---:|']
    for name,meta in audit['inventory'].items():
        n=meta['counts'];lines.append(f'|{name}|{meta["sha256"]}|{n["D"]}|{n["S"]}|{n["T"]}|{n["T_replay"]}|')
    lines += ['', '## 零GS审计','',
        '第19步原Reward为−22.8027585025，属于物理432–456秒到达的656个请求，评分截止464秒。惩罚时延总和1482.090108秒，85个请求在窗口末尚未完成，最终全部在原截止前完成，截尾数0。此批次时延信用到第20步结束、物理480秒才释放。p19动作同时影响当前请求，p20部署也可能影响这些旧在途请求，因此不能将延迟释放的信用机械视为p20新到达请求表现。', '',
        'p18提交旧热门服务背景下的新候选，p19需求强度从约12.83升至26.69请求/秒、热门服务由4变为0，T选择KEEP，p20再R。p19旧状态上best T重新推理同样选择KEEP，离线Q比较不足以证明best能在该完整状态修复。原last全167个在线观测的Q与动作复现通过。', '',
        '最后T交替阶段当前版本唯一经验167条，更新334次、抽样21376次，所有样本都来自正确当前D/S版本。126次更新时有效经验不足64条，首批只有7条。这说明重复使用有限经验，未观察到旧D/S版本误采样。是否造成性能退化须结合受控物理结果。', '',
        '原档只有T.alt.1末完整物理状态，缺少test.0.last的p19旧队列快照。本轮从真实初态重放，核对原有请求流、布局、Q、动作、资源与积压，并对新生成完整快照核验保存恢复指纹。不会把不存在的旧物理快照声称为已比较。', '',
        '## 四组合完整评价','']
    lines += table({name:z['metrics'] for name,z in results.items() if not name.startswith('pair.')})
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
        lines += ['', '## 修复授权与独立评价','', final.get('repair_reason','证据审阅尚未形成修复授权。'), '',
                  '独立确认场景随机键已事前登记，只有符合证据要求的单因素修改才会生成其请求并用于独立评价。未执行确认不能记为通过，也不能以历史best替换最终last身份。']
    lines += ['', '## 执行量与复现','',
        f'实际物理尝试{budget["attempted"]}GS，完成{budget["completed"]}GS。真实tail尝试/完成{budget["tail_attempted"]}/{budget["tail_completed"]}秒。新增D/S/T更新{budget["D"]}/{budget["S"]}/{budget["T"]}。已记录执行会话{seconds/60:.3f}分钟，工程审阅与编写时间未包含在该运行会话量中。', '',
        '原失败场景D及lastDS2h完整168步直接复用，节省336GS。主诊断计划1548GS，保留原全局物理预算。失败与恢复追加量均从attempts.jsonl核对，不计作新增独立场景。', '',
        '```powershell','C:\\tool\\python\\python.exe scripts/exp108_run.py --phase all',
        'C:\\tool\\python\\python.exe scripts/exp108_run.py --phase resume',
        'C:\\tool\\python\\python.exe scripts/exp108_run.py --phase report','```','',
        '完整账本位于runs/results/EXP108/episodes，物理快照位于states，原始逐槽和更新记录位于prefix与updates。组合评价成功缓存受协议与源码身份校验；完整p19开口及分支末状态可恢复。未完成物理尝试保留记录，禁止不计账重放。', '',
        '原始图位于figures/failure_raw.png、diagnostic_raw.png、paired_raw.png。每个场景完整绘制所有原Reward负峰、惩罚E2E、需求强度、动作、真实部署变化及CPU剩余工作。原始完成E2E、请求级P99、费用与全部请求记录保留在episodes与compact。', '',
        'EXP093、EXP100和EXP107输入未修改，SHA清单见protocol.json。模型和大账本留本机，轻量图与证据随本分支推送。两个诊断场景及一次物理开口只能支持本轮有界机制判断。']
    DOC.mkdir(parents=True,exist_ok=True)
    (DOC/'AI_RESEARCH_REVIEW.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    c.write(ROOT/'summary.json',dict(final=final,budget=budget,metrics={name:z['metrics'] for name,z in results.items()},diagnostic_complete=decision is not None))
