"""Read-only EXP102 reporting; raw data always retained."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path('runs/results/EXP102');DOC=Path('research/EXP102')
def read(f):return json.loads(Path(f).read_text(encoding='utf-8-sig'))
def generate(p):
    from scripts.exp093_run import write
    plots=ROOT/'figures';plots.mkdir(parents=True,exist_ok=True);DOC.mkdir(parents=True,exist_ok=True)
    records=[read(f) for f in sorted((ROOT/'compact').glob('*.json'))]
    train=[z for z in records if z['train']];ev=[z for z in records if not z['train']]
    status=read(ROOT/'progress.json') if (ROOT/'progress.json').exists() else dict(status='registered')
    budget=read(ROOT/'physical_budget.json') if (ROOT/'physical_budget.json').exists() else {}
    decision=read(ROOT/'final_decision.json') if (ROOT/'final_decision.json').exists() else read(ROOT/'extension_decision.json') if (ROOT/'extension_decision.json').exists() else None
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False})
    def save(fig,name):fig.tight_layout();fig.savefig(plots/name,dpi=150);plt.close(fig)
    if train:
        fig,axes=plt.subplots(3,2,figsize=(14,10))
        for ai,arm in enumerate('ABC'):
            zz=sorted([z for z in train if z['run'].split('.')[2]==arm],key=lambda z:int(z['run'].split('.')[1]))
            rows=[row for z in zz for row in z['rows']];x=[r['actual_global_step']-p['initial_counts']['steps'] for r in rows]
            axes[ai,0].plot(x,[r['reward_raw'] for r in rows],lw=.7);axes[ai,1].plot(x,[r['e2e_penalized']*1000 for r in rows],lw=.7)
            for a in axes[ai]:a.set_title(arm+'组逐环境步原始数据');a.set_xlabel('新增训练环境步');a.grid(alpha=.2)
            axes[ai,0].set_ylabel('原始Reward');axes[ai,1].set_ylabel('到达批次惩罚均值 / ms')
        fig.suptitle('真实训练轨迹，不平滑；每步24秒代表窗口，回合168步');save(fig,'training_raw.png')
    if ev:
        fig,axes=plt.subplots(2,2,figsize=(13,9))
        for arm,policy in [('A','2h'),('B','2h'),('B','T'),('C','2h'),('C','T')]:
            init=[z for z in ev if z['run']==f'eval.0.initial.{policy}']
            zz=init+sorted([z for z in ev if z['run'].split('.')[2:]==[arm,policy]],key=lambda z:int(z['run'].split('.')[1]))
            for a,k,unit in zip(axes.flat,['reward','task_e2e','task_penalized','total'],[1,1000,1000,1]):
                a.plot([int(z['run'].split('.')[1])*168 for z in zz],[unit*z['metrics'][k] for z in zz],'o-',label=arm+' '+policy)
        for a,title in zip(axes.flat,['原始Reward / 步','请求加权真实完成E2E / ms','请求加权惩罚E2E / ms','总资源费用']):
            a.set_title(title);a.set_xlabel('新增训练环境步');a.legend();a.grid(alpha=.2)
        fig.suptitle('同一独立评价需求；初始点共享，未产生额外独立样本');save(fig,'fixed_evaluation.png')
        fig,axes=plt.subplots(2,3,figsize=(15,9));labels=[z['run'].replace('eval.','') for z in ev]
        for a,k in zip(axes.flat,['p99','severe','changes','holding','switch','total']):
            a.bar(range(len(ev)),[z['metrics'][k] for z in ev]);a.set_xticks(range(len(ev)),labels,rotation=80,fontsize=7);a.set_title(k);a.grid(axis='y',alpha=.2)
        save(fig,'evaluation_cost_risk.png')
    counts={z['run']:{'new':z['new_updates'],'cumulative':z['counts']} for z in train}
    gradients={}
    for z in train:
        groups={k:dict(count=0,advantages=[],gradient_norms=[],dot_total=[]) for k in ('BOOT','KEEP','REDEPLOY')}
        for u in z['updates']:
            for k,g in u['D']['candidate_gradient_audit']['groups'].items():
                groups[k]['count']+=g['count'];groups[k]['advantages']+=g['advantages'];groups[k]['gradient_norms'].append(g['gradient_norm']);groups[k]['dot_total'].append(g['gradient_dot_total'])
        gradients[z['run']]=groups
    write(ROOT/'gradient_audit.json',dict(counts=counts,candidate_groups=gradients))
    # Exact common exogenous trace verification, not just a seed assertion.
    traces={}
    for z in records:traces.setdefault(z['case']['id'],set()).add(z['trace_hash'])
    assert all(len(v)==1 for v in traces.values())
    complete=status['status']=='complete' and decision is not None
    explanation='尚未完成全部登记评价，不能判断稳定联合更新。'
    if decision:
        g=decision['groups'];a=g['A.2h']['stable'];b=g['B.2h']['stable'] and g['B.T']['stable'];c=g['C.2h']['stable'] and g['C.T']['stable']
        if a and b and c:explanation='A/B/C均保持登记的短期稳定性；成熟策略可联合更新有初步证据，尚非长期收敛证明。'
        elif not a and not b and not c:explanation='A/B/C均未保持稳定：下一步优先核验连续168步中的D价值估计及更新条件，不能归咎于T独有问题。'
        elif a and not b:explanation='A稳定而冻结成熟T的B不稳定：T在线梯度不是必要条件；优先检查KEEP造成的采样分布与D候选动作信用。'
        elif a and b and not c:explanation='A/B稳定而C不稳定：优先检查T在线更新带来的非平稳性与Replay信用，尚不能据单次实验认定唯一根因。'
        else:explanation='三组结果呈混合模式，未满足稳定联合更新；按具体失败模式保留证据，不自动开启新的诊断或训练。'
    lines=['# EXP102：成熟D/S/T联合更新的最小验证','',f"执行状态：**{status['status']}**。{explanation}",'',
      '本轮使用EXP093 Seed20261113完整成熟D/S恢复状态与EXP100 fixed_lambda成熟T。目标是在同一连续物理环境中继续联合更新且不破坏性能，不重新设计环境或奖励。',
      '', '## 恢复与实验协议','',
      'D/S采用resume_latest，保留D/S在线参数、S target、两者优化器、原小型价值基线及其优化器、D优势偏置、S Replay、全局随机状态与历史计数。T按EXP100原协议先核验身份，完整复制online/target/Adam/Replay/采样及行为RNG。新实验episode计数从0开始，物理训练时钟从历史5040继续，避免S年龄过期规则错位。新阶段D采样及S抽样独立随机流事前登记，三组相同；不是复演EXP093原先独立8步回合的未来随机轨迹。',
      '', 'A固定2h且D/S更新；B成熟T控制且只更新D/S；C更新D/S/T。B/C训练T探索均沿成熟计数为0.05；S均0.05，固定评价探索0。A/B的T权重、target、优化器和Replay保持不变，行为RNG及决策计数随采集推进。每8步更新，队列跨批次连续；每168步真实终止并8秒尾部。',
      '', 'D保留原period均值Reward及gamma=.99、既有Gaussian策略梯度/小型基线/校准偏置；S保留原阶段奖励与掩码Double DQN；T保留归一化cost/C0+P/P0、lambda1、gamma1与固定b0。目标未统一，不把Reward提高当作时延与费用均通过。work060、32节点、28阶段、3500用户及Finish-PF/KKT不变。',
      '', '每组先168训练步；训练前共享2h/T两条评价，之后A2h/B2h/BT/C2h/CT五条评价。共1680步，加8步丢弃烟测=1688步。只在五条评价均稳定且C达到相对初始2h性能与费用要求时，增加三组各168步及同五条评价，总3032步；硬上限3100。稳定性定义、1%均值和失败停止条件在protocol.json预先登记。独立评价需求不进Replay，不用于调参，但第二次复用仍是同一评价场景。',
      '', '## 完整固定评价与训练结果','',
      '|记录|完成/惩罚E2E ms|原Reward/步|P99 ms|截尾/drop/终局/severe|KEEP/R/实际变化|holding/switch/初始/总费|',
      '|---|---|---:|---:|---|---|---|']
    for z in records:
        m=z['metrics'];lines.append(f"|{z['run']}|{m['task_e2e']*1000:.4f}/{m['task_penalized']*1000:.4f}|{m['reward']:.6f}|{m['p99']*1000:.4f}|{m['censored']}/{m['dropped']}/{m['terminal']}/{m['severe']}|{m['keep']}/{m['redeploy']}/{m['changes']}|{m['holding']:.5f}/{m['switch']:.5f}/{m['initial']:.5f}/{m['total']:.5f}|")
    lines += ['', '真实完成与惩罚均值均来自请求分子/分母；P99直接来自请求样本。原Reward仍按环境定义；severe为reward_raw≤−20，不是另造SLA。正常窗口边界在途不等于尾部残留。完整ledger本机保留，compact保留逐步分子、动作、Q值、压力及全部负峰。', '', '## D候选与真实更新','', '|训练记录|新增D/S/T|BOOT/KEEP/R候选数|','|---|---|---|']
    for name,z in counts.items():lines.append(f"|{name}|{z['new']['D']}/{z['new']['S']}/{z['new']['T']}|"+'/'.join(str(gradients[name][k]['count']) for k in ('BOOT','KEEP','REDEPLOY'))+'|')
    lines += ['', '候选在KEEP时未实际提交，但原算法仍通过候选影响T的路径更新D，本轮不删除此类样本。逐批记录每组样本优势、return/value、loss、裁剪前梯度范数及与总梯度内积。梯度贡献可相互抵消，范数不能解释为物理收益，也不能据未执行候选声称实际部署收益。审计只用autograd.grad读取同一图，最终更新使用原完整loss和原裁剪。', '', '## 结果判定与下一步','', explanation]
    if decision:
        for group,g in decision['groups'].items():lines.append(f"- {group}：稳定={g['stable']}，可靠性={g['reliable']}，两项1%时延={g['delay_pass']}，完成E2E相对匹配初始变化={g['E2E_delta_pct']:+.4f}%，显著崩溃={g['collapse']}。")
        lines += ['',f"C相对初始2h的完整性能/费用判据：{decision['C_goal']}。扩训门槛是否通过见extension_decision.json；未通过时不执行追加阶段。"]
        if decision['groups']['C.2h']['stable'] and decision['groups']['C.T']['stable']:
            staged=dict(status='ready_for_budgeted_staged_training_not_launched',
              stage1=dict(source=str(Path('runs/results/EXP093/seed20261113/resume_latest.pt')),from_random=True,steps=5040,D=630,S=40320,action='reuse verified EXP093 result; no duplicate training'),
              stage2=dict(source=str(Path('runs/results/EXP100/models/fixed_lambda.last.pt')),from_random_T=True,steps=1344,action='reuse verified frozen DS T learning'),
              stage3=dict(entry='C:\\tool\\python\\python.exe scripts/exp102_run.py --phase all',action='identity-checked completed EXP102 C checkpoint; no implicit extension'),
              next='new budgeted staged replication with seed17 only after source models and protocol are registered; not executed here')
            write(ROOT/'staged_workflow.json',staged)
            lines += ['', '分阶段衔接已实现为完整状态导入与可恢复第三阶段入口：阶段一、二复用已证明随机初始化训练的EXP093/EXP100成果；阶段三为本轮C。没有重复训练，也没有自动启动第二种子或大规模长期训练。下一轮优先登记有限的第二种子分阶段复现，而不是追加开放式诊断。']
    lines += ['', '## 执行量、身份和交付','',f"实际台账：{json.dumps(budget,ensure_ascii=False)}。烟测D/S/T更新单列，非正式成果。历史计数：{json.dumps(p['initial_counts'],ensure_ascii=False)}。",'',
      '输入SHA、完整源码指纹、注册随机键及恢复核验在protocol.json与restore_audit.json。评价无更新/入池；同case请求流trace逐条一致性已核验。历史实验只读；本轮所有模型和账本在EXP102目录。', '',
      r'运行/完整回合恢复：`C:\tool\python\python.exe scripts/exp102_run.py --phase all`；只生成报告：`--phase report`；边界暂停：`--phase pause`。不支持未经保存的回合中途无损恢复，失败前缀仍计账。', '']
    if (ROOT/'final_receipt.json').exists():
        rec=read(ROOT/'final_receipt.json');lines += [f"登记至完成：{rec['elapsed_seconds']/60:.2f}分钟；完成时间：{rec['at']}。"]
    if (ROOT/'error.json').exists():lines += ['执行错误：', '```',read(ROOT/'error.json')['trace'],'```']
    for f in sorted(plots.glob('*.png')):lines+=['',f'![{f.name}](../../runs/results/EXP102/figures/{f.name})']
    (DOC/'AI_RESEARCH_REVIEW.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    write(ROOT/'outcome.json',dict(status=status['status'],decision=decision,explanation=explanation,records=[dict(run=z['run'],metrics=z['metrics'],counts=z['counts'],new_updates=z['new_updates']) for z in records]))
    write(ROOT/'completion_audit.json',dict(complete=complete,status=status['status'],train_episodes=len(train),evaluation_episodes=len(ev),budget=budget,source_hashes=p['inputs'],same_flow=True))
