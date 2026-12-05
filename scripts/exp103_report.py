"""EXP103 reports from real logs, never invokes training."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path('runs/results/EXP103');OLD=Path('runs/results/EXP102');DOC=Path('research/EXP103')
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def generate(p):
    from scripts.exp093_run import write
    plots=ROOT/'figures';plots.mkdir(parents=True,exist_ok=True);DOC.mkdir(parents=True,exist_ok=True)
    initial=read(OLD/'compact/eval.0.initial.2h.json');joint=read(OLD/'compact/eval.1.A.2h.json')
    evaluations={'成熟初始':initial,'EXP102共同更新':joint}
    train={'EXP102共同更新':read(OLD/'compact/train.1.A.2h.json')}
    for a in ('D_only','S_only'):
        for phase,group in [('eval',evaluations),('train',train)]:
            f=ROOT/f'compact/{phase}.{a}.json'
            if f.exists():group[a]=read(f)
    ref=initial['metrics'];verdict={}
    for a,z in evaluations.items():
        assert z['trace_hash']==initial['trace_hash']
        m=z['metrics'];verdict[a]=dict(delay_pct=100*(m['task_e2e']/ref['task_e2e']-1),
          penalty_pct=100*(m['task_penalized']/ref['task_penalized']-1),
          degraded=bool(any(m[k]>1.01*ref[k] for k in ('task_e2e','task_penalized')) or any(m[k]>ref[k] for k in ('censored','dropped','terminal','severe')) or m['completion_rate']<ref['completion_rate']))
    findings='尚未完成两组受控评价。'
    if all(k in verdict for k in ('D_only','S_only')):
        d,s=[verdict[k]['degraded'] for k in ('D_only','S_only')]
        if d and not s:findings='仅D-only明显退化，S-only稳定：在本次相同初态、需求和训练预算下，D及其基线的更新足以引起退化；S更新不是出现该退化的必要条件。下一步集中核验D的8步bootstrap、价值估计和优势偏置，不能仅凭这一归因断言具体算法错误。'
        elif s and not d:findings='仅S-only明显退化，D-only稳定：优先核验S的64次集中更新、Replay与target条件；当前证据定位到S更新，尚未定位唯一内部机制。'
        elif d and s:findings='D-only和S-only均退化，不能强行归因单模块；应核验共享的连续训练条件及各自更新相对EXP093的变化。'
        else:findings='两模块单独未越过1%线，而共同更新退化；支持检查D/S共同更新引发的非平稳性与更新时序，尚不能宣布唯一根因。'
    credit={}
    for name,z in train.items():
        samples=[]
        for u in z['updates']:
            aud=u['D'].get('candidate_gradient_audit')
            if aud:
                adv=[v for g in aud['groups'].values() for v in g['advantages']]
                samples.append(dict(period=u['period'],bootstrap=u['bootstrap'],advantages=adv,
                    offset=u['D']['d_credit_offset'],gradient=u['D']['d_gradient'],returns=u['return_targets']))
        credit[name]=samples
    write(ROOT/'credit_audit.json',credit)
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False})
    fig,axes=plt.subplots(len(train),2,figsize=(13,3.2*len(train)),squeeze=False)
    for row,(name,z) in zip(axes,train.items()):
        for ax,k,scale,title in [(row[0],'reward_raw',1,'原始Reward'),(row[1],'e2e_penalized',1000,'到达批次惩罚E2E / ms')]:
            ax.plot([x['period'] for x in z['rows']],[x[k]*scale for x in z['rows']],lw=.7);ax.set_title(name+' '+title);ax.grid(alpha=.2);ax.set_xlabel('环境步（每步24秒代表窗口）')
    fig.tight_layout();fig.savefig(plots/'training_raw.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(14,8));names=list(evaluations)
    for ax,k,scale in zip(axes.flat,['task_e2e','task_penalized','reward','p99','total','switch'],[1000,1000,1,1000,1,1]):
        ax.bar(names,[evaluations[n]['metrics'][k]*scale for n in names]);ax.set_title(k+(' / ms' if scale==1000 else ''));ax.tick_params(axis='x',rotation=20);ax.grid(axis='y',alpha=.2)
    fig.suptitle('同一固定评价场景；旧两条轨迹精确复用');fig.tight_layout();fig.savefig(plots/'controlled_evaluation.png',dpi=150);plt.close(fig)
    budget=read(ROOT/'physical_budget.json') if (ROOT/'physical_budget.json').exists() else {}
    status=read(ROOT/'progress.json') if (ROOT/'progress.json').exists() else dict(status='registered')
    lines=['# EXP103：成熟D/S更新退化定位','',f"执行状态：{status['status']}。{findings}",'',
      '本轮固定2h，不研究T、不改Reward/网络/物理。直接恢复EXP102核验的完整初始状态，训练需求与评价需求均精确复用；EXP102-A和成熟初始的评价不重复物理运行。D-only只更新D和原小型价值基线；S-only只更新S。训练环境始终train=True，保留Gaussian探索、S探索及跨批次连续队列。', '',
      '## 完整评价结果','',
      '|组别|完成/惩罚E2E ms|相对初始完成%|原Reward/步|惩罚P99 ms|censor/drop/terminal/severe|变化/KEEP/R|holding/switch/初始/总费|',
      '|---|---|---:|---:|---:|---|---|---|']
    for name,z in evaluations.items():
        m=z['metrics'];lines.append(f"|{name}|{m['task_e2e']*1000:.4f}/{m['task_penalized']*1000:.4f}|{verdict[name]['delay_pct']:+.4f}|{m['reward']:.6f}|{m['p99']*1000:.4f}|{m['censored']}/{m['dropped']}/{m['terminal']}/{m['severe']}|{m['changes']}/{m['keep']}/{m['redeploy']}|{m['holding']:.5f}/{m['switch']:.5f}/{m['initial']:.5f}/{m['total']:.5f}|")
    lines += ['', '请求均值使用真实分子/分母，P99来自请求样本；保留所有负峰。外生trace精确相同，但动作变化后的队列与物理状态不声称相同。1%用于描述明显退化，不是统计显著性证明。', '', '## 冻结、恢复与更新证据','']
    for name,z in train.items():
        if name=='EXP102共同更新':continue
        lines.append(f"{name}：新增更新{z['new_updates']}；冻结状态核验={z['frozen_state_verified']}；首批动作/流及被更新网络与EXP102-A首批一致={z['first_batch_matches_EXP102_A']}。")
    lines += ['', '冻结模块核对参数、target（若有）、优化器、更新计数，D冻结还核对基线与优势EMA。S-only仍真实采集并更新S经验；D-only不调用S优化器。T不入池不更新。首批来自相同状态，8步后因更新不同允许自然分化。完整模型恢复及原始RNG逐项继承，历史计数与新增计数分开。', '', '## D信用与修复边界','',
      '既有D采用gamma=.99的8步回报加非终止bootstrap，原12→32固定隐藏层及33个可训练value参数，另有按批次位置的优势EMA。连续168步改变了短回合训练时的价值条件；这是代码事实，不自动证明具体信用错误。credit_audit.json保留逐批bootstrap、return、优势偏置与梯度，不能将随后变化策略的回报当作冻结策略V真值。', '',
      '仅模块性能归因不足以授权任意调学习率、重置优化器或改奖励。只有确认具体机制后，才另外登记一次单因素修复及168训练+168评价；不自动消耗剩余预算。']
    if (ROOT/'repair_decision.json').exists():
        repair=read(ROOT/'repair_decision.json');lines += ['', '修复决定：'+repair['reason']]
    lines += ['', '## 实际预算与复现','',f"台账：{budget}。首阶段最多680步（两组训练336、两组评价336、烟测8）；本轮总硬上限1050。旧结果复用不计新增物理。",'',
      r'一键：`C:\tool\python\python.exe scripts/exp103_run.py --phase all`；只生成报告：`--phase report`。完整回合原子检查点恢复，失败前缀仍计账，不自动重试。', '',
      '旧源数据只读；新增文件在runs/results/EXP103。权重/完整账本本机保留，源码/协议/compact/原始图/中文报告推送独立分支，不ZIP。']
    if (ROOT/'stage1_receipt.json').exists():lines.append(f"首阶段登记至完成用时：{read(ROOT/'stage1_receipt.json')['elapsed_seconds']/60:.2f}分钟。")
    for f in sorted(plots.glob('*.png')):lines+=['',f'![{f.name}](../../runs/results/EXP103/figures/{f.name})']
    (DOC/'AI_RESEARCH_REVIEW.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    write(ROOT/'outcome.json',dict(status=status['status'],findings=findings,verdict=verdict,metrics={k:v['metrics'] for k,v in evaluations.items()},budget=budget))
    write(ROOT/'completion_audit.json',dict(stage1_complete=all(k in verdict for k in ('D_only','S_only')),status=status['status'],budget=budget,same_exogenous_trace=True,repair_decision_pending=not (ROOT/'repair_decision.json').exists()))
