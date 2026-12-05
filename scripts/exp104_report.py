"""Read-only EXP104 report and raw plots."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def generate(p):
    from scripts import exp104_run as run
    ROOT,DOC=run.ROOT,run.DOC
    read,write=run.read,run.write
    ROOT.joinpath('figures').mkdir(parents=True,exist_ok=True)
    data={
        '成熟初始':read(run.SOURCE/'compact/eval.0.initial.2h.json'),
        'EXP102连续D/S更新':read(run.SOURCE/'compact/eval.1.A.2h.json'),
        'EXP103连续D-only':read('runs/results/EXP103/compact/eval.D_only.json'),
    }
    for name,title in [('A_eval.2h','EXP104阶段A固定2h'),('B_eval.2h','EXP104阶段B固定2h'),('B_eval.T','EXP104阶段B自主T')]:
        f=ROOT/f'compact/{name}.json'
        if f.exists():data[title]=read(f)
    initial_t=run.SOURCE/'compact/eval.0.initial.T.json'
    if initial_t.exists():data['初始成熟D/S+T']=read(initial_t)
    for z in data.values():assert z['trace_hash']==data['成熟初始']['trace_hash']
    decision=read(ROOT/'stage_A_decision.json') if (ROOT/'stage_A_decision.json').exists() else None
    bdecision=None
    if 'EXP104阶段B自主T' in data:
        m=data['EXP104阶段B自主T']['metrics'];ref=data['EXP104阶段B固定2h']['metrics']
        checks={k:m[k]<=1.01*ref[k] for k in ('task_e2e','task_penalized')}
        checks['reliability']=all(m[k]<=ref[k] for k in ('censored','dropped','terminal','severe')) and m['completion_rate']>=ref['completion_rate']
        checks.update(changes=m['changes']<ref['changes'],switch=m['switch']<ref['switch'],total=m['total']<=ref['total'])
        bdecision=dict(passed=all(checks.values()),checks=checks,reference=ref,observed=m)
        write(ROOT/'stage_B_decision.json',bdecision)
    status=read(ROOT/'progress.json')['status'] if (ROOT/'progress.json').exists() else 'registered'
    if decision and not decision['passed']:
        conclusion='阶段A未通过预登记稳定门槛，已停止阶段B。恢复独立8步训练仍未保住成熟性能，本轮不支持直接启动交替长训；没有追加参数搜索。'
    elif bdecision:
        conclusion=('阶段A保持稳定，阶段B自主T满足本次性能、可靠性及费用判据，获得两种已验证训练时域可以衔接更新的短期证据。'
                    if bdecision['passed'] else '阶段A保持稳定，但阶段B自主T未全部满足性能、可靠性及费用判据；交替学习尚未完成目标验证，不扩训。')
    else:conclusion='正在执行预登记实验，尚不能给出交替学习成功结论。'
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False})
    train=[read(f) for f in sorted((ROOT/'compact').glob('A.train.*.json'))]
    if train:
        fig,axes=plt.subplots(2,1,figsize=(13,7),sharex=True)
        rows=[x for z in train for x in z['rows']];x=np.arange(1,len(rows)+1)
        axes[0].plot(x,[z['reward_raw'] for z in rows],lw=.8);axes[0].set_ylabel('原始Reward')
        axes[1].plot(x,[z['e2e_penalized']*1000 for z in rows],lw=.8);axes[1].set_ylabel('到达批次惩罚E2E / ms')
        for ax in axes:
            for boundary in range(8,len(rows),8):ax.axvline(boundary+.5,color='gray',lw=.4,alpha=.35)
            ax.grid(alpha=.2)
        axes[0].set_title('阶段A：独立8步训练回合，所有原始点；竖线为真实回合边界')
        axes[1].set_xlabel('累计训练环境步（每步24秒代表窗口）')
        fig.tight_layout();fig.savefig(ROOT/'figures/A_training_raw.png',dpi=150);plt.close(fig)
    bf=ROOT/'compact/B.train.json'
    if bf.exists():
        z=read(bf);fig,axes=plt.subplots(3,1,figsize=(13,9),sharex=True)
        for ax,k,scale,title in zip(axes,['reward_raw','e2e_penalized','t_action'],[1,1000,1],['原始Reward','到达批次惩罚E2E / ms','T动作（0 KEEP / 1 R，BOOT排除）']):
            rr=[r for r in z['rows'] if r.get(k) is not None];ax.plot([r['period'] for r in rr],[r[k]*scale for r in rr],lw=.8);ax.set_ylabel(title);ax.grid(alpha=.2)
        axes[0].set_title('阶段B：连续168步T训练，D/S冻结，原始轨迹不代表收敛')
        axes[-1].set_xlabel('环境步（每步24秒代表窗口）');fig.tight_layout();fig.savefig(ROOT/'figures/B_training_raw.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(16,9));names=list(data)
    for ax,k,scale in zip(axes.flat,['reward','task_e2e','task_penalized','p99','switch','total'],[1,1000,1000,1000,1,1]):
        ax.bar(names,[data[n]['metrics'][k]*scale for n in names]);ax.set_title(k+(' / ms' if scale==1000 else ''));ax.tick_params(axis='x',rotation=35,labelsize=8);ax.grid(axis='y',alpha=.2)
    fig.suptitle('同一固定评价需求；前三组旧结果只读复用');fig.tight_layout();fig.savefig(ROOT/'figures/fixed_comparison.png',dpi=150);plt.close(fig)
    fresh={k:v for k,v in data.items() if k.startswith('EXP104')}
    if fresh:
        fig,axes=plt.subplots(len(fresh),2,figsize=(13,3*len(fresh)),squeeze=False)
        for aa,(name,z) in zip(axes,fresh.items()):
            for ax,k,scale,label in zip(aa,['reward_raw','e2e_penalized'],[1,1000],['原始Reward','到达批次惩罚E2E / ms']):
                ax.plot([r['period'] for r in z['rows']],[r[k]*scale for r in z['rows']],lw=.8);ax.set_title(name+' '+label);ax.set_xlabel('环境步（每步24秒代表窗口）');ax.grid(alpha=.2)
        fig.tight_layout();fig.savefig(ROOT/'figures/evaluation_raw.png',dpi=150);plt.close(fig)
    b=run.budget();ref=data['成熟初始']['metrics']
    lines=['# EXP104：恢复已验证训练时域的交替学习','',conclusion,'',f'执行状态：`{status}`。本轮只运行Seed20261113成熟模型的有界衔接试验，不能据短训宣称长期收敛或从零联合训练已经完成。','',
      '## 恢复内容与研究边界','',
      'D生成合法28×32部署矩阵，S逐请求逐阶段调度，T选择KEEP/REDEPLOY。work060、32节点、28阶段、3500用户、Finish-PF/KKT、资源约束及原Reward均保留。24秒代表窗口对应2宏观小时，不是完整两小时请求事件的等比例仿真。',
      '阶段A直接调用EXP093的episode、PeriodUpdates与update：21个独立8步真终止回合，每回合D及原价值基线更新1次，S每物理步更新8次；各回合独立初始化物理环境，最后执行8秒tail。D使用原credit_targets与gamma=.99，没有调用连续回合非终止bootstrap。',
      '阶段B直接调用EXP100的run_episode及ContinuousTiming：168步队列连续、epsilon沿成熟T计数继续、lambda=1，gamma=1和54维有限时域观测不变；每8步最多16次T更新，首批7条转移支持14次，合计334次。D/S、target、优化器和S Replay均冻结。两阶段的学习目标本来不同，本轮没有统一或改权重。',
      '源状态为EXP102已核验的完整成熟D/S与EXP100 fixed_lambda T。继承网络、target、优化器、Replay、优势EMA和随机状态；历史计数与新增计数分开。T保留原合法训练经验，阶段B仅新增自己的167条事实经验，不混入评价。新D/S下旧T Replay的非平稳性仍是限制。',
      f"归一化尺度C0={p['scales']['C0']:.12g}、P0={p['scales']['P0']:.12g}，来源为已封存训练日志；保留固定b0={p['scales']['b0']:.12g}，不使用本轮评价重新估计。",'',
      '## 固定评价结果','',
      '|策略|完成E2E ms|惩罚E2E ms|相对成熟初始%|原Reward/步|原Reward总和|P99 ms|censor/drop/terminal/severe|',
      '|---|---:|---:|---:|---:|---:|---:|---|']
    for name,z in data.items():
        m=z['metrics'];lines.append(f"|{name}|{m['task_e2e']*1000:.4f}|{m['task_penalized']*1000:.4f}|{100*(m['task_e2e']/ref['task_e2e']-1):+.4f}|{m['reward']:.6f}|{m['reward_sum']:.6f}|{m['p99']*1000:.4f}|{m['censored']}/{m['dropped']}/{m['terminal']}/{m['severe']}|")
    lines+=['','完成/惩罚均值分别从真实请求分子和各自分母计算；P99来自请求样本。共同外生trace核对一致，策略后的物理队列允许分化。该场景与本轮训练隔离，但已在EXP102/103观察过，不能称新的独立泛化测试。','',
      '|策略|BOOT/R/KEEP/no-op|实际变化|初始费用|holding|后续switch|总费|完整保持段均值/最长h|末段右删失h|',
      '|---|---|---:|---:|---:|---:|---:|---|---:|']
    for name,z in data.items():
        m=z['metrics'];h=m['holding_intervals'];lines.append(f"|{name}|{m['bootstrap']}/{m['redeploy']}/{m['keep']}/{m['noop']}|{m['changes']}|{m['initial']:.6f}|{m['holding']:.6f}|{m['switch']:.6f}|{m['total']:.6f}|{h['mean']}/{h['maximum']}|{h['right_censored_hours']}|")
    lines+=['','所有费用为原归一化资源代理，不含D候选推理开销。KEEP仍观察一个候选，不能宣称KEEP减少了D推理。完整保持段明细见outcome.json；右删失不当作已完成周期。','',
      '## 阶段门槛与实际执行','',
      '阶段A在训练前登记：两项E2E≤成熟初始1.01倍；原Reward累计和不低于初始累计和减去其绝对值1%；censor/drop/terminal/severe不增加、完成率不下降。P99完整报告，不临时增设门槛。训练随机流和回合组织一起变化，因此不能将对比称为bootstrap单因素因果效应。']
    if decision:lines+=['','阶段A：'+('通过。' if decision['passed'] else '未通过；阶段B未执行。')+' 各项：'+ '；'.join(f'{k}={v}' for k,v in decision['checks'].items())]
    if bdecision:lines+=['','阶段B：'+('通过。' if bdecision['passed'] else '未全部通过。')+' 各项：'+'；'.join(f'{k}={v}' for k,v in bdecision['checks'].items())]
    lines+=['',f"物理尝试/完成：{b['attempted']}/{b['completed']}步，tail尝试/完成{b['tail_attempted']}/{b['tail_completed']}秒。正式D/基线/S/T更新：{b['D']}/{b['baseline']}/{b['S']}/{b['T']}；可丢弃烟测：{b['engineering_D']}/{b['engineering_baseline']}/{b['engineering_S']}/{b['engineering_T']}。",
      '计划848步，硬上限900步；未用额度不用于追逐正结果。阶段A21×8+阶段B168训练，不把重复评价计为学习经验。']
    if (ROOT/'completion_receipt.json').exists():lines+=['',f"登记至运行结束耗时：{read(ROOT/'completion_receipt.json')['elapsed_since_registration']/60:.2f}分钟。"]
    if (ROOT/'error.json').exists():lines+=['','发生工程停止，详见error.json；未完成项不得视为成功。']
    lines+=['','## 复现、恢复与后继工作','',
      r'一键运行/身份一致的续跑：`C:\tool\python\python.exe scripts/exp104_run.py --phase all`；只重建报告：`C:\tool\python\python.exe scripts/exp104_run.py --phase report`。',
      '每个阶段A真实8步回合及完整阶段B回合保存原子完整状态。回合中断不宣称无损恢复，不把预算暂停当终止；失败尝试仍计账。模型和大请求账本留本机，manifest记录定位与SHA256；源码、协议、compact、图和报告推送独立分支。',
      '若A/B均正面，仅实现下一阶段从零训练入口，不在本轮启动5040步或多种子长训。若阶段失败，明确停止，不新增算法或搜索权重。']
    staged=ROOT/'staged_entry.json'
    if staged.exists():lines+=['','从零入口：'+read(staged)['command']+'。本轮只做零物理验证，尚未执行其正式训练。']
    elif decision and not decision['passed']:lines+=['','阶段A已否定当前进入阶段B的条件，因此本轮未实现或启动完整从零交替长训入口。现有短回合训练及T入口均可恢复，但不能把它们称为已经验证的可持续联合流程。']
    if (ROOT/'backup_receipt.json').exists():
        commit=read(ROOT/'backup_receipt.json')['commit'];lines+=['',f'已推送提交：[{commit}](https://github.com/makaka233/edge_full_joint/commit/{commit})。']
    for f in sorted((ROOT/'figures').glob('*.png')):lines+=['',f'![{f.name}](../../runs/results/EXP104/figures/{f.name})']
    DOC.mkdir(parents=True,exist_ok=True);(DOC/'AI_RESEARCH_REVIEW.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    write(ROOT/'outcome.json',dict(status=status,conclusion=conclusion,A=decision,B=bdecision,
          evaluation={k:v['metrics'] for k,v in data.items()},budget=b))
