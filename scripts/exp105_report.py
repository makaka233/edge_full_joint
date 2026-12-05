"""Read-only report of the registered alternating experiment, never runs physics."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scripts import exp105_common as c

ROOT=Path('runs/results/EXP105');DOC=Path('research/EXP105')


def table(data):
    lines=['|策略/检查点|完成/惩罚E2E ms|原Reward总和|P99 ms|到达/完成|截尾/丢弃/终局残留/严重槽|',
           '|---|---:|---:|---:|---|---|']
    for name,z in data.items():
        m=z['metrics'];lines.append(f"|{name}|{1000*m['task_e2e']:.4f} / {1000*m['task_penalized']:.4f}|{m['reward_sum']:.6f}|{1000*m['p99']:.4f}|{m['requests']} / {m['completed']}|{m['censored']} / {m['dropped']} / {m['terminal']} / {m['severe']}|")
    lines+=['','|策略/检查点|BOOT/R/KEEP/no-op|实际变化|初始费|持有费|后续切换费|总费|完整保持均值/最长h|末段右删失h|',
            '|---|---|---:|---:|---:|---:|---:|---|---:|']
    for name,z in data.items():
        m=z['metrics'];h=m['holding_intervals'];lines.append(f"|{name}|{m['bootstrap']}/{m['redeploy']}/{m['keep']}/{m['noop']}|{m['changes']}|{m['initial']:.6f}|{m['holding']:.6f}|{m['switch']:.6f}|{m['total']:.6f}|{h['mean']} / {h['maximum']}|{h['right_censored_hours']}|")
    return lines


def generate(p):
    figs=ROOT/'figures';figs.mkdir(parents=True,exist_ok=True);DOC.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False})
    receipt=c.read(ROOT/'completion_receipt.json') if (ROOT/'completion_receipt.json').exists() else {}
    status=receipt.get('status','running_or_registered');b=c.Engine(ROOT,p).budget()
    fixed={}
    for name,path in [('成熟D/S固定2h','runs/results/EXP102/compact/eval.0.initial.2h.json'),
                      ('成熟D/S+成熟T','runs/results/EXP102/compact/eval.0.initial.T.json'),
                      ('EXP104 A固定2h','runs/results/EXP104/compact/A_eval.2h.json'),
                      ('T第一次更新后自主T',ROOT/'compact/val.T1.json'),
                      ('D/S第二次更新后固定2h',ROOT/'compact/val.DS2.json'),
                      ('T第二次更新后自主T',ROOT/'compact/val.T2.json')]:
        if Path(path).exists():fixed[name]=c.read(path)
    assert len({z['trace_hash'] for z in fixed.values()})==1
    fresh={name:c.read(ROOT/f'compact/test.{name}.json') for name in p['evaluation_matrix'] if (ROOT/f'compact/test.{name}.json').exists()}
    verdict=None;comparisons={};conclusion='执行尚未完成，不能报告完整交替过程的独立收益。'
    if len(fresh)==6:
        assert len({z['trace_hash'] for z in fresh.values()})==1
        verdict=c.acceptance(fresh['last.T']['metrics'],fresh['last.2h']['metrics'])
        for policy in ('2h','T'):
            m=fresh[f'last.{policy}']['metrics'];ref=fresh[f'start.{policy}']['metrics']
            comparisons[policy]={k:100*(m[k]/ref[k]-1) for k in ('task_e2e','task_penalized','total')}
            comparisons[policy]['reward_difference']=m['reward_sum']-ref['reward_sum']
            comparisons[policy]['reliability_no_worse']=all(m[k]<=ref[k] for k in ('censored','dropped','terminal','severe'))
        if verdict['passed']:
            conclusion='完整交替过程在该新场景满足同模型2h的1%时延、可靠性和费用判据，支持进入有界的两种子从零分阶段训练；相对成熟起点及EXP104 A的变化另表报告，不构成长期收敛证明。'
        else:
            conclusion='完整交替过程已有实际训练与独立评价，但当前结果尚未充分支持直接启动最终大规模从零训练。应保留本次完整结果，不再因单次普通波动追加局部诊断。'
    elif status=='stopped_or_incomplete':conclusion='本轮在安全或工程停止条件下结束；未完成的交替阶段和独立评价明确未获验证。'
    outcome=dict(status=status,conclusion=conclusion,acceptance=verdict,final_vs_EXP104A=comparisons,
                 fixed={k:z['metrics'] for k,z in fixed.items()},fresh={k:z['metrics'] for k,z in fresh.items()},budget=b)
    c.write(ROOT/'outcome.json',outcome)
    # All real raw points, including historical A explicitly labeled as reused evidence.
    stages=[]
    historical=[c.read(f) for f in sorted(Path('runs/results/EXP104/compact').glob('A.train.*.json'))]
    if historical:stages.append(('EXP104 A：历史复用，21个8步回合',[r for z in historical for r in z['rows']]))
    for name,title in [('train.T1','T第一次训练：168步连续环境'),('DS2','D/S第二次训练：21个8步回合'),('train.T2','T第二次训练：168步连续环境')]:
        zs=([c.read(f) for f in sorted((ROOT/'compact').glob('train.DS2.*.json'))] if name=='DS2' else
            [c.read(ROOT/f'compact/{name}.json')] if (ROOT/f'compact/{name}.json').exists() else [])
        if zs:stages.append((title,[r for z in zs for r in z['rows']]))
    if stages:
        fig,axes=plt.subplots(len(stages),2,figsize=(14,3*len(stages)),squeeze=False)
        for aa,(title,rows) in zip(axes,stages):
            for ax,k,mul,label in zip(aa,['reward_raw','e2e_penalized'],[1,1000],['原始Reward','到达批次惩罚E2E / ms']):
                ax.plot(range(1,len(rows)+1),[r[k]*mul for r in rows],lw=.7);ax.set_title(title+'：'+label)
                ax.set_xlabel('阶段内环境步；每步24秒代表窗口');ax.grid(alpha=.2)
        fig.tight_layout();fig.savefig(figs/'training_raw.png',dpi=140);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(14,9))
    for ax,k,mul,label in zip(axes.flat,['reward_sum','task_e2e','task_penalized','p99'],[1,1000,1000,1000],['原Reward总和','请求加权完成E2E ms','请求加权惩罚E2E ms','P99 ms']):
        names=list(fixed);ax.plot(range(len(names)),[fixed[n]['metrics'][k]*mul for n in names],marker='o',ls='none')
        ax.set_xticks(range(len(names)),names,rotation=25,ha='right',fontsize=8);ax.set_title(label);ax.grid(alpha=.2)
    fig.suptitle('同一已见固定评价场景；固定2h和自主T分别标注，不伪造稠密收敛点')
    fig.tight_layout();fig.savefig(figs/'fixed_evaluation.png',dpi=140);plt.close(fig)
    if fresh:
        fig,axes=plt.subplots(len(fresh),3,figsize=(17,2.5*len(fresh)),squeeze=False)
        for aa,(name,z) in zip(axes,fresh.items()):
            for ax,k,mul,title in zip(aa,['reward_raw','e2e_penalized','t_action'],[1,1000,1],['原Reward','到达批次惩罚E2E ms','实际T动作0=KEEP,1=R']):
                rows=[r for r in z['rows'] if r.get(k) is not None]
                ax.plot([r['period'] for r in rows],[r[k]*mul for r in rows],lw=.7);ax.set_title(name+' '+title)
                ax.set_xlabel('环境步；24秒代表窗口/2宏观小时');ax.grid(alpha=.2)
        fig.tight_layout();fig.savefig(figs/'fresh_raw.png',dpi=140);plt.close(fig)
        fig,axes=plt.subplots(2,2,figsize=(13,8));names=list(fresh)
        for ax,k,label in zip(axes.flat,['changes','holding','switch','total'],['实际布局变化','持有费用','后续切换费用','总资源费用']):
            ax.bar(names,[fresh[n]['metrics'][k] for n in names]);ax.set_title(label);ax.tick_params(axis='x',rotation=25);ax.grid(axis='y',alpha=.2)
        fig.tight_layout();fig.savefig(figs/'deployment_cost.png',dpi=140);plt.close(fig)
    smoke=c.read(ROOT/'entry_smoke/result.json') if (ROOT/'entry_smoke/result.json').exists() else None
    rates={}
    for label,pattern in [('D/S','train.DS2.*.json'),('T','train.T*.json'),('评价','val.*.json')]:
        zz=[c.read(f) for f in (ROOT/'compact').glob(pattern)]
        if zz:rates[label]=sum(z['seconds'] for z in zz)/sum(len(z['rows']) for z in zz)
    projected=None
    if len(rates)==3:
        seconds=rates['D/S']*10752+rates['T']*3360+rates['评价']*8736
        projected=dict(point_hours=seconds/3600,low_hours=seconds*.85/3600,high_hours=(seconds*1.8+600)/3600,
                       caveat='mature-model short-run estimate; random models or backlog can be slower; includes all two-seed planned physics but not guaranteed wall time')
        c.write(ROOT/'long_training_estimate.json',dict(rates_seconds_per_gs=rates,**projected))
    lines=['# EXP105：完成交替学习并准备从零训练入口','',conclusion,'',
        f'执行状态：**{status}**。本轮以Seed20261113完成有界检验；两种子从零长训没有自动启动。',
        '', '## 研究目标、起点与方法','',
        '目标是在任务时延与可靠性保持的条件下减少不必要部署和资源费用。D生成28×32合法完整矩阵，S逐请求逐阶段调度，T自主KEEP/REDEPLOY。work060、32节点、28阶段、3500用户、Finish-PF/KKT与队列/截止规则保持。一个环境步是24秒代表窗口，对应2宏观小时；168步不是完整现实14天的逐秒请求仿真。',
        'EXP104 A已完成168步D/S学习，固定评价393.5746ms，相比387.4088ms增加1.5916%，总费用下降7.48%；其原1%阶段门槛失败和B未执行记录原样保留。本轮从A的完整检查点继续，未重跑历史A。',
        '本轮顺序为T168→D/S168→T168。D/S严格复用EXP093的21个独立8步真终止回合及原价值基线、原策略梯度和S逐步更新；不使用连续168步D bootstrap。T沿EXP100的168步连续环境，每8步更新，D/S网络、target、优化器及Replay冻结。D/S阶段T完整学习状态冻结。',
        'D沿原period_mean Reward和gamma=.99；S保留阶段奖励；T沿归一化费用及请求惩罚总量、lambda=1、gamma=1和固定b0。不同模块仍有不同训练目标，没有擅自统一Reward。T非终止批次不清队列、不加tail，只有GS168后8秒结算。',
        f"冻结尺度C0={p['scales']['C0']:.12g}、P0={p['scales']['P0']:.12g}、b0={p['scales']['b0']:.12g}，来自EXP093训练日志。本轮不使用评价重新估计尺度或调权重。",
        '训练安全门槛是非有限数值、严重槽、至少10且比例≥1%的截尾/丢弃/终局残留，或固定评价任一任务均值比EXP104 A同场景高10%以上。一般波动和1%短期变化不停止。该10%不是最终允许的时延损失。',
        '', '## 已见固定场景检查点','']+table(fixed)
    lines+=['','该固定场景在EXP102—104已使用，只能观察进展。请求流trace核验一致；不同策略后续队列自然分化。不同策略的检查点不应被视为同一固定策略的连续收敛曲线。',
        '', '## 一个预登记新场景的独立评价','']
    if fresh:lines+=table(fresh)
    else:lines+=['独立评价尚无完整结果。']
    lines+=['','mature为EXP093成熟D/S与EXP100 fixed_lambda成熟T；start为EXP104 A后的D/S与同一成熟T；last为本轮最终D/S/T。2h和T分别固定每2小时与自主决策。六组同外生请求id/arrival/service/access及trace；每组168步，候选和队列依自身历史演化。',
        '完成均值按真实完成时延分子/完成数，惩罚均值按原cohort截止的惩罚分子/到达数；晚完成不会撤销原截止截尾。P99保留原统计函数的请求样本口径。severe为原Reward≤−20，不是额外SLA。失败项目可能重叠，不能相加。',
        '费用是资源代理，初始、holding、后续switch分列；不含候选推理。KEEP也生成候选，R命令与真实矩阵变化分开。末段右删失不能算完整保持周期。所有完整保持段见outcome.json。']
    if verdict:
        lines+=['',f"最终last自主T相对同一last D/S固定2h：验收**{'通过' if verdict['passed'] else '未通过'}**，完成均值变化{verdict['delay_pct']:+.4f}%，总费变化{verdict['total_pct']:+.4f}%。",
                '判据分别为：'+'；'.join(f'{k}={v}' for k,v in verdict['checks'].items())+'。']
        for pol,z in comparisons.items():lines+=['',f"最终{pol}相对EXP104 A同模式：完成E2E {z['task_e2e']:+.4f}%，惩罚E2E {z['task_penalized']:+.4f}%，总费 {z['total']:+.4f}%，原Reward总和差 {z['reward_difference']:+.6f}，可靠性不劣={z['reliability_no_worse']}。"]
    lines+=['','## 更新、预算与完整恢复','',
        f"计划正式训练504步、检查点评价504步、新场景评价1008步、从零入口烟测80步，共2096步；硬上限2200。实际尝试/完成{b['attempted']}/{b['completed']}步，tail尝试/完成{b['tail_attempted']}/{b['tail_completed']}秒，物理事件{b['events']}。",
        f"本轮正式D/价值基线/S/T更新：{b['D']}/{b['baseline']}/{b['S']}/{b['T']}；丢弃烟测：{b['engineering_D']}/{b['engineering_baseline']}/{b['engineering_S']}/{b['engineering_T']}。历史A的D21、基线21、S1344不重复计入本轮。",
        '每个真实8步D/S回合和完整168步T回合原子保存网络、target、优化器、Replay、随机状态、价值EMA及计数。暂停不视作终止；不支持任意中断的物理状态无损恢复。未提交的失败前缀保留并计账，禁止默默重演已保存的梯度。',
        '来源文件SHA256及源码依赖在protocol.json，完整恢复核验在restoration_audit.json，逐次实际调用见gradient_attempts.jsonl，失败见error.json或safety_stop.json（仅发生时存在）。旧模型、旧协议和EXP104失败记录只读。']
    if receipt:lines+=['',f"登记至运行结束实测{receipt['elapsed_seconds']/60:.2f}分钟。报告/备份收尾耗时另见最终完成审计；不把重复评价当作训练。"]
    if smoke:lines+=['',f"从零入口真实烟测完成：随机D/S训练8步、随机T在同一新D/S下采集72步；D1、基线1、S64、T16次更新，完整状态保存恢复一致。T的72步仅为非终止采样，未添加tail；其物理前缀不可恢复声明清楚，全部烟测参数/优化器/经验均丢弃。另一种子只核验随机初始化，没有长训。"]
    if (ROOT/'error.json').exists():lines+=['','工程或安全停止记录：`'+c.read(ROOT/'error.json')['trace'].splitlines()[-1]+'`。']
    lines+=['','## 最终从零训练入口及预计成本','',
        '入口已实现两种子20261113/20261117。每种子先630个8步D/S训练回合（5040步），再冻结D/S训练随机T的8个168步回合（1344步），然后2轮D/S168→T168交替（672步）。总训练7056步/种子；固定评价和3个独立测试场景五策略合计4368步/种子；两种子共22848步，尝试硬上限23520。',
        'D/S基础阶段固定验证在0/210/420/630回合；T在0/4/8回合；每轮交替各阶段后评价。基础D/S末点须相对随机起点有Reward与两项E2E改善、可靠性不劣才进入T；不以best代替last。主测试永远用last；best仅按固定自主T验证原Reward选择，平局较晚。每种子C0/P0由其自身5040步训练确定，测试不参与。',
        '预计完整每种子D672、基线672、S43008、T3214更新；随机T前期真实Replay预热按原规则跳过，不补做。T旧经验在D/S切换后保留，因此非平稳性仍存在，本轮没有新增清池或重加权算法。',
        '这是分阶段和交替学习形成三个已学习模块；不是同一168步回合内同步在线更新三模块。完整两种子长训尚未执行，入口可运行不等于最终收敛通过。',
        '',r'本轮一键执行/完整边界恢复：`C:\tool\python\python.exe scripts/exp105_run.py --phase all`。',
        r'只重建本轮报告：`C:\tool\python\python.exe scripts/exp105_run.py --phase report`。',
        r'只查看从零登记计划：`C:\tool\python\python.exe scripts/exp105_staged.py --phase plan`。',
        r'用户本地启动/完整边界恢复两种子长训：`C:\tool\python\python.exe scripts/exp105_staged.py --phase all`。',
        r'从零长训只重建报告：`C:\tool\python\python.exe scripts/exp105_staged.py --phase report`。']
    if rates:lines+=['','本轮含记录写盘的轨迹实测秒/环境步：'+'；'.join(f'{k}={v:.4f}' for k,v in rates.items())+'。']
    if projected:lines+=['',f"按阶段分开外推两种子完整流程约{projected['point_hours']:.2f}小时，初步范围{projected['low_hours']:.2f}–{projected['high_hours']:.2f}小时。随机模型与积压可能更慢，此范围不是完成承诺；正式入口按实际运行重新记录。"]
    lines+=['','## 研究决定与证据边界','',conclusion,
        '本轮没有增加新种子或搜索奖励，没有恢复同步三模块更新。只有一个成熟训练种子和一个fresh场景，不能证明跨初始化稳定或持续收敛。评价失败不能抹去已完成的参数学习；参数更新也不能代替性能成功。后继应按本轮完整新场景表现决定是否使用已经准备的从零入口，不自动启动另一轮局部诊断。',
        '',f"代码起点 `{p['base']}`；独立分支 `exp105-complete-alternating-learning`。完整账本与模型位于runs/results/EXP105/episodes和models，只留本机；轻量证据、图和报告推送GitHub。"]
    if (ROOT/'backup_receipt.json').exists():
        h=c.read(ROOT/'backup_receipt.json')['commit'];lines+=['',f'[已推送研究提交 {h}](https://github.com/makaka233/edge_full_joint/commit/{h})。']
    for f in sorted(figs.glob('*.png')):lines+=['',f'![{f.stem}](../../runs/results/EXP105/figures/{f.name})']
    (DOC/'AI_RESEARCH_REVIEW.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
