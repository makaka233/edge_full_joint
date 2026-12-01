"""Read-only report and unsmoothed scientific figures for EXP106."""
from pathlib import Path
from collections import Counter
import json
import numpy as np
from scripts import exp106_physics as x
c=x.c;ROOT=x.ROOT;DOC=Path('research/EXP106')


def md_table(z):
    out=['|策略|完成E2E ms|惩罚E2E ms|P99 ms|截尾/严重槽|变化/R/KEEP|holding|switch|initial|总费|',
         '|---|---:|---:|---:|---|---|---:|---:|---:|---:|']
    for name,m in z.items():
        out.append(f"|{name}|{m['task_e2e']*1000:.6f}|{m['task_penalized']*1000:.6f}|{m['p99']*1000:.6f}|{m['censored']}/{m['severe']}|{m['changes']}/{m['redeploy']}/{m['keep']}|{m['holding']:.9f}|{m['switch']:.9f}|{m['initial']:.9f}|{m['total']:.9f}|")
    return '\n'.join(out)


def plots(data):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
    groups=[('失败复现和冻结对照',['original','control.2h','control.frozen'], 'failure_controls'),
            ('同状态一次干预',['pair.K','pair.R'],'paired'),
            ('原Replay与修复训练',['original','repair'],'training'),
            ('新独立场景评价',['test.original','test.repair','test.2h'],'independent')]
    paths=[]
    for title,names,filename in groups:
        names=[n for n in names if n in data]
        if not names:continue
        fig,axes=plt.subplots(4,1,figsize=(11,12),sharex=True)
        for name in names:
            rows=data[name]['rows']
            if filename=='paired':rows=[r for r in rows if r['period']>=44]
            if filename=='failure_controls':rows=[r for r in rows if r['period']<=47]
            ps=[r['period'] for r in rows]
            for ax,key in zip(axes[:3],['reward_raw','e2e_penalized','backlog_out']):
                ax.plot(ps,[r[key]*(1000 if key=='e2e_penalized' else 1) for r in rows],label=name,lw=1)
            axes[3].step(ps,[r.get('t_action') or 0 for r in rows],where='mid',label=name)
        for ax,label in zip(axes,['原始Reward','惩罚E2E / ms','窗口末在途请求','动作：K=0 / R=1']):
            ax.set_ylabel(label);ax.grid(alpha=.25);ax.legend(fontsize=8)
        axes[-1].set_xlabel('环境步：每步24秒代表窗口，对应2宏观小时；普通前缀无额外尾部')
        fig.suptitle(title+'（全部原始点，无平滑、无裁剪）');fig.tight_layout()
        path=ROOT/f'figures/{filename}.png';fig.savefig(path,dpi=160);plt.close(fig);paths.append(str(path))
    if 'original' in data:
        fig,axes=plt.subplots(3,1,figsize=(11,10),sharex=True)
        for name in ['original','pair.K','pair.R','control.2h','control.frozen']:
            if name not in data:continue
            rows=[r for r in data[name]['rows'] if 40<=r['period']<=51]
            for node in (7,12):
                axes[0].plot([r['period'] for r in rows],[r['cpu'][node]['work_pending'] for r in rows],label=f'{name} 节点{node}')
                axes[1].plot([r['period'] for r in rows],[r['cpu'][node]['utilization'] for r in rows],label=f'{name} 节点{node}')
        rows=[r for r in data['original']['rows'] if r.get('q_centered')]
        axes[2].plot([r['period'] for r in rows],[r['q_centered'][1]-r['q_centered'][0] for r in rows],label='实际动作时Q_R−Q_K')
        for ax,label in zip(axes,['剩余CPU工作量','CPU利用率','Q差（原坐标）']):ax.set_ylabel(label);ax.legend(fontsize=7,ncol=2);ax.grid(alpha=.25)
        axes[-1].set_xlabel('环境步；节点编号按代码0起始；每步24秒代表窗口')
        fig.tight_layout();path=ROOT/'figures/cpu_and_Q.png';fig.savefig(path,dpi=160);plt.close(fig);paths.append(str(path))
    return paths


def report(p):
    data={f.stem:c.read(f) for f in (ROOT/'compact').glob('*.json')}
    decision=c.read(ROOT/'decision.json') if (ROOT/'decision.json').exists() else None
    status=c.read(ROOT/'progress.json').get('status') if (ROOT/'progress.json').exists() else 'registered'
    b=x.budget();sessions=x.rows_read(ROOT/'sessions.jsonl');wall=sum(s['seconds'] for s in sessions)
    jobs=x.rows_read(ROOT/'jobs.jsonl');compute=sum(j['seconds'] for j in jobs)
    checks={}
    if all('test.'+n in data for n in ('original','repair','2h')):
        for name in ('original','repair'):
            checks[name]=c.acceptance(data['test.'+name]['metrics'],data['test.2h']['metrics'])
        assert len(set(data['test.'+n]['trace_hash'] for n in ('original','repair','2h')))==1
    diagnosis={}
    for name,z in data.items():
        selected=[]
        for r in z['rows']:
            if 42<=r['period']<=51:
                counts=Counter({(k,n):v for k,n,v in r.get('dispatch_stage_node',[])})
                selected.append(dict(period=r['period'],action=r['t_action'],Q=r['q_centered'],backlog=r['backlog_out'],
                    CPU={str(n):r['cpu'][n] for n in (7,12)},stage_replicas=r.get('stage_replicas'),
                    actual_top_stage_node=[dict(stage=k,node=n,dispatch=v,replicas=r['stage_replicas'][k]) for (k,n),v in counts.most_common(12)],
                    focal_stage_counts=[dict(stage=k,node=n,dispatch=v,replicas=r['stage_replicas'][k]) for (k,n),v in counts.items() if n in (7,12)],
                    pressure=r.get('timing_audit')))
        diagnosis[name]=selected
    c.write(ROOT/'node_diagnosis.json',diagnosis)
    freeze=True
    for name in ('original.last','repair.last'):
        f=ROOT/f'models/{name}.pt'
        if f.exists():
            import torch
            z=torch.load(f,map_location='cpu',weights_only=False)
            freeze &= all(z['state']['hashes'][k]==p['source_hashes'][k] for k in ('D','S_online','S_target','baseline'))
    c.write(ROOT/'outcome.json',dict(status=status,decision=decision,independent_acceptance=checks,DS_frozen=freeze,budget=b))
    figures=plots(data)
    inherited='完整源检查点、两个D/S旧版本的1503条T经验和优化器/RNG均已核验；新经验另计。'
    if decision:
        head=f"失败复现与完整快照恢复核验通过。修复证据门槛{'满足' if decision['permit_single_repair'] else '不满足'}。"
        repair='已实施版本限定Replay采样，并保留原采样对照。' if 'repair' in data else '未实施修复；不能将缺少修复结果写成修复成功。'
    else:head='复现/证据判定尚未完整完成，不能开展或解释同状态因果结论。';repair='未取得独立修复结论。'
    supported=bool(checks.get('repair',{}).get('passed')) and 'repair' in data and data['repair']['metrics']['severe']==0 and data['repair']['metrics']['censored']==0
    text=f'''# EXP106：T部署保持失效的定向物理验证与修复

{head} {repair}

执行状态：**{status}**。新增物理尝试/完成 **{b['attempted']}/{b['completed']}**，D/S更新 **{b['D']}/{b['S']}**，T更新 **{b['T']}**，真实尾部 **{b['tail_completed']}秒**。监督运行活动{wall/60:.3f}分钟，串行子进程{compute/60:.3f}分钟；实现与审阅时间不混入物理吞吐。原EXP093、EXP100、EXP105输入保持只读。

独立修复验收：**{'获得支持' if supported else '未获得通过证据'}**。{'可以提出有预算的正式长训，不代表已收敛。' if supported else '本轮不建议据此启动两种子正式长训，也不追加同类诊断。'}

## 目标、来源与边界

D生成合法28×32部署，S选择逐请求阶段节点，T只选择K/R。work060保持32节点、28阶段、3500用户、Finish-PF/KKT和原链路分配。24秒是2宏观小时的代表窗口，168步不等于逐秒仿真14天请求。部署即时切换，旧已派发阶段保留节点；费用是原归一化资源代理，不含候选推理成本。

基准提交 `{p['base']}`；源为 `runs/results/EXP105/models/DS2.pt`，SHA256 `{p['inputs'][str(Path('runs/results/EXP105/models/DS2.pt'))]['sha256']}`。{inherited}
源T累计更新{p['source_counts']['T']}次；本轮新增与历史计数分开。D/S和价值基线不更新。T仍54维、γ=1、λ=1、原归一化目标与固定居中，8步边界真实更新；非终止边界不清队列、不增加尾部。

## 执行矩阵与可信恢复

计划959步，上限1000：47步历史复现，7步从真实p40快照恢复，16步同状态K/R，96步固定2h/冻结T前缀；若证据支持，再121步完成原Replay训练、168步单因素训练、504步新场景三组独立评价。未用预算不能补新点。普通前缀不尾部，正常在途不称终局失败。

旧EXP105没有失败p45的完整队列快照。本轮从完整DS2重放，与原46个已结算cohort和78次梯度记录核对，再独立加载包含真实环境、事件队列、回调闭包、请求、上下文及RNG的快照验证后续完整物理指纹。不能声称比对了不存在的历史队列文件。候选一次生成；配对第一动作后均KEEP，仅用于条件干预，不作为监督标签或在线择优。

## 物理结果

以下普通前缀表的完成统计观察到实际停止时刻，完整与普通前缀分开解释；跨策略主比较采用decision.json中的相同原截止cohort。prefix最后未成熟cohort未评分。

{md_table({n:z['metrics'] for n,z in data.items() if not n.startswith('test.') and n!='repeat'}) if data else '尚无完整结果。'}

### 新独立需求评价

{md_table({n:z['metrics'] for n,z in data.items() if n.startswith('test.')}) if checks else '尚无三组完整独立评价，不得认定修复通过。'}

评价真实完成时延分子除真实完成数；惩罚分子除全部到达数，保留截止截尾和晚完成。P99直接从请求样本计算。可靠性逐项比较，censor/drop/terminal不能相加。severe是原Reward≤−20，不是独立SLA。

'''
    if decision:
        k,r=decision['pair_new_cohorts']['K'],decision['pair_new_cohorts']['R']
        text+=f"同状态p45干预、45–51新到任务：K惩罚均值{k['penalty']*1000:.6f}ms，R为{r['penalty']*1000:.6f}ms；截尾{k['censored']}/{r['censored']}，严重槽{k['severe']}/{r['severe']}。此为8步采样中已成熟7个cohort的效果，不能称完整长期价值。旧cohort44独立重评分见decision.json。\n\n"
        text+=f"p45实际Q_K/Q_R={decision['Q45']}；原方式实际抽样中旧D/S版本经验占{decision['old_DS_sample_fraction']*100:.3f}%（{decision['old_DS_sample_draws']}/{decision['total_sample_draws']}）。这是可核验的分布错位证据，不能单独证明根因。\n\n"
        text+='同原截止cohort1–46对照：\n\n|策略|惩罚E2E ms|截尾|严重槽|\n|---|---:|---:|---:|\n'
        for n,m in decision['same_cohorts1_46'].items():text+=f"|{n}|{m['penalty']*1000:.6f}|{m['censored']}|{m['severe']}|\n"
    text+='''
## 唯一修复及解释限制

仅当预登记证据门槛通过时，试验按真实D/S版本限制T采样。旧1336条来自成熟EXP093 D/S，167条来自EXP104 A，均非当前DS2；原Replay全部保留，修复仅对当前DS2采集的转移均匀有放回抽样。小样本期重复抽样多，是此单因素方案的限制。没有重置优化器/target、改变Reward、网络、λ、物理或强制动作。原方式对照保留。

这能检验一种版本采样方案，不能将有效结果直接归因为“所有历史经验都无用”，也不能证明所有T问题都来自Replay。节点7/12采用代码0起始编号，实际调度选择、合法副本、阶段注入量与CPU服务/剩余工作见node_diagnosis.json及本地node_dispatch日志。局部满载只说明瓶颈位置，部署和S选择共同影响它。

## 原始图与证据

'''
    for f in figures:text+=f'![{Path(f).stem}](../../{f})\n\n'
    text+='''全部原始点保留，无平滑、删点或裁剪负峰；冻结评价曲线不是训练收敛曲线。完整账本在本地episodes/，完整状态在states/，梯度与索引在updates/，原始逐cohort信用在prefix/，请求和费用分子可重算。图、compact、协议和轻量证据提交Git；权重/完整账本不上传、不ZIP。

## 复现与下一步

在项目根目录执行：
```powershell
& C:\\tool\\python\\python.exe scripts/exp106_run.py --phase all
& C:\\tool\\python\\python.exe scripts/exp106_run.py --phase report
```
all跳过已完整核验的任务；失败不自动重跑，必须核对完整快照和累计预算。不能删除预算文件后重启。该入口不启动EXP105、从零长训或下一实验。

'''
    if checks:
        for n,a in checks.items():text+=f"{n}独立验收：{'通过' if a['passed'] else '未通过'}；完成均值相对2h {a['delay_pct']:+.6f}%，总费 {a['total_pct']:+.6f}%；逐项结果："+'、'.join(f"{k}={'满足' if v else '不满足'}" for k,v in a['checks'].items())+'。\n\n'
    text+='本轮区分机制复现、修复训练完成和独立性能通过；实现入口及模型参数变化不能代替后两项。缺失数据不补造；若工程停止，缺口见error.json与completion_receipt.json。\n'
    DOC.mkdir(parents=True,exist_ok=True);DOC.joinpath('AI_RESEARCH_REVIEW.md').write_text(text,encoding='utf8')
    c.write(ROOT/'completion_audit.json',dict(status=status,budget=b,independent_acceptance=checks,repair_supported=supported,
        figures=figures,DS_frozen=freeze,training_gradient_plan=668,planned_gs=959,hard_gs=1000))
