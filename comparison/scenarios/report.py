"""Only recorded physical results; missing/infeasible are not synthetic curves."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from . import environment as e
from .learning import SCHEMES,m

def setup():
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False,'font.size':9})


def joint_report():
    import gzip
    import json
    from .jobs import JOINT_ROOT

    root = JOINT_ROOT/'jobs'
    plan = e.read(JOINT_ROOT/'protocol.json')
    results = {}
    attempts = {}
    for name in plan['jobs']:
        receipt = root/f'{name}.receipt.json'
        journal = root/f'{name}.attempts.jsonl'
        if receipt.exists():
            results[name] = e.read(receipt)
        if journal.exists():
            changes = [json.loads(s) for s in journal.read_text(encoding='utf8').splitlines()]
            attempts[name] = {k:sum(r['phase']==k for r in changes) for k in ('start','end')}

    def episode(name):
        with gzip.open(root/f'{name}.episode.json.gz', 'rt', encoding='utf8') as file:
            return json.load(file)

    def rows(name):
        if name in results:
            return episode(name)['rows']
        with gzip.open(root/f'{name}.decisions.jsonl.gz','rt',encoding='utf8') as file:
            return [row['data'] for line in file if (row := json.loads(line))['kind']=='scored_period']

    comparisons = {}
    diagnostics = {}
    figures = JOINT_ROOT/'figures'
    figures.mkdir(exist_ok=True)
    for seed in (20261113, 20261117):
        group = comparisons[str(seed)] = {}
        fig, ax = plt.subplots(3, 1, figsize=(10,7), sharex=True)
        plotted = False
        for arm in ('A','B'):
            train = f'train.{seed}.{arm}'
            if train in attempts:
                r = rows(train)
                if r:
                    plotted = True
                    for axis, value in zip(ax, ('reward_raw','e2e_penalized','backlog_out')):
                        axis.plot([a['period'] for a in r],[(a[value]*1000 if value=='e2e_penalized' else a[value]) for a in r],
                                  label=arm,lw=.85,marker='.',ms=2)
                    ax[1].plot([a['period'] for a in r],[(a['e2e_completed'] or np.nan)*1000 for a in r],
                               label=arm+' completed by deadline',lw=.75,ls='--')
            adaptive = f'test.{seed}.{arm}.adaptive'
            fixed = f'test.{seed}.{arm}.2h'
            initial = f'initial.{seed}'
            if all(x in results for x in (adaptive,fixed,initial)):
                a,b,i = (results[x] for x in (adaptive,fixed,initial))
                assert a['external_step_hashes']==b['external_step_hashes']==i['external_step_hashes']
                assert a['before']==b['before']==results[train]['after'] and i['before']==results[train]['before']
                group[arm] = dict(against_fixed_EXP115=m.c.acceptance(a['metrics'],b['metrics']),
                    improvement_vs_initial=joint_improves(a['metrics'],i['metrics']))
            mean, sample = (f'diagnostic.{seed}.{arm}.{name}' for name in ('mean','sample'))
            if mean in results and sample in results:
                pair = [episode(name) for name in (mean,sample)]
                assert pair[0]['external_step_hashes']==pair[1]['external_step_hashes'] and pair[0]['before']==pair[1]['before']
                diagnostics[f'{seed}.{arm}'] = {label:dict(metrics=z['metrics'],layout=[{
                    k:r[k] for k in ('period','active_matrix','candidate_matrix','t_action','layout_age_hours','active_replicas',
                                    'ram_ssd_used','stage_available_cpu','backlog_out','cpu','wired')} for r in z['rows']])
                    for label,z in zip(('mean','sample'),pair)}
        if plotted:
            for axis,label in zip(ax, ('Raw Reward','E2E (ms)','Boundary backlog')):
                axis.set_ylabel(label); axis.legend(loc='upper right')
            ax[-1].set_xlabel('Physical GS'); fig.suptitle(f'EXP116_JOINT initialization {seed}')
            fig.tight_layout(); fig.savefig(figures/f'train.{seed}.png',dpi=140)
        plt.close(fig)
        a,b = (f'test.{seed}.{arm}.adaptive' for arm in ('A','B'))
        if a in results and b in results:
            aa,bb = results[a],results[b]
            assert aa['external_step_hashes']==bb['external_step_hashes']
            assert all(aa['before'][k]==bb['before'][k] for k in ('S_online','S_target','T','T_target'))
            group['B_improves_over_A'] = joint_improves(bb['metrics'],aa['metrics'])
    e.write(JOINT_ROOT/'summary.json',dict(source=plan['source'],complete=len(results)==len(plan['jobs']),
        budget=plan['physical_limit'],attempted=sum(a['start'] for a in attempts.values()),
        completed=sum(a['end'] for a in attempts.values()),jobs=results,attempts=attempts,
        pairs=comparisons,diagnostics=diagnostics))


def joint_improves(candidate, reference):
    return (candidate['reward_sum']>reference['reward_sum']
            and all(candidate[k]<reference[k] for k in ('task_e2e','task_penalized'))
            and all(candidate[k]<=reference[k] for k in ('p99','censored','dropped','terminal','severe')))

def raw_figure(z,path):
    rows=z['rows'];x=[r.get('gs') or r['period'] for r in rows]
    fig,ax=plt.subplots(4,1,figsize=(12,10),sharex=True)
    ax[0].plot(x,[r['reward_raw'] for r in rows],lw=.7,marker='.',ms=2);ax[0].set_ylabel('原始Reward')
    def mean(r):return 1000*r.get('true_completed_sum',0)/r['true_completed'] if r.get('true_completed') else np.nan
    ax[1].plot(x,[mean(r) for r in rows],label='真实完成',lw=.8)
    ax[1].plot(x,[r['e2e_penalized']*1000 for r in rows],label='惩罚',lw=.8);ax[1].set_ylabel('E2E(ms)');ax[1].legend()
    ax[2].plot(x,[r['lifecycle']['active_users'] for r in rows],label='活跃用户')
    for i in range(4):ax[2].plot(x,[r['lifecycle']['region_users'][i] for r in rows],lw=.7,label=f'区域{i}')
    ax[2].set_ylabel('人数');ax[2].legend(ncol=5)
    ax[3].plot(x,[r['backlog_out'] for r in rows],label='期末在途请求')
    ax[3].plot(x,[sum(n['work_pending'] for n in r['cpu']) for r in rows],label='CPU积压(CU)')
    ax[3].scatter(x,[int(r['active_matrix']!=r['old_matrix']) for r in rows],label='真实布局变化',s=5)
    ax[3].set_xlabel('本物理回合GS（24秒业务窗口／2小时宏观周期）');ax[3].legend()
    fig.suptitle(z['scheme_name']+'\n'+z['run']+'；工程烟测，非正式学习结论；回合边界不连线')
    fig.tight_layout();fig.savefig(path,dpi=130);plt.close(fig)

def scenario_figures(results,out,mode='engineering'):
    # Future formal results must carry mode; never mix retraining/generalization.
    for family in ('S1','S2','S3','S4','S5','S6','S7','S8'):
        groups=['S5-A','S5-B'] if family=='S5' else [family]
        fig,axs=plt.subplots(1,len(groups),figsize=(11 if len(groups)>1 else 8,4.5),squeeze=False)
        for ax,f in zip(axs[0],groups):
            any_data=False
            for scheme,d in SCHEMES.items():
                rr=[r for r in results if r.get('comparison_mode','engineering')==mode and r['scheme']==scheme and r['scenario_identity'].get('family')==f]
                if not rr:continue
                xx=[r['scenario_identity']['level'] for r in rr]
                if f=='S6':
                    audit=e.read(e.ROOT/'parameter_audit.json');xx=[next(q['mean_stage_cv'] for q in audit if q['family']==f and q['level']==v) for v in xx]
                ax.scatter(xx,[r['metrics']['task_e2e']*1000 for r in rr],label=d['name'],s=25);any_data=True
            ax.set_xlabel(e.levels()[f]['name']+('（实际平均CV）' if f=='S6' else ''));ax.set_ylabel('请求加权完成E2E(ms)')
            if any_data:ax.legend(fontsize=7)
            else:ax.text(.5,.5,'尚无正式评价数据',ha='center',transform=ax.transAxes)
        fig.suptitle(family+' — '+('工程烟测：未完成五方案正式比较' if mode=='engineering' else mode))
        fig.tight_layout();fig.savefig(out/f'{family}.{mode}.png',dpi=140);plt.close(fig)

def report(p):
    setup();out=e.ROOT/'figures';out.mkdir(parents=True,exist_ok=True)
    results=[]
    for f in (e.ROOT/'smoke').rglob('compact/*.json'):
        z=e.read(f)
        if 'rows' not in z or not z['rows']:continue
        results.append(z);raw_figure(z,out/(str(f.relative_to(e.ROOT)).replace('/','_').replace('\\','_').replace('.json','.png')))
    if results:scenario_figures(results,out)
    pre=e.read(e.ROOT/'preflight.json') if (e.ROOT/'preflight.json').exists() else {}
    stat=e.read(e.ROOT/'static.json') if (e.ROOT/'static.json').exists() else []
    receipt=e.read(e.ROOT/'smoke/receipt.json') if (e.ROOT/'smoke/receipt.json').exists() else {}
    lines=['# EXP116研究交接报告','',f"生成时间：{m.now().isoformat()}。基准EXP115：`{p['base_head']}`。",
        '', '**本轮为环境与训练工程验收，不是五方案正式性能或收敛验收。没有启动完整长训。**','',
        '## 研究边界与隔离','',
        'EXP114冻结配置、EXP115训练源码及原训练调用链均未修改。适配只在comparison/scenarios和exp116_compare入口启用；所有新状态位于EXP116。场景变化不写回原配置。进程内适配不得用多线程并发，独立实验应使用独立进程。',
        '旧模型只支持冻结跨场景评价；新三方案从随机参数构造。新增三方案的短训权重禁止作为正式从零起点。固定模型泛化与针对场景训练须分开登记、绘图。','',
        '## 五种方案','']
    for k,d in SCHEMES.items():lines.append(f"- {d['name']}（命令标识`{k}`）：学习{','.join(d['learn'])}；部署规则{d['cycle']}。")
    lines+=['','静态方案只在真实168步回合起点采样一个Gaussian部署动作，后续不再生成/执行候选。D与既有小价值基线在真实终点以全回合折扣实际Reward更新，S按原在线经验机制持续更新。此信用方式对齐静态物理语义，但单回合烟测不证明其长期学习效果。',
        '确定性调度直接复用LoadAwareHeuristic，只使用当前S观察；不创建S网络、优化器、target或Replay。T保留归一化效用、版本化Replay、DDQN目标与更新频率；归一化尺度只从本烟测D训练数据登记，不能用于正式结论。','',
        '## 八场景与参数生效','',f"零GS结果：{pre.get('passed','未完成')}，实际核验水平数：{pre.get('levels',0)}。详细前后数值见`runs/results/EXP116/parameter_audit.json`。",'']
    for f,d in e.levels().items():lines.append(f"- {f} {d['name']}：{d['levels']}；基准{d['baseline']}；单位{d['unit']}。")
    lines+=['','S3固定3500属于明确的人口控制场景；其物理资源恢复原基准，但不声称与EXP115波动用户计划相同。S4保存相同用户ID、活动区间、个人偏好，仅改变接入位置及由此产生的区域业务混合；sigma不是实际人数CV。S8更改真实LongDemandWorld振幅，保留原宏观初态和需求创新。',
        'S6保持服务总CPU量，聚合后的总量使用原始求和标识，避免浮点运算顺序造成假差异。S7只改变内部相邻消息，入口和末端不变。两者要求聚合方案同模型同请求的事件物理结果不变。',
        'S5-B是多租户可部署SSD逻辑预算，并非硬件SSD容量变化。RAM/SSD费用公式沿用原规则，预算进入容量分母。SSD硬约束较弱时如实报告。','',
        '## 整数规划','',
        '二值变量x[k,n]；每单元Σn x[k,n]≥1；每节点Σk RAM[k]x[k,n]≤RAM[n]、Σk SSD[k]x[k,n]≤SSD[n]。复用EXP113/114 scipy MILP求解器，目标最小总副本用于证明覆盖；不把这一证明矩阵当作学习策略副本配额。求解超时无解证书时记unknown，不冒充不可行。','',
        '|场景|水平|组织|结果|求解状态|','|---|---:|---|---|---:|']
    for s in stat:lines.append(f"|{s['family']}|{s['level']}|{s['organization']}|{s['status']}|{s['solver']['status']}|")
    lines+=['','完整矩阵、单节点适配阻碍、RAM/SSD独立与共同阻碍、剩余空间新增副本阻碍及区域覆盖见static.json。','',
        '## 真实执行与结果','',f"预算：{e.read(e.ROOT/'budget.json')}；预登记600GS，硬上限640GS。烟测完整结束：{receipt.get('complete',False)}。",'',
        '|运行|GS|真实更新|完成E2E ms|惩罚E2E ms|P99 ms|严重负峰|截尾|终局残留|总费用|',
        '|---|---:|---|---:|---:|---:|---:|---:|---:|---:|']
    for z in results:
        a=z['metrics'];lines.append(f"|{z['run']}|{len(z['rows'])}|{z['updates']}|{a['task_e2e']*1000:.4f}|{a['task_penalized']*1000:.4f}|{a['completed_p99']*1000:.4f}|{a['severe']}|{a['censored']}|{a['terminal']}|{a['total']:.6f}|")
    lines+=['','所有平均值保留请求分子分母。完整请求数据与物理快照只在本机。负峰、截尾及有限性能失败完整保留，不以此自动重试或重新挑选参数。原始逐点图位于runs/results/EXP116/figures，各独立物理回合分别绘图；八场景图中的点明确标为工程烟测，缺失方案不填示例数据。','',
        '## 完成程度与后续准入','',
        '必须分别判断场景接口、物理正确性、方案训练闭环与正式学习效果。当前未进行新三方案7056GS训练，未形成五方案正式八场景结果，不能声称哪种方案更好或收敛。',
        '下一轮应先登记新三方案两个种子的训练GS与D/S/T更新机会、静态D单次回合动作的样本数，以及全水平固定模型泛化和逐场景再训练的完整矩阵；不得看结果后挑水平。EXP115仅复用已核验last模型，best需要单独登记一致比较规则。','',
        '## 复现入口','',
        '从项目根目录运行；prepare/preflight/static/report不推进物理时间。smoke已完成时复用已提交任务，不重算。',
        '```powershell',
        'C:\\tool\\python\\python.exe scripts/exp116_compare.py --phase prepare',
        'C:\\tool\\python\\python.exe scripts/exp116_compare.py --phase preflight',
        'C:\\tool\\python\\python.exe scripts/exp116_compare.py --phase static',
        'C:\\tool\\python\\python.exe scripts/exp116_compare.py --phase smoke',
        'C:\\tool\\python\\python.exe scripts/exp116_compare.py --phase report',
        'C:\\tool\\python\\python.exe scripts/exp116_compare.py --phase execute --manifest research/EXP116/job_example.json',
        'C:\\tool\\python\\python.exe scripts/exp116_compare.py --phase pause',
        'C:\\tool\\python\\python.exe scripts/exp116_compare.py --phase resume --manifest research/EXP116/job_example.json',
        '```','',
        'execute/resume要求明确、封存的任务清单，不存在自动正式长训默认值。连续静态/T任务在保存的完整物理状态恢复；中断但未提交的短8步任务拒绝自动重跑，须核账。pause只在安全边界响应。',
        '比较物理接口与原训练隔离：environment.world显式接收family/level，原EXP115入口从不导入该模块。输出身份含有效运行时资源、计划和源码哈希。',
        'GitHub仅提交源码、轻量协议、参数证据、原始图与本报告，不上传权重/完整用户计划/请求账本/物理快照。最终提交凭据见archive_receipt.json。']
    doc=Path('research/EXP116/AI_RESEARCH_REVIEW.md');doc.parent.mkdir(exist_ok=True);doc.write_text('\n'.join(lines)+'\n',encoding='utf8')
    e.write(e.ROOT/'report_receipt.json',dict(report=str(doc),sha256=e.sha(doc),physical_results=len(results),at=m.now().isoformat()))
