"""Read-only complete handoff, including partial and negative research results."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scripts import exp093_run as r
ROOT=Path('runs/results/EXP099');DOC=Path('research/EXP099')
def aggregate(items):
    ms=[x['metrics'] for x in items];n=sum(m['requests'] for m in ms);nc=sum(m['completed'] for m in ms)
    return dict(requests=n,completed=nc,completed_e2e=sum(m['task_completed_sum'] for m in ms)/nc if nc else None,
        penalty_e2e=sum(m['penalized_sum'] for m in ms)/n if n else None,
        **{k:sum(m[k] for m in ms) for k in ['reward_train_sum','reward_raw_original_sum','total','initial','holding','switch','changes','redeploy','noop','keep','censored','dropped','terminal','severe']})
def report(p):
    figures=ROOT/'figures';figures.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False})
    outcomes={};manifests={};progress=r.read(ROOT/'progress.json') if (ROOT/'progress.json').exists() else {}
    text=['# EXP099：短批次持续D/S/T联合训练','',
        '本报告区分工程完成、实际训练和研究验收。运行尚未结束时，下面仅包含已完整保存回合，不把部分记录当完成。', '',
        '目标：在请求平均时延与可靠性基本持平的前提下减少无益部署及资源费用。D每步生成一张合法28×32完整矩阵；T自主选择KEEP/REDEPLOY；S逐请求逐阶段调度。所有模块由随机参数和空优化器、空经验池开始，没有导入成熟模型。', '',
        '## 基线审核和算法','',
        'EXP081/093采用8步完整回合的结构化Gaussian D、旧Gate的12→32→1价值路径、Huber价值损失及优势EMA控制变量；S原阶段DDQN按真实完成经验学习。EXP088每8步进行2次T更新。EXP094—097改为完整168步采集后的集中更新。EXP098修订其实已经每8步更新，本轮撤销的是其17036维输入、1092481参数独立V，并接回旧小价值路径，不将频率恢复夸大为此前完全不存在。详细代码函数、远程SHA和适配见PROTOCOL.md及protocol.json。', '',
        '本轮小价值路径449参数，12维动作前macro_state；hidden/value均可训练，旧policy头不参与动作。非终止8步用更新前V bootstrap，真正168步末结算后才为0。D的Gaussian样本、log概率、原优势与EMA控制变量均留档；KEEP候选影响T，故保留其联合策略样本，但不声称候选已执行或伪造反事实回报。12维摘要充分性和价值精度未经证明，多策略同时变化也没有收敛保证。', '',
        'D每8步一次更新，lr3e-4、sigma.5、clip5；价值基线lr.001、Huber、clip5。S保留原masked Dueling Double DQN及资源先验，lr3e-4、gamma.99、tau.01、batch128、回放25000、年龄128步，每步最多8次更新，批末执行。T为54→32→16二动作Dueling Double DQN，lr3e-4、batch64、回放20000、Huber、clip5，gamma1，每批最多2次更新、每64真实更新同步target。S/T探索分别.25→.05/.5→.05，前2520训练步线性下降；评价均为0。', '',
        '## 环境、奖励与物理连续性','',
        f"保留work060、32节点、28阶段、3500用户、原Finish-PF/KKT/链路竞争与即时布局切换。每24秒物理窗口代表2小时需求，168步代表14天抽象；不是现实14天请求量的逐秒仿真。仅真正回合末有8秒tail，训练批次不清队列。固定N_ref={p['N_ref']:.12f}请求/环境步，已核对需求分布代码/配置与EXP098参考量来源相同，未使用验证/测试调参。", '',
        '新回报=−10P_t/N_ref−C_t。在线首步只释放费用，中间释放上一批到达请求在原截止下的惩罚分子，真正末步释放最后两批；每回合唯一释放和总量恒等式由实际执行断言。D价值/actor与T使用同一实际因果奖励；S阶段奖励保持原样。旧环境period_mean Reward单独保留，不混作新目标。固定尺度总惩罚不是随机分母P/N的逐回合精确等价，也不是成本约束优化。', '',
        '## 实际状态和研究判断','']
    total_steps=0;formal_updates={k:0 for k in ['D','V','S','T']};complete_seeds=0
    for seed in p['seeds']:
        root=ROOT/f'seed{seed}';files=sorted((root/'compact').glob('*.json'));data=[r.read(f) for f in files]
        train=sorted([x for x in data if x['train']],key=lambda x:x['training_steps']);val=sorted([x for x in data if x['run'].startswith('validation')],key=lambda x:x['training_steps'])
        test=[x for x in data if x['run'].startswith('test.')];budget=r.read(root/'physical_budget.json') if (root/'physical_budget.json').exists() else {}
        updates=train[-1]['updates_after'] if train else dict(D=0,V=0,S=0,T=0)
        steps=len(train)*168;total_steps+=steps
        for k in updates:formal_updates[k]+=updates[k]
        smoke=r.read(root/'smoke.json') if (root/'smoke.json').exists() else None
        integrity=[]
        for v in data:
            rr=v['rows'];error=sum(z['reward_train'] for z in rr)+10*sum(z['penalized_delay_sum'] for z in rr)/p['N_ref']+v['metrics']['total']
            integrity.append(dict(run=v['run'],reward_error=error,unique_credit=sorted(i for z in rr for i in z['released_cohorts'])==list(range(1,169)),evaluation_frozen=None if v['train'] else v['initial_hashes']==v['final_hashes']))
        r.write(root/'reward_audit.json',integrity)
        grouped={policy:sorted([x for x in test if x['run'].endswith('.'+policy)],key=lambda x:x['case']['index']) for policy in p['policies']}
        summary={policy:aggregate(v) for policy,v in grouped.items() if v}
        flows=all(len({x['trace_hash'] for x in test if x['case']['index']==i})<=1 for i in range(3))
        passed=None;reliability=None;latency=None;cost=None
        if len(test)==15:
            a,b=summary['last'],summary['last_2h'];latency=a['completed_e2e']<=1.01*b['completed_e2e'] and a['penalty_e2e']<=1.01*b['penalty_e2e']
            reliability=all(all(x['metrics'][k]<=y['metrics'][k] for k in ('censored','dropped','terminal','severe')) and x['metrics']['completion_rate']>=y['metrics']['completion_rate'] for x,y in zip(grouped['last'],grouped['last_2h']))
            cost=a['changes']<b['changes'] and a['switch']<b['switch'] and a['total']<=b['total'];passed=bool(flows and latency and reliability and cost)
            if len(train)==30:complete_seeds+=1
        outcomes[str(seed)]=dict(training_episodes=len(train),training_steps=steps,updates=updates,test_episodes=len(test),same_test_flow=flows,latency_pass=latency,reliability_pass=reliability,cost_pass=cost,final_pass=passed,aggregate=summary,physical_budget=budget)
        text += [f'### 初始化种子{seed}', '',f"正式训练{len(train)}/30回合、{steps}/5040步；D/价值基线/S/T更新{updates['D']}/{updates['V']}/{updates['S']}/{updates['T']}。完整固定评价{len(val)}次，独立测试{len(test)}/15次。主要求通过={passed}（未完成时为None）。",'']
        if smoke:text += [f"72步非终止烟测完成，副本更新{smoke['updates']}，无额外tail，pending T和物理队列保留；副本丢弃，正式初始化重新建立。烟测墙钟{smoke['seconds']:.3f}秒。",'']
        if len(val)>1:
            a,b=val[0]['metrics'],val[-1]['metrics']
            text += [f"同流固定评价初始→当前last：新回报{a['reward_train_sum']:.6f}→{b['reward_train_sum']:.6f}，真实完成均值{1000*a['task_e2e']:.4f}→{1000*b['task_e2e']:.4f}ms，惩罚均值{1000*a['task_penalized']:.4f}→{1000*b['task_penalized']:.4f}ms；总费{a['total']:.6f}→{b['total']:.6f}，KEEP {a['keep']}→{b['keep']}。",'']
            text += [f"固定验证回报提高：{b['reward_train_sum']>a['reward_train_sum']}；两种请求时延均下降：{b['task_e2e']<a['task_e2e'] and b['task_penalized']<a['task_penalized']}；后续switch减少：{b['switch']<a['switch']}；总费降低：{b['total']<a['total']}。这些判断分别成立，不能互相替代。",'']
            if b['keep']==0:text += ['当前固定评价T全部REDEPLOY，未学出KEEP行为；即使时延下降也不称保持目标成功。','']
            elif b['redeploy']==0:text += ['当前固定评价T全部KEEP；需看与2h/24h的真实性能费用比较，不能把单动作自动判为实现错误或自适应成功。','']
            else:text += ['当前固定评价两种动作均出现；这只是自主选择证据，是否有用仍以独立物理指标与强基线比较判断。','']
            tail=[x['metrics']['reward_train_sum'] for x in val[-3:]]
            text += [f"末三个已到达固定检查点回报：{tail}。保留全部检查点，当前不以loss、单个best或单种子曲线宣布收敛。",'']
        for label,items in [('固定评价',val),('独立测试',test)]:
            text += [f'**{label}全部结果**','', '|记录|训练步|新回报|旧回报|完成/惩罚E2E ms|完成/到达|截尾/drop/末残留/severe|R/变化/no-op/KEEP|初始/持有/后续switch/总费|','|---|---:|---:|---:|---|---|---|---|---|']
            for x in items:
                m=x['metrics'];text.append(f"|{x['run']}|{x['training_steps']}|{m['reward_train_sum']:.5f}|{m['reward_raw_original_sum']:.5f}|{1000*m['task_e2e']:.4f}/{1000*m['task_penalized']:.4f}|{m['completed']}/{m['requests']}|{m['censored']}/{m['dropped']}/{m['terminal']}/{m['severe']}|{m['redeploy']}/{m['changes']}/{m['noop']}/{m['keep']}|{m['initial']:.5f}/{m['holding']:.5f}/{m['switch']:.5f}/{m['total']:.5f}|")
            text+=['']
        if summary:
            text += ['**独立测试按请求分子/分母汇总（不是回合均值平均）**','','|策略|完成/惩罚E2E ms|总费|变化|后续switch|KEEP|','|---|---|---:|---:|---:|---:|']
            for name,m in summary.items():text.append(f"|{name}|{1000*m['completed_e2e']:.4f}/{1000*m['penalty_e2e']:.4f}|{m['total']:.5f}|{m['changes']}|{m['switch']:.5f}|{m['keep']}|")
            text += ['',f'同流={flows}；1%时延={latency}；逐场景可靠性={reliability}；合计费用及部署节省={cost}。','']
        for x in grouped.get('last',[]):
            m=x['metrics'];h=m['holding_intervals']
            text += [f"{x['run']}：P95/P99={m['p95']*1000:.3f}/{m['p99']*1000:.3f}ms；最差旧Reward={m['worst_reward']:.5f}（步{m['worst_period']}）。完整保持{h['complete_count']}段，均值{h['mean']}小时，最长{h['maximum']}小时，≥24h {h['ge24']}段；右删失{h['right_censored_hours']}小时。候选仍调用168次，解码{m['candidate_seconds']:.3f}秒。"]
        if train:
            fig,axes=plt.subplots(3,1,figsize=(12,10),sharex=True)
            for j,x in enumerate(train):
                rr=x['rows'];xx=[z['training_step'] for z in rr]
                axes[0].plot(xx,[z['reward_train'] for z in rr],lw=.55,color='tab:blue')
                axes[1].plot(xx,[z['reward_raw_original'] for z in rr],lw=.55,color='tab:orange')
                axes[2].plot(xx,[1000*z['penalized_delay_sum']/z['requests_arrived'] if z['requests_arrived'] else np.nan for z in rr],lw=.55)
                for ax in axes:
                    if j:ax.axvline(j*168+.5,color='gray',ls=':',alpha=.4)
            for ax,lab in zip(axes,['实际因果训练奖励','旧环境Reward','逐步请求惩罚均值 ms']):ax.set_ylabel(lab);ax.grid(alpha=.2)
            axes[-1].set_xlabel('累计训练环境步；每168步新回合，每步24秒物理窗口对应2小时宏观需求')
            fig.suptitle(f'{seed} 原始训练记录（不平滑，不表示跨回合难度相同）');fig.tight_layout();fig.savefig(figures/f'{seed}.training.png',dpi=140);plt.close(fig)
            fig,axes=plt.subplots(3,1,figsize=(11,9),sharex=True);xx=[x['training_steps'] for x in train]
            for key in ['keep','redeploy','changes']:axes[0].plot(xx,[x['metrics'][key] for x in train],label=key)
            for key in ['holding','switch','total']:axes[1].plot(xx,[x['metrics'][key] for x in train],label=key)
            axes[2].plot(xx,[x['metrics']['holding_intervals']['maximum'] or 0 for x in train],label='完整保持最长小时')
            axes[2].plot(xx,[x['metrics']['holding_intervals']['right_censored_hours'] for x in train],label='末段右删失小时')
            for ax in axes:ax.legend();ax.grid(alpha=.2)
            axes[-1].set_xlabel('累计训练环境步（168步/回合）');fig.suptitle(f'{seed} 部署动作、真实变化与费用');fig.tight_layout();fig.savefig(figures/f'{seed}.behavior.png',dpi=140);plt.close(fig)
        if val:
            fig,axes=plt.subplots(3,1,figsize=(11,9),sharex=True);xx=[x['training_steps'] for x in val]
            axes[0].plot(xx,[x['metrics']['reward_train_sum'] for x in val],'o-',label='新回报')
            for k in ['task_e2e','task_penalized']:axes[1].plot(xx,[1000*x['metrics'][k] for x in val],'o-',label=k)
            axes[2].plot(xx,[x['metrics']['total'] for x in val],'o-',label='总资源费用')
            for ax in axes:ax.legend();ax.grid(alpha=.2)
            axes[-1].set_xlabel('累计训练环境步；评价同一168步请求流');fig.suptitle(f'{seed} 固定验证（真实检查点，无平滑）');fig.tight_layout();fig.savefig(figures/f'{seed}.validation.png',dpi=140);plt.close(fig)
        for name in ('training','validation','behavior'):
            f=figures/f'{seed}.{name}.png'
            if f.exists():text += ['',f'![{name}](../../runs/results/EXP099/figures/{f.name})','']
        manifests[str(seed)]={str(f):dict(bytes=f.stat().st_size,sha256=r.digest(f)) for f in [root/'last.pt',root/'best.pt',*(root/'episodes').glob('*.json')] if f.exists()}
    text += ['## 验收边界、预算与继续研究','',
        f"实际状态：{progress.get('status','准备中')}；已用本轮活动秒数{progress.get('elapsed_seconds',0):.3f}，硬截止{p['deadline']}；此前累计约{p['previous_project_seconds']:.3f}秒保留，用户已明确用本次08:00截止替代此前上限。完整完成训练和测试的种子{complete_seeds}/2。物理与梯度尝试见各种子physical_budget.json，烟测与正式更新分开，失败前缀亦计入。", '',
        '所有训练回合、负峰和失败保留；不同回合回报升降不能单独解释为学习。需结合固定验证多点与独立测试判断改善和趋稳；单个好检查点不替换last。T单一动作时只报告Q值、探索率和行为，不强制动作。全KEEP若性能好也是有效基线，但不能只靠探索时出现两动作宣称学会时机。截尾、晚完成、末残留可能重叠，不相加为新失败数；severe仍为旧Reward≤−20的诊断量。', '',
        '当前完整结果不足时，不宣布最终1%要求或KEEP目标通过。完整后若同流回报/请求时延改善且可靠性、费用和保持行为均获得支持，可作为后续有预算联合模型验证依据；若单动作持续或费用不降，保留负结果，先依据已记录信用与Q差确定问题，不自动增加算法或超参搜索。', '',
        '## 复现和文件','',
        '`C:\\tool\\python\\python.exe scripts/exp099_run.py --phase all`：运行或完整回合边界恢复；`--phase report`仅重建报告。截止时间与消耗不会因重启清零，不支持中途队列状态的无损恢复。',
        'protocol.json保存全部场景键、配置、源码SHA和预算。每种子initialization.json、smoke.json、reward_audit.json、updates.jsonl、reward_updates.jsonl、compact/*.json提供轻量证据；episodes/*.json和last/best权重保留本机，local_manifest.json记录大小及SHA256。GitHub仅备份源码/协议/compact/图/报告，不上传权重、不ZIP。',
        f"Git基准与审核分支：{p['sources']}；最新备份回执见runs/results/EXP099/backup_receipt.json。",'']
    r.write(ROOT/'outcome.json',outcomes);r.write(ROOT/'local_manifest.json',manifests)
    text[2]=f"执行状态：{progress.get('status','准备中')}。完整30回合训练及15条测试完成{complete_seeds}/2种子；实际正式训练合计{total_steps}步，D/价值基线/S/T更新{formal_updates['D']}/{formal_updates['V']}/{formal_updates['S']}/{formal_updates['T']}。工程实现、学习改善和最终要求通过分别在下文判定；未执行项明确保留。"
    r.write(ROOT/'completion_audit.json',dict(at=r.now(),completed_seeds=complete_seeds,formal_steps=total_steps,formal_updates=formal_updates,outcomes=outcomes,progress=progress))
    (DOC/'AI_RESEARCH_REVIEW.md').write_text('\n'.join(text)+'\n',encoding='utf8')
