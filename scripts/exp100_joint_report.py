"""Read-only plots and Chinese handoff for the EXP100 joint supplement."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('runs/results/EXP100_JOINT');DOC=Path('research/EXP100_JOINT')
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def write(p,z):
    from scripts.exp093_run import write as save
    save(p,z)
def merge(records):
    keys=('requests','completed','task_completed_sum','penalized_sum','changes','redeploy','noop','keep','bootstrap',
          'holding','initial','switch','total','censored','dropped','terminal','severe','reward_sum','utility')
    m={k:sum(z['metrics'][k] for z in records) for k in keys}
    m['task_e2e']=m['task_completed_sum']/m['completed'] if m['completed'] else None
    m['task_penalized']=m['penalized_sum']/m['requests'] if m['requests'] else None
    return m


def generate(p):
    ROOT.mkdir(parents=True,exist_ok=True);DOC.mkdir(parents=True,exist_ok=True)
    figures=ROOT/'figures';figures.mkdir(exist_ok=True)
    records=[read(f) for f in sorted((ROOT/'compact').glob('*.json'))]
    status=read(ROOT/'progress.json') if (ROOT/'progress.json').exists() else {'status':'registered'}
    budget=read(ROOT/'physical_budget.json') if (ROOT/'physical_budget.json').exists() else {}
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False})
    outcome={};tables=[]
    for seed in p['seeds']:
        train=sorted([z for z in records if z['case']['seed']==seed and z['train']],key=lambda z:z['case']['index'])
        val=sorted([z for z in records if z['case']['seed']==seed and z['case']['part']=='validation'],key=lambda z:z['counts']['episodes'])
        tests={label:sorted([z for z in records if z['case']['seed']==seed and z['case']['part']=='test' and z['run'].endswith('.'+label)],key=lambda z:z['case']['index']) for label in p['test_policies']}
        final=train[-1]['counts'] if train else dict(episodes=0,steps=0,D=0,baseline=0,S=0,T=0)
        result=dict(actual=final,tests_complete=all(len(z)==3 for z in tests.values()),validation_checkpoints=[z['counts']['episodes'] for z in val])
        if train:
            fig,axes=plt.subplots(3,1,figsize=(14,10),sharex=True)
            for z in train:
                offset=z['case']['index']*168;x=[offset+r['period'] for r in z['rows']]
                axes[0].plot(x,[r['reward_raw'] for r in z['rows']],lw=.55,color='tab:blue')
                axes[1].plot(x,[1000*r['true_completed_sum']/r['true_completed'] if r['true_completed'] else np.nan for r in z['rows']],lw=.55,color='tab:blue')
                axes[1].plot(x,[1000*r['e2e_penalized'] for r in z['rows']],lw=.5,color='tab:orange')
                axes[2].plot(x,[int(r['active_matrix']!=r['old_matrix'] and r['action']!='BOOTSTRAP') for r in z['rows']],'.',ms=2,color='tab:green')
                for ax in axes:ax.axvline(offset+1,lw=.4,color='gray',alpha=.3)
            axes[0].set_ylabel('原始 Reward（D原目标）');axes[1].set_ylabel('完成/惩罚 E2E / ms');axes[2].set_ylabel('实际矩阵变化');axes[2].set_xlabel('累计训练环境步')
            for ax in axes:ax.grid(alpha=.2)
            fig.suptitle(f'{seed} 从零联合训练：全部原始点，不平滑、不删负峰\n168步一个训练回合；每步24秒物理窗口代表2宏观小时')
            fig.tight_layout();fig.savefig(figures/f'{seed}.training_raw.png',dpi=150);plt.close(fig)
            fig,axes=plt.subplots(2,2,figsize=(12,7));x=[z['counts']['steps'] for z in train]
            for ax,k,label in zip(axes.flat,['reward_sum','utility','task_e2e','total'],['回合原始 Reward 累计','T归一化效用（λ=1）','请求加权完成 E2E / s','总资源费用代理']):
                ax.plot(x,[z['metrics'][k] for z in train],'o-',ms=3);ax.set_ylabel(label);ax.set_xlabel('累计训练环境步');ax.grid(alpha=.2)
            fig.suptitle('不同训练回合使用不同请求流；曲线变化不能单独证明收敛');fig.tight_layout();fig.savefig(figures/f'{seed}.episodes.png',dpi=150);plt.close(fig)
        if val:
            fig,axes=plt.subplots(2,2,figsize=(12,8));x=[z['counts']['steps'] for z in val]
            axes[0,0].plot(x,[z['metrics']['reward_sum'] for z in val],'o-');axes[0,0].set_ylabel('固定评价原始 Reward 累计')
            axes[0,1].plot(x,[z['metrics']['utility'] for z in val],'o-');axes[0,1].set_ylabel('固定评价 T 效用')
            for key,label in [('task_e2e','真实完成'),('task_penalized','全请求惩罚')]:axes[1,0].plot(x,[z['metrics'][key]*1000 for z in val],'o-',label=label)
            axes[1,0].legend();axes[1,0].set_ylabel('请求加权 E2E / ms')
            axes[1,1].plot(x,[z['metrics']['changes'] for z in val],'o-',label='实际变化');axes[1,1].plot(x,[z['metrics']['redeploy'] for z in val],'s--',label='R命令');axes[1,1].legend()
            for ax in axes.flat:ax.set_xlabel('累计训练环境步');ax.grid(alpha=.2)
            fig.suptitle(f'{seed} 同一固定评价场景；仅连接实际检查点，无探索/更新\n168步，24秒物理窗口/步，最终8秒结算')
            fig.tight_layout();fig.savefig(figures/f'{seed}.fixed_validation.png',dpi=150);plt.close(fig)
        if result['tests_complete']:
            assert all(len({tests[label][i]['trace_hash'] for label in p['test_policies']})==1 for i in range(3))
            summary={label:merge(z) for label,z in tests.items()};criteria={}
            for ref in ('2h','EXP093_2h'):
                a=summary['last'];b=summary[ref]
                latency=a['task_e2e']<=1.01*b['task_e2e'] and a['task_penalized']<=1.01*b['task_penalized']
                reliability=all(all(x['metrics'][k]<=y['metrics'][k] for k in ('censored','dropped','terminal','severe')) and x['metrics']['completion_rate']>=y['metrics']['completion_rate'] for x,y in zip(tests['last'],tests[ref]))
                cost=a['changes']<b['changes'] and a['switch']<b['switch'] and a['total']<=b['total']
                criteria[ref]=dict(latency=bool(latency),reliability=bool(reliability),cost=bool(cost),passed=bool(latency and reliability and cost))
            result.update(summary=summary,criteria=criteria,same_flow=True,
                relative_to_initial=dict(reward_improved=summary['last']['reward_sum']>summary['initial']['reward_sum'],
                  latency_improved=summary['last']['task_e2e']<summary['initial']['task_e2e'],
                  utility_improved=summary['last']['utility']>summary['initial']['utility']))
            fig,axes=plt.subplots(2,3,figsize=(15,8))
            for i in range(3):
                for row,k,label in [(0,'task_e2e','完成 E2E / s'),(1,'total','总费用代理')]:
                    ax=axes[row,i];ax.bar(p['test_policies'],[tests[z][i]['metrics'][k] for z in p['test_policies']]);ax.tick_params(axis='x',rotation=45);ax.set_ylabel(label);ax.set_title(f'独立测试场景{i}');ax.grid(axis='y',alpha=.2)
            fig.suptitle(f'{seed} 冻结模型独立评价，168×24秒物理窗口+8秒tail');fig.tight_layout();fig.savefig(figures/f'{seed}.tests.png',dpi=150);plt.close(fig)
        outcome[str(seed)]=result
        tables.append((seed,val,tests,train))
    write(ROOT/'outcome.json',dict(status=status['status'],seeds=outcome,physical=budget))
    write(ROOT/'completion_audit.json',dict(status=status['status'],seeds={s:dict(actual=z['actual'],test_complete=z['tests_complete']) for s,z in outcome.items()},physical=budget))
    lines=['# EXP100补充实验：从随机初始化开始的D/S/T联合训练','',f"执行状态：**{status['status']}**。本报告只统计已完整保存的训练和评价，不将尚未完成的任务当作成功。",'',
      '本轮目标是让部署D、调度S、时机T在同一持续物理环境中共同学习，在低任务时延与可靠性得到维持的条件下减少部署和资源费用。旧EXP100冻结D/S的结果只读保留，本补充实验使用独立模型、随机键、分支与输出目录。','',
      '## 方法、来源与限制','',
      f"代码基线为{p['base']}，分支{p['branch']}。D/S/T及原有小型价值基线重新初始化，所有优化器和回放为空。成熟权重只允许在最终EXP093_2h基准评价中加载，不用于训练初始化。work060、32节点、28阶段、3500用户及原Finish-PF/KKT、链路竞争、费用、截止与失败规则保留。",'',
      '每个回合168步，每步24秒物理代表窗口对应2宏观小时，末尾8秒有限结算。每8步更新，队列、部署、在途任务不断开；这不是逐秒模拟14天全部请求。D仍为EXP093结构化Gaussian actor（σ=.5、Adam .003），原有价值基线仅其33参数value头训练，保持原冻结hidden与动作无关EMA校准；没有新增价值网络。为跨批次后果，D使用真实已结算回报加原基线的后续价值估计，不能视为已观察到完整未来。', '',
      'D保持原始period_mean目标及γ=.99：因果回报为首步−C、中间−C−上批延迟费用/.99、末步再补当前cohort，逐轨迹验证折扣回报恒等。S保持原阶段奖励、带动作掩码DDQN和资源先验；batch128、Replay25000、经验年龄128、每步最多8次更新集中于8步批次后。', '',
      'T保持EXP100归一化效用−C/C0−P/P0，P为全请求惩罚分子，固定λ=1、γ=1和54维有限剩余时域输入。C0/P0只读继承EXP100从EXP093训练日志计算的尺度，不从新验证/测试拟合。T Adam3e-4、batch64、Replay20000、Huber、clip5、每64次更新同步target。D与T目标并不相同，本实验是原算法的共同交互学习，不声称严格优化一个统一标量。', '',
      '每步只抽样一次D候选，T只能KEEP/R；KEEP候选没有被提交，但影响T观测与动作，因此其真实采样log-prob仍参与策略梯度。8步边界不提前生成候选；最后一条T转移等下一步由更新后的D实际生成候选后才补齐next_obs。回合末的T转移是真正终止。', '',
      f"C0={p['scales']['C0']}，P0={p['scales']['P0']}，固定b0={p['scales']['b0']}。训练和评价分别保存原Reward、D因果回报、T效用及真实请求分子分母。固定参考尺度和加权效用不构成1%时延约束保证。S原阶段奖励也不冒充系统回报。",'',
      '## 规模与实际进度','',
      '无墙钟截止，原08:00限制已由本次用户授权解除。固定规模为两个种子各30回合、5040训练步，D/原基线各630更新，S最多40320更新，T预期9836更新（经验预热及候选延迟入池不补做）。固定验证每种子0/5/10/15/20/25/30回合，共14条；独立测试3场景×6策略×2种子，共36条。总计划18552物理步，含72步丢弃烟测；110条完整回合，880秒tail。不是无限训练或自动参数搜索。','',
      '|种子|完成训练回合|训练环境步|D|原基线|S|T|独立测试完整|','|---|---:|---:|---:|---:|---:|---:|---|']
    for seed,z in outcome.items():
        c=z['actual'];lines.append(f"|{seed}|{c['episodes']}/30|{c['steps']}|{c['D']}|{c['baseline']}|{c['S']}|{c['T']}|{z['tests_complete']}|")
    if (ROOT/'smoke.json').exists():
        z=read(ROOT/'smoke.json');lines+=['',f"独立烟测通过={z['passed']}：72步非终止连续运行，真实D/S/T更新{z['result']['counts']['D']}/{z['result']['counts']['S']}/{z['result']['counts']['T']}；模型发生变化，实际文件恢复和下一次采样状态核验通过，烟测模型/Replay不进入正式训练。"]
    lines+=['','## 固定评价、独立测试与验收','',
       '三个测试场景按真实请求分子/分母重新汇总。与同模型2h对照解释T作用；与原成熟EXP093_2h对照检验系统是否保持既有性能。主标准为两项平均时延≤1.01倍、逐场景censor/drop/terminal/severe不增加且完成率不降低、合计变化/switch严格减少且总费不增；P99完整显示，不临时加入新门槛。','']
    for seed,vals,tests,train in tables:
        lines += [f'### 种子{seed}','', '|记录|原Reward累计|T效用|完成/惩罚ms|完成P99/惩罚P99 ms|到达/完成|截尾/drop/终残/severe|KEEP/R/变化|初始/持有/后续switch/总费|', '|---|---:|---:|---|---|---|---|---|---|']
        for z in vals+[x for label in p['test_policies'] for x in tests[label]]:
            m=z['metrics'];lines.append(f"|{z['run']}|{m['reward_sum']:.5f}|{m['utility']:.6f}|{m['task_e2e']*1000:.4f}/{m['task_penalized']*1000:.4f}|{m['completed_p99']*1000:.4f}/{m['p99']*1000:.4f}|{m['requests']}/{m['completed']}|{m['censored']}/{m['dropped']}/{m['terminal']}/{m['severe']}|{m['keep']}/{m['redeploy']}/{m['changes']}|{m['initial']:.5f}/{m['holding']:.5f}/{m['switch']:.5f}/{m['total']:.5f}|")
        z=outcome[str(seed)]
        if z['tests_complete']:
            lines+=['','|策略|合并完成/惩罚ms|实际变化|后续switch|总费|','|---|---|---:|---:|---:|']
            for label,m in z['summary'].items():lines.append(f"|{label}|{m['task_e2e']*1000:.4f}/{m['task_penalized']*1000:.4f}|{m['changes']}|{m['switch']:.6f}|{m['total']:.6f}|")
            for ref,j in z['criteria'].items():lines+=['',f"对{ref}：时延={j['latency']}、可靠性={j['reliability']}、费用/变化={j['cost']}，完整通过={j['passed']}。"]
            a=z['relative_to_initial'];lines+=['',f"last相对随机初始化：原Reward改善={a['reward_improved']}，T效用改善={a['utility_improved']}，完成时延下降={a['latency_improved']}。学习发生、回报改善与任务验收分别判断。"]
            for t in tests['last']:
                m=t['metrics'];h=m['holding_intervals'];lines += [f"{t['run']}：完整保持{h['complete_count']}段，均值/最长{h['mean']}/{h['maximum']}小时，≥24h共{h['ge24']}段；末段右删失{h['right_censored_hours']}小时。最差Reward={m['worst_reward']}（p{m['worst_period']}），KEEP/R={m['keep']}/{m['redeploy']}。"]
        else:lines+=['','独立测试尚未完整，不能报告研究验收通过或收敛。']
        lines+=['']
    lines+=['## 运行、恢复和证据','',f'实际累计台账：{json.dumps(budget,ensure_ascii=False)}。失败/重试不会从物理台账删除；正式梯度与工程梯度分列。', '',
      '一键运行或从完整回合恢复：`C:\tool\python\python.exe scripts/exp100_joint.py --phase all`。只重建报告：`--phase report`。请求在当前完整回合后暂停：`--phase pause`。运行锁避免重复任务，错误即保存证据并退出，不自行重试或变更算法。恢复前需保留协议与依赖身份；故障中的未提交回合只能从上一个完整检查点重演，失败物理/更新记录保留，不能假称任意中断无损。', '',
      '每种子仅长期保留last与best完整状态；initial通过登记种子重建并验证指纹。best只按固定验证T效用选择，主测试统一使用30回合last。原始完整账本在episodes/，中途证据prefix/，紧凑逐步数据compact/，梯度日志updates/，进度progress.json和worker_progress.json；完成回执final_receipt.json。', '',
      '全部原始曲线保留，不裁负峰。训练回合外生请求不同，其曲线不能直接证明收敛；固定验证只有单一场景，各训练种子分别展示，不虚构误差带。两个种子仍不足以证明普遍稳定。总资源费用为代理，不包括D候选推理开销；每步D调用及耗时另存。', '',
      '本轮不会自动启动后续实验。若三模块均有真实更新但性能下降，仍报告失败；若相对初始化有学习收益且固定成熟基准下满足任务要求，再讨论联合训练有效性。不能用单个best替代统一last的负结果。','']
    if (ROOT/'error.json').exists():lines+=['实际停止原因：','```',read(ROOT/'error.json')['trace'],'```','']
    for f in sorted(figures.glob('*.png')):lines += [f'![{f.name}](../../runs/results/EXP100_JOINT/figures/{f.name})','']
    lines += ['代码、协议、compact、图和报告推送独立分支；权重与完整大账本留本机，不上传模型、不ZIP。提交见backup_receipt.json。','']
    (DOC/'AI_RESEARCH_REVIEW.md').write_text('\n'.join(lines),encoding='utf8')
