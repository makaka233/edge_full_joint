"""EXP101 evidence report; no simulation and no optimization."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path('runs/results/EXP101');DOC=Path('research/EXP101')
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def generate(p):
    from scripts.exp093_run import write
    figdir=ROOT/'figures';figdir.mkdir(parents=True,exist_ok=True);DOC.mkdir(parents=True,exist_ok=True)
    records=[read(f) for f in sorted((ROOT/'compact').glob('*.json'))]
    audit=read(ROOT/'historical_audit.json') if (ROOT/'historical_audit.json').exists() else {}
    pairs=read(ROOT/'same_state_objective_orders.json') if (ROOT/'same_state_objective_orders.json').exists() else []
    status=read(ROOT/'progress.json') if (ROOT/'progress.json').exists() else {'status':'registered'}
    budget=read(ROOT/'physical_budget.json') if (ROOT/'physical_budget.json').exists() else {}
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False})
    def save(fig,name):fig.tight_layout();fig.savefig(figdir/name,dpi=150);plt.close(fig)
    crosses={};controlled={}
    for seed in p['seeds']:
        cross=[z for z in records if z['case']['seed']==seed and z['case']['part']=='cross']
        train=[z for z in records if z['case']['seed']==seed and z['train']]
        val=[z for z in records if z['case']['seed']==seed and z['case']['part']=='validation']
        if str(seed) in audit:
            h=audit[str(seed)];old=h['original_fixed']
            newer=[read(f) for f in sorted(Path('runs/results/EXP100_JOINT/compact').glob(f'validation.{seed}.*.json'))]
            newer.sort(key=lambda z:z['counts']['steps'])
            fig,ax=plt.subplots(1,2,figsize=(12,4.8))
            ax[0].plot([x['gs'] for x in old],[x['reward'] for x in old],'o-',label='EXP093：4个8步评价场景')
            ax[0].plot([x['counts']['steps'] for x in newer],[x['metrics']['reward'] for x in newer],'s-',label='EXP100联合：1个168步评价场景')
            ax[1].plot([x['gs'] for x in old],[1000*x['task_e2e'] for x in old],'o-',label='EXP093')
            ax[1].plot([x['counts']['steps'] for x in newer],[1000*x['metrics']['task_e2e'] for x in newer],'s-',label='EXP100联合')
            for a in ax:a.legend();a.set_xlabel('累计训练环境步');a.grid(alpha=.2)
            ax[0].set_ylabel('原始Reward / 步');ax[1].set_ylabel('请求加权完成E2E / ms')
            fig.suptitle(f'{seed} 历史固定评价：不同请求流与训练/评价协议，不是同流因果对照')
            save(fig,f'{seed}.historical_fixed.png')
            q=h['Q'];fig,ax=plt.subplots(2,1,figsize=(13,6),sharex=True)
            ax[0].plot([v['step'] for v in q],[v['delta'] for v in q],lw=.6);ax[0].axhline(0,color='gray');ax[0].set_ylabel('采集时 q(R)−q(K)')
            summaries=h['joint_train'];ax[1].plot([z['counts']['steps'] for z in summaries],[z['metrics']['keep']/167 for z in summaries],'o-',label='实际KEEP比例（含探索）')
            ax[1].legend();ax[1].set_ylabel('每训练回合比例');ax[1].set_xlabel('累计训练环境步');fig.suptitle(f'{seed} 历史真实Q与动作；不是反事实动作收益')
            save(fig,f'{seed}.Q_actions.png')
        if cross:
            fig,axes=plt.subplots(2,3,figsize=(13,7))
            for idx in range(2):
                group={z['run'].split('.')[-1]:z for z in cross if z['case']['index']==idx}
                if len(group)==4:
                    assert len({z['trace_hash'] for z in group.values()})==1
                    a,b,c,d=[group[x]['metrics']['task_e2e'] for x in 'ABCD']
                    crosses[f'{seed}.{idx}']=dict(D_effect_ms=1000*(b-a),S_effect_ms=1000*(c-a),interaction_ms=1000*(d-b-c+a),metrics={k:v['metrics'] for k,v in group.items()},same_flow=True)
                for col,k,title in [(0,'task_e2e','平均完成E2E / s'),(1,'reward','原Reward / 步'),(2,'p99','惩罚P99 / s')]:
                    names=sorted(group);axes[idx,col].bar(names,[group[n]['metrics'][k] for n in names]);axes[idx,col].set_title(f'场景{idx} {title}');axes[idx,col].grid(axis='y',alpha=.2)
            fig.suptitle(f'{seed} 交叉评价：A成熟D/S，B联合D+成熟S，C成熟D+联合S，D联合D/S；均2h')
            save(fig,f'{seed}.cross.png')
        if train:
            fig,axes=plt.subplots(2,1,figsize=(13,6),sharex=True)
            for j,arm in enumerate('AB'):
                for z in sorted([z for z in train if z['run'].endswith('.'+arm)],key=lambda z:z['case']['index']):
                    x=[z['case']['index']*168+r['period'] for r in z['rows']]
                    axes[j].plot(x,[r['reward_raw'] for r in z['rows']],lw=.7);axes[j].axvline(x[0],lw=.5,color='gray')
                axes[j].set_ylabel(f'{arm} 原始Reward');axes[j].grid(alpha=.2)
            axes[-1].set_xlabel('累计训练环境步');fig.suptitle(f'{seed} A/B全部原始点；每168步换训练回合，每步24秒，不平滑/不裁负峰')
            save(fig,f'{seed}.AB_training.png')
        if val:
            fig,axes=plt.subplots(1,2,figsize=(12,5))
            for label,initial in [('A_2h','initial_2h'),('B_2h','initial_2h'),('B_T','initial_T')]:
                z=[v for v in val if v['run'].endswith('.'+label) or v['run'].endswith('.'+initial)];z.sort(key=lambda v:v['counts']['steps'])
                for a,k in zip(axes,['reward','task_e2e']):a.plot([v['counts']['steps'] for v in z],[v['metrics'][k] for v in z],'o-',label=label)
            for a in axes:a.legend();a.grid(alpha=.2);a.set_xlabel('累计训练环境步')
            axes[0].set_ylabel('固定评价Reward / 步');axes[1].set_ylabel('请求加权完成E2E / s');fig.suptitle(f'{seed} 相同外生流固定评价，仅实际0/168/504检查点')
            save(fig,f'{seed}.AB_fixed.png')
            last={z['run'].split('.')[-1]:z for z in val if z['counts']['episodes']==3}
            if all(k in last for k in ('A_2h','B_2h','B_T')):
                assert len({z['trace_hash'] for z in val})==1
                a,b,t=[last[k]['metrics'] for k in ('A_2h','B_2h','B_T')]
                init=next(z['metrics'] for z in val if z['run'].endswith('initial_2h'))
                controlled[str(seed)]=dict(A=a,B_fixed2h=b,B_with_T=t,initial2h=init,
                    B_minus_A_ms=1000*(b['task_e2e']-a['task_e2e']),A_improved=a['task_e2e']<init['task_e2e'],B_improved=b['task_e2e']<init['task_e2e'])
        if cross or val:
            zz=cross+val;fig,axes=plt.subplots(2,2,figsize=(14,9));names=[z['run'].replace(str(seed)+'.','') for z in zz]
            for a,k in zip(axes.flat,['changes','switch','holding','total']):a.bar(range(len(zz)),[z['metrics'][k] for z in zz]);a.set_xticks(range(len(zz)),names,rotation=90,fontsize=6);a.set_title(k);a.grid(axis='y',alpha=.2)
            fig.suptitle(f'{seed} 完整实际布局变化与资源费用（不同对照分列）');save(fig,f'{seed}.costs.png')
    outcome=dict(status=status['status'],cross=crosses,controlled=controlled,same_state_orders=pairs,physical=budget)
    write(ROOT/'outcome.json',outcome)
    complete=len(crosses)==4 and len(controlled)==2
    lines=['# EXP101：D/S/T联合训练失效原因诊断','',f"执行状态：**{status['status']}**。四组合评价完成{len(crosses)}/4个种子×场景；A/B短训及末端固定评价完成{len(controlled)}/2个种子。",'',
      '本轮是否发现能够解释联合退化的主要证据：'+('已有受控结果，下面分别报告证据与不能证明的原因。' if complete else '尚未完成全部受控实验，当前不能给出最终主因判断。'),'',
      '## 一、代码确认的事实','',
      'EXP093是630个独立8步训练回合；EXP100联合是30个连续168步回合，每8步更新。二者虽然总训练步和D/S更新次数相同，但物理状态重置、需求访问分布、结算和D信用条件不相同。恢复EXP093的代码来源不等于保持其完整训练条件。', '',
      'D沿原结构化Gaussian策略、σ=.5、Adam .003、clip5。实际目标为−10×period_mean−C，γ=.99；联合版将上一cohort延迟费用/.99释放到本步，末步补最终cohort，8步末用已有价值基线bootstrap。原基线hidden固定，value头仅33个可学习参数；存在能力限制是事实，但不足以拟合长期回报是待检验假设。EMA优势偏移按批次位置跨回合延续，不能把其校准效果预设为正确。', '',
      'S用原真实阶段时间奖励、资源先验、掩码Double DQN，γ=.99，原奖励通常是阶段负时延/latency_ref。降低每阶段时间通常有利于请求E2E，但局部折扣、共享资源外部性和请求终止可能使方向不完全一致。原S每步更新，联合版每8步集中64次，批次内行为版本固定。这也是训练条件变化，A/B本轮两臂保持一致，不单独修改它。', '',
      'T用−C/C0−λP/P0，P为全部请求惩罚分子，λ=1、γ=1、有限剩余h，固定中心化b0。该目标与D的时延/费用权重、请求权重、折扣均不同；三模块不是严格优化同一个标量目标。数值目标不同不等于已证明它导致失败。', '',
      f"将T效用乘正数C0后，其每秒请求惩罚权重为C0/P0={p['scales']['C0']/p['scales']['P0']:.8f}；D对应每cohort惩罚分子的权重为10/N_t，随请求数变化。比较相同物理收益差时才能判断是否冲突，不能直接比较两个Reward的数值大小。",'',
      'T Replay保存观测、动作、下一观测、done、period/h、cost、released_P/N、世界/经验序号等；没有直接存D/S版本，也未在5010条历史数据内触发容量淘汰。用逐步updates_at_action能重建每条经验来源版本。下一候选在D更新后实际生成才补齐，因果上一cohort释放在其截止已发生之后，代码未显示把未来结果提前输入的错误。奖励守恒并不证明长期信用或Q排序准确。', '',
      '53维摘要包含需求变化幅度、部署/指令年龄、旧/候选压力、费用、队列及上一cohort统计，另加h。地区×服务结构被压缩，不能声称严格Markov充分。无历史完整队列快照，不能从逐槽JSON伪造旧p123反事实；本轮复用已有EXP094同状态分支，不追加在线候选池。', '',
      '源码依据：`edge_joint/joint_timing.py`的prepare/run_episode；`edge_joint/adaptive_training.py`的Gate/components/credit_targets/update；`edge_joint/constrained_timing.py`的Transition/update；`edge_d/_engine/edge_rl/agents.py`和physics.py中的S更新/record。依赖指纹及输入路径SHA见protocol.json。','',
      '## 二、历史数据与同状态目标排序','']
    for seed,h in audit.items():
        f=[z for z in h['bootstrap'] if not z['terminal']];replay=h['replay'];total=sum(z['exposures'] for z in replay)
        old=sum(z['exposures'] for z in replay if z['episode']<=15)
        lines += [f"种子{seed}：实际Replay {len(replay)}条，梯度抽样曝光总数{total}，前15回合经验曝光占比{old/total:.3%}。D每请求秒惩罚系数10/N_t的训练均值{h['mean_D_penalty_coefficient']:.8f}。非终止bootstrap与随后已观察折扣续行的MAE={np.mean([abs(z['error']) for z in f]):.6f}，仅为校准诊断；后续策略在更新，不能当同一冻结策略的V真值或最优Q。"]
    lines += ['','|同状态旧诊断|D的R−K|T的R−K|排序相反|','|---|---:|---:|---|']
    for z in pairs:lines.append(f"|Seed{z['seed']} p15|{z['delta_D']:.8f}|{z['delta_T']:.8f}|{z['opposite_ordering']}|")
    lines += ['','两分支来自相同完整p15状态和唯一候选，之后一直KEEP至p36；开口前p14仍可能受影响，计入一次。D按.99折扣，T按请求分子/原训练尺度重算。它们是已见开发诊断的指定续策略收益，不是168步最优Q；两点不足以证明普遍冲突。','',
      '## 三、四组合真实物理评价','',
      'A=成熟D+成熟S；B=联合D+成熟S；C=成熟D+联合S；D=联合D+联合S。全部固定2h，两个预登记新场景，各种子独立核对请求流。交互量为L_D−L_B−L_C+L_A，交叉组合只能归因性能差异，不能锁定唯一参数更新原因。', '',
      '|种子/场景|换D影响ms|换S影响ms|交互ms|','|---|---:|---:|---:|']
    for k,z in crosses.items():lines.append(f"|{k}|{z['D_effect_ms']:.6f}|{z['S_effect_ms']:.6f}|{z['interaction_ms']:.6f}|")
    lines += ['','## 四、受控A/B短训与全部物理指标','',
      'A固定2h且不更新T；B学习T。D/S随机初态、168步连续队列、每8步更新、原目标/优化器/预算/外生场景相同。每种子每臂仅3回合504步；固定评价0/168/504步。A与B最后都用2h评价来隔离D/S质量，另评价B的真实T行为。不使用结果选择检查点或延长训练。', '',
      '|记录|完成/惩罚ms|原Reward/步|惩罚P99 ms|censor/drop/terminal/severe|队列末/CPU剩余|变化/KEEP/R|初始/holding/switch/total|','|---|---|---:|---:|---|---|---|---|']
    for z in records:
        m=z['metrics'];lines.append(f"|{z['run']}|{m['task_e2e']*1000:.4f}/{m['task_penalized']*1000:.4f}|{m['reward']:.6f}|{m['p99']*1000:.4f}|{m['censored']}/{m['dropped']}/{m['terminal']}/{m['severe']}|{m['boundary_inflight']}/{m['cpu_end']:.5f}|{m['changes']}/{m['keep']}/{m['redeploy']}|{m['initial']:.5f}/{m['holding']:.5f}/{m['switch']:.5f}/{m['total']:.5f}|")
    lines += ['','## 五、原因支持程度与下一步','']
    for seed,z in controlled.items():
        lines += [f"种子{seed}：相同验证2h下B−A={z['B_minus_A_ms']:+.6f}ms；A相对同随机初始改善={z['A_improved']}，B相对初始改善={z['B_improved']}。"]
    if complete:
        effects=[z['B_minus_A_ms'] for z in controlled.values()]
        if all(v>0 for v in effects):
            direction='两种子在同训练条件下B的D/S均慢于A，支持学习中的T参与会改变并可能损害D/S训练；但504步与两种子不证明唯一原因。下一轮优先冻结一方策略版本，在相同短训协议中单独检验T的旧版本Replay影响，不改物理/网络/奖励。'
        elif all(not z['A_improved'] for z in controlled.values()):
            direction='A在无学习T的条件下也未改善，不能将失败直接归因于T。优先对D的短批次bootstrap进行冻结策略续行校准；保持EXP093原分支及成功模型，先验证信用估计再决定是否修改价值基线。'
        else:
            direction='本轮A/B结果不足以支持T统一导致D/S退化。下一轮优先单独验证长回合D的bootstrap误差：冻结采集策略、比较已有小基线与同策略真实续行，保持EXP093和全部物理/奖励不变；本轮不自动执行或扩至5040步。'
        lines += [direction,'','目标不一致：代码确认，是否造成错误动作排序以本轮同状态两点为限。长回合改变价值估计：代码确认，bootstrap观测误差是相关证据而非唯一因果。非平稳Replay：版本跨度和曝光可复核，但本轮未做新旧经验同状态价值对照，尚未确认失效。KEEP长期信用：允许跨批次bootstrap，效果是否不足仍未证明。D/S性能退化：由四组合逐场景指标定位，不从网络名字预设主因。']
    else:lines += ['尚未完成全部实验；以上机制仍分为已确认结构变化和待检验原因，不提前给出根因或启动下一实验。']
    lines += ['','## 六、执行量、保护与复现','',f"实际台账：{json.dumps(budget,ensure_ascii=False)}。计划交叉2688步、短训2016步、固定评价2688步、两臂独立烟测16步，总7408；尾部352秒。仅额外168步可供必要故障重演，不增加有效样本。历史同状态反事实重算新增物理0步。",'',
      'A每种子D63/S4032/T0；B每种子D63/S4032/T872。工程烟测D2/S128/T0另计。新短训从随机初始化开始，不混入历史Replay。旧EXP093/100源模型、日志和协议只读，所有新文件在EXP101。未发现历史完整物理快照时不从摘要伪造。', '',
      '`C:\tool\python\python.exe scripts/exp101_run.py --phase all`：一键运行/完整回合恢复；`--phase report`：只重建报告；`--phase pause`：当前任务结束后暂停。无墙钟截止，固定实验规模，不长期人工轮询。错误后保存并退出，不自动改参数或无限重试。完整账本/模型留本机，代码/协议/compact/图/审计上传新分支，不ZIP。', '']
    if (ROOT/'error.json').exists():lines += ['实际错误：','```',read(ROOT/'error.json')['trace'],'```']
    for f in sorted(figdir.glob('*.png')):lines += ['',f'![{f.name}](../../runs/results/EXP101/figures/{f.name})']
    (DOC/'AI_RESEARCH_REVIEW.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    write(ROOT/'completion_audit.json',dict(status=status['status'],cross_cases=len(crosses),controlled_seeds=len(controlled),complete=complete,physical=budget))
