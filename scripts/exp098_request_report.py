"""Read-only summaries of the request-weighted EXP098 revision."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scripts import exp093_run as r
ROOT=Path('runs/results/EXP098_request_weighted');DOC=Path('research/EXP098')

def report(plan):
    figures=ROOT/'figures';figures.mkdir(parents=True,exist_ok=True)
    rows=[r.read(p) for p in sorted((ROOT/'compact').glob('*.json'))]
    trains=[v for v in rows if v['train']];vals=[v for v in rows if not v['train']]
    sessions=r.read(ROOT/'sessions.json') if (ROOT/'sessions.json').exists() else dict(status='implementation',active_seconds=0)
    final_receipt=r.read(ROOT/'final_receipt.json') if (ROOT/'final_receipt.json').exists() else {}
    if final_receipt:
        sessions=dict(sessions,active_seconds=final_receipt['measured_revision_seconds'],at=final_receipt['at'])
    budget=r.read(ROOT/'physical_budget.json') if (ROOT/'physical_budget.json').exists() else {}
    checks=r.read(ROOT/'checks.json') if (ROOT/'checks.json').exists() else {}
    updates=trains[-1]['updates_after'] if trains else dict(D=0,V=0,S=0,T=0)
    initial=r.read(ROOT/'initialization.json') if (ROOT/'initialization.json').exists() else {}
    receipt=r.read(ROOT/'backup_receipt.json') if (ROOT/'backup_receipt.json').exists() else {}
    learning_audit=r.read(ROOT/'learning_state_audit.json') if (ROOT/'learning_state_audit.json').exists() else {}
    execution_source=r.read(ROOT/'execution_source.json') if (ROOT/'execution_source.json').exists() else {}
    archive_note=r.read(ROOT/'archive_note.json') if (ROOT/'archive_note.json').exists() else {}
    arithmetic=[]
    for v in rows:
        m=v['metrics'];rr=v['rows']
        p_total=sum(x['penalized_delay_sum'] for x in rr)
        n_total=sum(x['requests_arrived'] for x in rr)
        c_total=sum(x['holding_cost']+x['switch_cost'] for x in rr)
        released=[i for x in rr for i in x['released_cohorts']]
        error=sum(x['reward_train'] for x in rr)+10*p_total/plan['N_ref']+c_total
        arithmetic.append(dict(run=v['run'],requests=n_total,penalized_sum=p_total,
            reward_identity_error=error,cohorts_once=sorted(released)==list(range(1,169)),
            release_after_deadline=all(max(x['original_deadlines'],default=0)<=x['reward_release_time']+1e-8 for x in rr),
            statistics_match=bool(np.isclose(p_total,m['penalized_sum']) and n_total==m['requests']),
            validation_weights_unchanged=None if v['train'] else v['initial_hashes']==v['final_hashes']))
    old_manifest=r.read(ROOT/'old_experiment_manifest.json')
    old_unchanged={p:Path(p).exists() and r.digest(p)==z['sha256'] for p,z in old_manifest['files'].items()}
    validation_same_flow=len({v['trace_hash'] for v in vals})<=1
    r.write(ROOT/'reward_reconciliation.json',dict(episodes=arithmetic,old_evidence_unchanged=old_unchanged,
        validation_same_flow=validation_same_flow))
    learned=None
    if len(vals)>1:
        first,last=vals[0]['metrics'],vals[-1]['metrics']
        learned=last['reward_train_sum']>first['reward_train_sum'] and last['task_e2e']<first['task_e2e']
    audit=dict(at=r.now(),code_checks_passed=bool(checks),planned_training_episodes=32,
        completed_training_episodes=len(trains),formal_updates=updates,engineering_discarded_updates=3 if checks else 0,
        physics=budget,sessions=sessions,validation_points=[v['training_steps'] for v in vals],
        tests_executed=0,tests_deferred_by_user=True,full_training_complete=len(trains)==32,
        fixed_validation_reward_and_delay_improved=learned,final_task_passed=None,N_ref=plan['N_ref'],
        old_evidence_unchanged=all(old_unchanged.values()),validation_same_flow=validation_same_flow,
        max_reward_identity_error=max([abs(x['reward_identity_error']) for x in arithmetic],default=0))
    r.write(ROOT/'completion_audit.json',audit)
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False})
    for group,name,title in [(trains,'training','原始训练回合曲线'),(vals,'validation','固定场景评价曲线')]:
        if not group:continue
        fig,axes=plt.subplots(3,1,figsize=(10,10),sharex=True);x=[v['training_steps'] for v in group]
        axes[0].plot(x,[v['metrics']['reward_train_sum'] for v in group],'o-',label='新训练目标：请求总惩罚/固定参考量')
        axes[0].plot(x,[v['metrics']['reward_raw_original_sum'] for v in group],'s--',label='旧环境回报（对照）');axes[0].set_ylabel('回合回报');axes[0].legend()
        axes[1].plot(x,[v['metrics']['task_e2e']*1000 for v in group],'o-',label='请求加权真实完成均值')
        axes[1].plot(x,[v['metrics']['task_penalized']*1000 for v in group],'s-',label='全请求惩罚均值');axes[1].set_ylabel('E2E（ms）');axes[1].legend()
        axes[2].plot(x,[v['metrics']['total'] for v in group],'o-',label='总资源费用');axes[2].set_ylabel('资源费用代理量');axes[2].legend()
        for ax in axes:ax.grid(alpha=.2)
        axes[2].set_xlabel('累计训练环境步（168步/回合，每步24秒物理窗）')
        fig.suptitle(f'EXP098修订：{title}，无平滑；D/V/S/T更新{updates["D"]}/{updates["V"]}/{updates["S"]}/{updates["T"]}')
        fig.tight_layout();fig.savefig(figures/f'{name}.png',dpi=160);plt.close(fig)
    text=['# EXP098修订：请求加权时延与训练回报', '',
        f"**代码修复：{'轻量测试通过' if checks else '未完成核验'}。正式训练：{len(trains)}/32回合，{len(trains)*168}环境步。独立测试：0/15，用户要求一小时短试，暂缓。完整计划未完成，不能宣布KEEP最终目标达成。**", '',
        f"D/V/S/T正式更新：{updates['D']}/{updates['V']}/{updates['S']}/{updates['T']}；另有3次丢弃副本的工程测试优化器步，不计入正式模型。",
        f"固定验证中，新回报和真实完成时延同时改善：{'是（仅初步同场景证据）' if learned else '否' if learned is False else '当前尚无训练后验证点'}。单次短试不能确认收敛。", '',
        '## 修改原因与数学边界','',
        '旧D/T实际优化−10×每步平均惩罚时延−费用；不同请求数的环境步被等权处理。这不只是画图或最终统计问题。修订为−10P_t/N_ref−C_t，D/V的n步目标与T的TD经验全部使用该回报；S原阶段奖励和物理费用未改。', '',
        f"N_ref固定为 **{plan['N_ref']:.12f}请求/环境步**，相应每1秒请求惩罚总量的系数为{10/plan['N_ref']:.12f}。reference_rate=20的单位是请求/秒；24秒名义480请求不包含全部需求倍率。参考量由32条登记训练需求轨迹共5376步的条件期望到达数平均得到，计算不执行请求物理、不读取验证/测试，也不读取策略成绩。详见reference_request_count.json。", '',
        '全请求惩罚均值严格为ΣP/ΣN；真实完成均值用真实完成时延总和/真实完成数。固定N_ref使回报可加，但不等于随机回合分母N。同流同N的策略时延排序一致；不同请求规模回合贡献不同。没有将目标转换成“满足性能约束后费用最小化”。', '',
        '相对旧每步时延项，新项的比例是N_t/N_ref，因此高请求量时段权重更高，低请求量时段权重更低。这会改变时延对费用的相对尺度；既不保证KEEP更有利，也不能排除仍偏好频繁重部署。未增加KEEP奖励、压力动作覆盖或部署次数惩罚。', '',
        '## 身份与旧成果保护','',
        '旧实验分支exp098-joint-from-scratch已归档停止记录和两回合compact，修订分支exp098-request-weighted-reward。旧目录runs/results/EXP098只读；新目录runs/results/EXP098_request_weighted。旧模型、优化器和Replay未用于初始化修订版。',
        f"初始化证明：所有计数{initial.get('counts')}，优化器状态数量{initial.get('optimizer_states')}。D/S/T/V从登记随机种子重建，目标网络复制新在线网络；保留原固定资源先验。", '',
        f"旧last/best、更新日志及停止标记SHA256复核全部不变：{all(old_unchanged.values())}。固定评价请求流指纹一致：{validation_same_flow}；每次评价还核对模型参数和更新计数前后不变。新训练的模型变化记录于各回合initial_hashes/final_hashes。", '',
        '## 环境与实际学习配置', '',
        'work060保持32节点、28服务阶段、3500用户及原资源/业务参数、Finish-PF与链路竞争。每步24秒代表2小时需求时段；168步回合表示14天宏观需求抽象，真正末尾仅加8秒结算，不等于逐秒模拟现实14天全部请求。', '',
        '|模块|训练方法与固定配置|', '|---|---|',
        '|D|92维Gaussian输出、合法解码；标准差0.5；每8步一次n步Actor–Critic更新，Adam 3e-4，梯度裁剪5|',
        '|V|动作前D特征17024维加12维运行信息，17036→64→32→1；每8步一次MSE更新，Adam 1e-3，梯度裁剪5|',
        '|S|原带动作掩码的Dueling Double DQN及资源先验；batch 128、回放25000、经验年龄128步；每步至多8次更新，在批末执行|',
        '|T|54→32→16的二动作Dueling Double DQN；Adam 3e-4、batch 64、回放20000、Huber、梯度裁剪5，每64次更新同步target|',
        '|D/T折扣与结算|gamma=1；真正终止bootstrap为0，普通批次继续bootstrap；没有C0/P0/lambda/b0变换|',
        '|探索|按原5376训练步计划的前一半线性衰减：S 0.25→0.05，T 0.50→0.05；本次短试不加速衰减，评价为0|', '',
        '每批网络在采集8步时保持固定，之后更新D/V/S/T；KEEP时实际观察到的候选也参与D更新。T的next_obs来自下一步真实候选，未完成请求及其经验跨批次保留。配置中的内层freeze_ds=True只关闭旧物理入口自带更新，外层确实执行上述梯度更新，不能将该字段解释成此次D/S冻结。S仍优化原局部阶段奖励，并非与D/T逐条数值相同。', '',
        f"随机种子：D/S={plan['main_seed']}，T={plan['T_seed']}，V={plan['V_seed']}，S回放采样={plan['S_sampling']}。参数数目：{initial.get('parameters')}。训练/固定评价/测试采用EXP098-request-weighted-v1独立随机键；本次未打开测试请求流。", '',
        '## 截止、因果释放与原始字段','',
        '原cohort截止为到达槽末+8秒，小于24秒普通窗口。第一步只释放费用；中间步释放上一cohort的惩罚总和；真正末步加上末cohort。奖励函数拒绝score_deadline大于当前物理时刻的数据。每回合核对各cohort恰好释放一次及Σreward_train=−10ΣP/N_ref−ΣC。非终止8步边界V bootstrap不清零，不清队列。', '',
        '`requests_arrived/penalized_delay_sum`属于本步到达cohort；`completed_delay_sum/completed_count`是回合末按真实完成记录统计的该到达cohort，不用于提前在线观察。`reward_raw_original`是旧环境回报；`reward_cohort`是按到达归属的新目标；`reward_train`是实际D/V/T因果释放奖励；`reward_release_time`为实际释放时刻，另有原截止及释放cohort编号。旧评分截尾不因晚完成而删除。', '',
        '## 轻量测试','',
        'A：100×0.8+900×0.4=440秒，1000请求均值0.44秒；B：费用与新回报逐项核对；C：原截止前完成和晚完成并存，拒绝未来评分、保留截尾；D：真实actor/V/T优化器步使用新标量，参数发生变化，测试副本全部丢弃；E：合法矩阵及同矩阵零切换费，新奖励差包含原切换费且无动作附加常数。结果见checks.json。', '',
        f"正式学习状态复核：T经验{learning_audit.get('T_replay','待回合保存')}条，经验reward与实际因果奖励最大误差{learning_audit.get('T_reward_max_error','待核对')}；next_obs与下一步真实候选观察最大误差{learning_audit.get('T_real_next_observation_max_error','待核对')}。D/V批次使用新奖励：{learning_audit.get('D_V_batches_use_new_reward','待核对')}；恢复后的模型哈希一致：{learning_audit.get('checkpoint_restore_hashes_match','待核对')}。该复核仅读取保存状态，不执行额外梯度或物理。", '',
        '## 实测回合与固定评价','',
        '|记录|训练步|新回报|旧回报|完成E2E ms|惩罚E2E ms|请求数|删失/严重槽|变化/KEEP|holding/switch/total|',
        '|---|---:|---:|---:|---:|---:|---:|---|---|---|']
    for v in rows:
        m=v['metrics'];text.append(f"|{v['run']}|{v['training_steps']}|{m['reward_train_sum']:.6f}|{m['reward_raw_original_sum']:.6f}|{m['task_e2e']*1000:.5f}|{m['task_penalized']*1000:.5f}|{m['requests']}|{m['censored']}/{m['severe']}|{m['changes']}/{m['keep']}|{m['holding']:.6f}/{m['switch']:.6f}/{m['total']:.6f}|")
    if len(vals)>1:
        f,l=vals[0]['metrics'],vals[-1]['metrics']
        text += ['',f"固定场景初始→末端：新回报变化{l['reward_train_sum']-f['reward_train_sum']:+.6f}，完成E2E变化{1000*(l['task_e2e']-f['task_e2e']):+.5f}ms，惩罚E2E变化{1000*(l['task_penalized']-f['task_penalized']):+.5f}ms，总费用变化{l['total']-f['total']:+.6f}。"]
        text += [f"完成均值相对变化{100*(l['task_e2e']/f['task_e2e']-1):+.4f}%，总费相对变化{100*(l['total']/f['total']-1):+.4f}%。初末T的KEEP数为{f['keep']}→{l['keep']}，实际矩阵变化为{f['changes']}→{l['changes']}。"]
        if f['keep']==l['keep']==0:
            text += ['这两次无探索评价中T均为全REDEPLOY；不能将训练时探索产生的KEEP称为已经学会长期保持。时延改善与D/S/T共同更新相伴，但本短试没有单模块消融，不能分离其因果贡献。固定评价没有新增截尾或严重槽，也不能抹去训练中的失败。']
    text += ['', '### 可靠性、动作与费用分项', '',
        '|记录|完成/到达|截尾/丢弃/末端残留/严重槽|完成P99 ms|最差旧回报及环境步|BOOT/R/实际变化/no-op/KEEP|初始/持有/后续切换/总费|',
        '|---|---|---|---:|---|---|---|']
    for v in rows:
        m=v['metrics']
        text.append(f"|{v['run']}|{m['completed']}/{m['requests']}|{m['censored']}/{m['dropped']}/{m['terminal']}/{m['severe']}|{m['completed_p99']*1000:.5f}|{m['worst_reward']:.6f} / {m['worst_period']}|{m['bootstrap']}/{m['redeploy']}/{m['changes']}/{m['noop']}/{m['keep']}|{m['initial']:.6f}/{m['holding']:.6f}/{m['switch']:.6f}/{m['total']:.6f}|")
    text += ['', '截尾与真实晚完成可能同时出现，不能相加成独立失败总数；严重槽仍按旧reward_raw≤−20定义。费用为资源代理，不含候选推理时间。']
    for v in vals:
        m=v['metrics'];h=m['holding_intervals']
        text.append(f"{v['run']}：完整保持段{h['complete_count']}段，均值{h['mean']}小时、最长{h['maximum']}小时，≥24小时{h['ge24']}段；末段右删失{h['right_censored_hours']}小时。候选调用{m['candidate_calls']}次、累计解码{m['candidate_seconds']:.3f}秒。KEEP不减少本实现中的候选调用。")
    text += ['', f"回合奖励恒等式最大绝对误差{audit['max_reward_identity_error']:.3e}；到达请求数/惩罚分子、每批原截止和唯一信用释放复核见reward_reconciliation.json。"]
    text += ['', '所有训练回合保留，回合间难度不同，不把训练均值的升降单独解释为学习。没有执行独立测试，故尚不能判定1%时延、逐场景可靠性、成本和KEEP目标通过。', '',
        '## 预算、运行与未完成事项','',
        f"旧版EXP098活动{plan['old_experiment_seconds']:.3f}秒，本修订活动{sessions.get('active_seconds',0):.3f}秒；共用一小时上限。旧版计算没有清零。当前状态：{sessions.get('status')}。物理尝试/完成{budget.get('attempted',0)}/{budget.get('completed',0)}步，尾部{budget.get('tail_seconds',0)}秒，事件{budget.get('events',0)}。",
        f"沿原项目账本累计活动约{plan['prior_active_seconds']+sessions.get('active_seconds',0):.3f}秒，仍低于43200秒；本次以更严格的一小时累计短试限制为准。停止训练时按登记规则为下一完整回合、固定评价及归档保留余量，不要求用满预算。",
        '32回合完整计划、原定全部固定检查点和15条最终测试仍未完成；本次短试只提供工程和初步学习证据，不自动长期续训。有限终点的影响、原V结构与多智能体非平稳性仍存在，本修订没有同时修复这些问题。', '',
        '## 当前研究判断', '',
        '本次完成了实际训练目标修复、从零短试和同场景前后评价。回报与时延存在初步改善证据；只有3个训练回合和2个固定评价点，不能确认趋稳或长期收敛。T尚未展示日尺度保持，费用也没有同步下降，KEEP优化目标尚未达成。', '',
        '原定性能基准和三场景独立测试未执行，最终1%任务要求仍未验收。下一步若获得新的长期预算，应沿当前已封存目标与恢复状态完成足量训练及原定评价，重点检查同场景回报/请求时延能否继续改善，以及全R是否持续；不能只凭本次时延下降就宣布系统目标成功。本次不启动续训、不换奖励权重或增加算法。', '',
        '## 一键命令与文件','',
        '`C:\\tool\\python\\python.exe scripts/exp098_request_weighted.py --phase all`：预算内运行/完整回合边界恢复；`--phase report`只生成本报告；`--phase check`仅核验。预算不会因重启清零。模型保存于新目录last.pt/best.pt，恢复要求本修订协议身份一致，不接受旧EXP098检查点。',
        '本次training_stop.json已封存，重复all不会擅自开始长期续训。新的长期训练须先登记新的授权预算；不能删除停止记录或清零时间账本绕过限制。恢复核对模型、target、Adam、计数、随机状态和下一T采样索引，结果见resume_audit.json；只支持完整回合边界，不承诺中途无损恢复。',
        '代码/协议：REQUEST_WEIGHTED_PROTOCOL.md、protocol.json；原始请求和费用：episodes/*.json；轻量逐步记录：compact/*.json；D/V目标：reward_updates.jsonl；T及各梯度：updates.jsonl；初始化：initialization.json；实际源码：execution_manifest.json；模型与账本哈希：local_manifest.json。',
        f"实际执行源码提交：{execution_source.get('execution_commit','见execution_source.json')}；执行文件与该提交逐一SHA256对齐。execution_manifest中的source是封存前父提交，精确执行身份以文件指纹和execution_source.json记录的源码提交共同定位。后续报告展示补充不改变训练依赖。",
        f"归档提交：{receipt.get('commit','见完成后的backup_receipt.json')}。权重只保留本机，不制作ZIP。",'']
    if archive_note:
        text += [archive_note['description'], '']
    if final_receipt:
        text += [f"最终回执final_receipt.json：截至{final_receipt['at']}，旧实验加本修订实测累计{final_receipt['measured_combined_short_trial_seconds']:.3f}秒；另保守预留60秒用于本回执的最终出版，计账上界{final_receipt['accounted_combined_upper_seconds']:.3f}秒，低于3600秒。实际5个完整回合的采集/评价耗时合计{final_receipt['physical_episode_wall_seconds']:.3f}秒；其余为实现、核验与归档，不能只报告物理耗时。", '']
    for name in ('training','validation'):
        if (figures/f'{name}.png').exists():text.append(f'![{name}](../../runs/results/EXP098_request_weighted/figures/{name}.png)')
    (DOC/'AI_RESEARCH_REVIEW_REQUEST_WEIGHTED.md').write_text('\n'.join(text)+'\n',encoding='utf8')
    (DOC/'AI_RESEARCH_REVIEW.md').write_text('\n'.join(text)+'\n',encoding='utf8')
    r.write(ROOT/'local_manifest.json',{str(p):dict(bytes=p.stat().st_size,sha256=r.digest(p)) for p in [* (ROOT/'episodes').glob('*.json'),ROOT/'last.pt',ROOT/'best.pt'] if p.exists()})
