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
    budget=r.read(ROOT/'physical_budget.json') if (ROOT/'physical_budget.json').exists() else {}
    checks=r.read(ROOT/'checks.json') if (ROOT/'checks.json').exists() else {}
    updates=trains[-1]['updates_after'] if trains else dict(D=0,V=0,S=0,T=0)
    initial=r.read(ROOT/'initialization.json') if (ROOT/'initialization.json').exists() else {}
    receipt=r.read(ROOT/'backup_receipt.json') if (ROOT/'backup_receipt.json').exists() else {}
    learned=None
    if len(vals)>1:
        first,last=vals[0]['metrics'],vals[-1]['metrics']
        learned=last['reward_train_sum']>first['reward_train_sum'] and last['task_e2e']<first['task_e2e']
    audit=dict(at=r.now(),code_checks_passed=bool(checks),planned_training_episodes=32,
        completed_training_episodes=len(trains),formal_updates=updates,engineering_discarded_updates=3 if checks else 0,
        physics=budget,sessions=sessions,validation_points=[v['training_steps'] for v in vals],
        tests_executed=0,tests_deferred_by_user=True,full_training_complete=len(trains)==32,
        fixed_validation_reward_and_delay_improved=learned,final_task_passed=None,N_ref=plan['N_ref'])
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
        '## 截止、因果释放与原始字段','',
        '原cohort截止为到达槽末+8秒，小于24秒普通窗口。第一步只释放费用；中间步释放上一cohort的惩罚总和；真正末步加上末cohort。奖励函数拒绝score_deadline大于当前物理时刻的数据。每回合核对各cohort恰好释放一次及Σreward_train=−10ΣP/N_ref−ΣC。非终止8步边界V bootstrap不清零，不清队列。', '',
        '`requests_arrived/penalized_delay_sum`属于本步到达cohort；`completed_delay_sum/completed_count`是回合末按真实完成记录统计的该到达cohort，不用于提前在线观察。`reward_raw_original`是旧环境回报；`reward_cohort`是按到达归属的新目标；`reward_train`是实际D/V/T因果释放奖励；`reward_release_time`为实际释放时刻，另有原截止及释放cohort编号。旧评分截尾不因晚完成而删除。', '',
        '## 轻量测试','',
        'A：100×0.8+900×0.4=440秒，1000请求均值0.44秒；B：费用与新回报逐项核对；C：原截止前完成和晚完成并存，拒绝未来评分、保留截尾；D：真实actor/V/T优化器步使用新标量，参数发生变化，测试副本全部丢弃；E：合法矩阵及同矩阵零切换费，新奖励差包含原切换费且无动作附加常数。结果见checks.json。', '',
        '## 实测回合与固定评价','',
        '|记录|训练步|新回报|旧回报|完成E2E ms|惩罚E2E ms|请求数|删失/严重槽|变化/KEEP|holding/switch/total|',
        '|---|---:|---:|---:|---:|---:|---:|---|---|---|']
    for v in rows:
        m=v['metrics'];text.append(f"|{v['run']}|{v['training_steps']}|{m['reward_train_sum']:.6f}|{m['reward_raw_original_sum']:.6f}|{m['task_e2e']*1000:.5f}|{m['task_penalized']*1000:.5f}|{m['requests']}|{m['censored']}/{m['severe']}|{m['changes']}/{m['keep']}|{m['holding']:.6f}/{m['switch']:.6f}/{m['total']:.6f}|")
    if len(vals)>1:
        f,l=vals[0]['metrics'],vals[-1]['metrics']
        text += ['',f"固定场景初始→末端：新回报变化{l['reward_train_sum']-f['reward_train_sum']:+.6f}，完成E2E变化{1000*(l['task_e2e']-f['task_e2e']):+.5f}ms，惩罚E2E变化{1000*(l['task_penalized']-f['task_penalized']):+.5f}ms，总费用变化{l['total']-f['total']:+.6f}。"]
    text += ['', '所有训练回合保留，回合间难度不同，不把训练均值的升降单独解释为学习。没有执行独立测试，故尚不能判定1%时延、逐场景可靠性、成本和KEEP目标通过。', '',
        '## 预算、运行与未完成事项','',
        f"旧版EXP098活动{plan['old_experiment_seconds']:.3f}秒，本修订活动{sessions.get('active_seconds',0):.3f}秒；共用一小时上限。旧版计算没有清零。当前状态：{sessions.get('status')}。物理尝试/完成{budget.get('attempted',0)}/{budget.get('completed',0)}步，尾部{budget.get('tail_seconds',0)}秒，事件{budget.get('events',0)}。",
        '32回合完整计划、原定全部固定检查点和15条最终测试仍未完成；本次短试只提供工程和初步学习证据，不自动长期续训。有限终点的影响、原V结构与多智能体非平稳性仍存在，本修订没有同时修复这些问题。', '',
        '## 一键命令与文件','',
        '`C:\\tool\\python\\python.exe scripts/exp098_request_weighted.py --phase all`：预算内运行/完整回合边界恢复；`--phase report`只生成本报告；`--phase check`仅核验。预算不会因重启清零。模型保存于新目录last.pt/best.pt，恢复要求本修订协议身份一致，不接受旧EXP098检查点。',
        '代码/协议：REQUEST_WEIGHTED_PROTOCOL.md、protocol.json；原始请求和费用：episodes/*.json；轻量逐步记录：compact/*.json；D/V目标：reward_updates.jsonl；T及各梯度：updates.jsonl；初始化：initialization.json；实际源码：execution_manifest.json；模型与账本哈希：local_manifest.json。',
        f"归档提交：{receipt.get('commit','见完成后的backup_receipt.json')}。权重只保留本机，不制作ZIP。",'']
    for name in ('training','validation'):
        if (figures/f'{name}.png').exists():text.append(f'![{name}](../../runs/results/EXP098_request_weighted/figures/{name}.png)')
    (DOC/'AI_RESEARCH_REVIEW_REQUEST_WEIGHTED.md').write_text('\n'.join(text)+'\n',encoding='utf8')
    r.write(ROOT/'local_manifest.json',{str(p):dict(bytes=p.stat().st_size,sha256=r.digest(p)) for p in [* (ROOT/'episodes').glob('*.json'),ROOT/'last.pt',ROOT/'best.pt'] if p.exists()})
