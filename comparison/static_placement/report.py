"""Raw evidence only; paired historical comparisons require exact identity checks."""
import gzip,json,shutil
import numpy as np
from edge_joint import runtime as core
from comparison.evaluate import REPO


def generate(root,report):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    p=core.read(root/'protocol.json');public=root/'public';public.mkdir(exist_ok=True);report.mkdir(parents=True,exist_ok=True)
    attempts=finished=0
    for f in (root/'jobs').glob('*/attempts.jsonl'):
        for line in f.read_text().splitlines():
            r=json.loads(line);attempts+=r['start'];finished+=not r['start']
    assert attempts<=336
    solved={};results={};pairs=[]
    for seed in p['seeds']:
        sf=root/f'solutions/baseline/seed{seed}/solution.json'
        if sf.exists():
            solved[seed]=core.read(sf);core.write(public/f'GA.seed{seed}.json',solved[seed])
            for name in ('inputs.json','feasibility.json'):
                shutil.copyfile(sf.parent/name,public/f'{name[:-5]}.seed{seed}.json')
        folder=root/f'jobs/seed{seed}'
        if not (folder/'receipt.json').exists():continue
        receipt=core.read(folder/'receipt.json');assert receipt['summary_sha256']==core.sha(folder/'summary.json')
        z=core.read(folder/'summary.json');assert z['complete'] and z['physical_gs']==168 and z['physical_seconds']==4040
        assert z['learning_before']==z['learning_after'] and z['new_gradients']==z['D_candidate_calls']==z['T_network_calls']==z['GASS_runtime_calls']==0
        assert len({r['active_matrix'] for r in z['rows']})==1 and z['S_calls']>0
        results[seed]=z;core.write(public/f'physical.seed{seed}.json',z)
        oldroot=REPO/p['baseline_results'][str(seed)];old=core.read(oldroot/'summary.json')
        oldreceipt=core.read(oldroot/'receipt.json');assert core.sha(oldroot/'summary.json')==oldreceipt['summary_sha256']
        assert z['source_sha256']==old['source_sha256'] and z['case']==old['job'].get('case',p['cases'][str(seed)])
        assert core.fp(core.read(folder/'effective_runtime.json'))==core.fp(core.read(oldroot/'effective_runtime.json'))
        with gzip.open(folder/'request_identity.json.gz','rt',encoding='utf8') as f:trace=json.load(f)
        with gzip.open(oldroot/'request_identity.json.gz','rt',encoding='utf8') as f:reference=json.load(f)
        assert trace==reference and z['plan_identity']==old['plan_identity']
        m,ref=z['metrics'],old['metrics']
        pairs.append(dict(seed=seed,requests_exactly_paired=len(trace),runtime_equal=True,source_model_equal=True,
            original_receipt_sha256=core.sha(oldroot/'receipt.json'),request_identity=z['request_identity'],
            static=m,proposed=ref,delta_pct={k:100*(m[k]/ref[k]-1) if ref[k] else None for k in ('task_e2e','task_penalized','completed_p99','total','holding','switch')},
            delta_reward=m['reward']-ref['reward']))
    for name in ('protocol.json','execution.json','preflight.json','protection_after.json','launch.json','forecast.json'):
        if (root/name).exists():shutil.copyfile(root/name,public/name)
    failures={f.parent.name:core.read(f) for f in (root/'jobs').glob('*/failure.json')}
    z=dict(complete=len(results)==2,physical_attempts=attempts,physical_finished=finished,physical_limit=336,
        new_gradients=0,pairs=pairs,failures=failures,solved_seeds=list(solved),completed_seeds=list(results))
    core.write(root/'summary.json',z);core.write(public/'summary.json',z)
    if solved:
        fig,axes=plt.subplots(len(solved),1,figsize=(11,4*len(solved)),squeeze=False)
        for ax,(seed,sol) in zip(axes[:,0],solved.items()):
            for r in sol['replications']:
                h=r['history'];ax.plot([x['generation'] for x in h],[1000*x['current_best'] for x in h],lw=.6,alpha=.7,label=f"rep {r['replication']} current min")
            ax.set(title=f'Seed {seed}: all original GA current-best traces',xlabel='Generation',ylabel='Estimated no-queue response (ms)');ax.legend(ncol=5,fontsize=6);ax.grid(alpha=.2)
        fig.tight_layout();fig.savefig(public/'GA.raw_fitness.png',dpi=150);plt.close(fig)
        fig,axes=plt.subplots(len(solved),3,figsize=(16,4*len(solved)),squeeze=False)
        for i,(seed,sol) in enumerate(solved.items()):
            a=sol['final_audit'];axes[i,0].bar(range(28),a['stage_replicas']);axes[i,0].set(title=f'{seed}: stage replicas',xlabel='Stage',ylabel='Copies')
            used=np.array(a['node_used']);capacity=np.array(a['node_capacity'])
            for j,label in enumerate(('RAM','SSD')):
                axes[i,j+1].bar(range(32),used[:,j],label='used');axes[i,j+1].plot(range(32),capacity[:,j],'.-',label='capacity');axes[i,j+1].set(title=f'{seed}: {label}',xlabel='Node',ylabel='GiB');axes[i,j+1].legend()
        fig.tight_layout();fig.savefig(public/'deployment_resources.png',dpi=150);plt.close(fig)
    if results:
        fig,axes=plt.subplots(len(results),2,figsize=(13,4*len(results)),squeeze=False)
        for i,(seed,current) in enumerate(results.items()):
            old=core.read(REPO/p['baseline_results'][str(seed)]/'summary.json')
            for label,result in (('Static GA + frozen learned S',current),('Original learned D/S/T',old)):
                rows=result['rows'];xs=[r['period'] for r in rows]
                axes[i,0].plot(xs,[r['reward_raw'] for r in rows],lw=.8,label=label)
                axes[i,1].plot(xs,[1000*r['true_completed_sum']/r['true_completed'] if r['true_completed'] else np.nan for r in rows],lw=.8,label=label+' completed')
                axes[i,1].plot(xs,[1000*r['e2e_penalized'] for r in rows],':',lw=.8,label=label+' penalty')
            for j,label in enumerate(('Original Reward','Request cohort E2E (ms)')):
                axes[i,j].set(title=f'Seed {seed}',xlabel='GS (one continuous 168-period episode)',ylabel=label);axes[i,j].legend(fontsize=6);axes[i,j].grid(alpha=.2)
        fig.tight_layout();fig.savefig(public/'physical.raw_reward_e2e.png',dpi=150);plt.close(fig)
    lines=['# 静态冗余部署：研究交接报告','',f'更新时间：{core.now().isoformat()}。实际物理尝试{attempts}/336GS，完成{finished}GS；新增梯度0。',
        '**状态：'+('两种子168GS基准验证全部完成。' if z['complete'] else '尚未完成全部物理验证，不宣布研究验收完成。')+'**','',
        '## 方法与原论文差异','',
        '完整逐项审计见[论文对应表](../../comparison/static_placement/PAPER_METHOD_AUDIT.md)。实现保留节点分组、逆时延概率选择、节点分段交叉及单节点变异。RAM/SSD共同限定可行域，全部28阶段覆盖替代云端兜底；交叉不可行则保留父代，变异保留唯一副本。结果直接来自搜索中观察到的合法染色体，不使用Agent-D或搜索后重建。',
        '适应度是无排队时延估计：最近可用固定路由传输、逐阶段工作/CPU、一次无线入口；没有真实KKT队列或最终返回链路。原论文使用节点实例上限、跳数传输和云端模型，本系统不完整复制这些物理假设。目标没有额外费用权重，与原环境Reward存在目标差异。',
        '样本来自四条独立训练需求过程，仅推进需求状态，不执行物理请求。10次SAA内部重复，每次8192个请求型抽样及65536个独立核验抽样；它们不是原论文500次全用户随机向量和100000次核验向量，不能声称相同统计精度。10种群、300代、0.8交叉、0.1变异固定不调参。只执行一轮有界SAA，不因gap或测试效果扩大搜索。','',
        '## 实际遗传搜索','',
        '|种子|求解秒|副本|初始最优估计ms（选定重复）|搜索最优估计ms|独立样本估计ms|gap参考通过|',
        '|---|---:|---:|---:|---:|---:|---|']
    for seed,s in solved.items():
        r=s['replications'][s['selected_replication']]
        lines.append(f"|{seed}|{s['seconds']:.3f}|{s['final_audit']['replicas']}|{1000*r['history'][0]['current_best']:.4f}|{1000*r['fitness']:.4f}|{1000*r['validation_fitness']:.4f}|{s['gap_reference_met']}|")
    lines+=['','原始每代每个体适应度、初末种群、交叉/变异次数、全部样本频数及RNG状态保存在solution.json。小实例64个二值矩阵穷举、21个合法解、双约束及独立逐项时延重算证据见preflight.json。','',
        '## 真实物理比较','',
        '|种子|方案|完成E2E ms|惩罚E2E ms|P95 ms|P99 ms|Reward|截尾/严重/残留|持有/初始/后续切换/总费|布局变化|',
        '|---|---|---:|---:|---:|---:|---:|---|---|---:|']
    for pair in pairs:
        for label,k in [('静态GA+学习型S','static'),('原学习型D/S/T','proposed')]:
            m=pair[k];lines.append(f"|{pair['seed']}|{label}|{1000*m['task_e2e']:.4f}|{1000*m['task_penalized']:.4f}|{1000*m['completed_p95']:.4f}|{1000*m['completed_p99']:.4f}|{m['reward']:.6f}|{m['censored']}/{m['severe']}/{m['terminal']}|{m['holding']:.6f}/{m['initial']:.6f}/{m['switch']:.6f}/{m['total']:.6f}|{m['changes']}|")
    lines+=['','比较仅在源last文件、有效World配置、计划身份和每条请求ID/用户/到达时刻/服务/接入节点完全匹配后生成。旧本文方案结果为已保护的672GS基准，未重新执行。不同策略后续队列自然分化。',
        '静态方案初始离线优化流程1次，含登记的10次内部SAA/GASS重复；物理期间重新优化0次、D候选0次、T推理0次。S采用成熟last并真实逐阶段调度。所有168步矩阵相同，后续切换费用为0。完整学习状态含优化器、target、Replay和RNG前后校验。',
        '静态控制只替代部署外层控制，调用原adaptive_training.episode和timing_physics.settle。关闭无用途D特征日志，以无网络常量满足原episode的未使用value返回契约；原D/T/V前向挂钩一旦触发立即报错。S观察和动作不作修改。原CPU/链路KKT、请求、费用与终点8秒结算照常执行。',
        '每8GS保存完整物理状态，首8GS结束后由新的独立进程恢复到第9步，未重复任何物理GS；并保留所有尚未结算请求。有限负峰、截尾与积压不会自动重跑。',
        '## 保护与局限','',
        '源代码基准a2d5dbcc8535e2278bf8403bc6596b72dfe5a43d；新分支comparison/static-redundant-placement。受保护文件完整清单、模型SHA、开始/结束哈希在本轮结果目录，末次校验结果见protection_after.json。源码仅新增comparison/static_placement，生产训练和既有场景不改动。',
        'GA最优估计的下降不证明真实KKT时延下降，也不证明全局最优。成熟S未针对静态布局重新训练；没有未来测试请求输入适应度。本文只是两种子基准实现验证，未完成五方案八场景性能比较，不开展自动算法改进。若静态更好或更差均保留原结果，不重新选矩阵。',
        '## 复现及恢复','',
        '```powershell',
        'python -B -m comparison.static_placement.evaluate --phase prepare',
        'python -B -m comparison.static_placement.evaluate --phase preflight',
        'python -B -m comparison.static_placement.evaluate --phase solve',
        'python -B -m comparison.static_placement.evaluate --phase run',
        'python -B -m comparison.static_placement.evaluate --phase pause',
        'python -B -m comparison.static_placement.evaluate --phase resume',
        'python -B -m comparison.static_placement.evaluate --phase report','```','',
        '物理run只登记基准两个种子，总上限336GS；不扫描场景。solve可显式指定--environment（复用已有场景键），仅离线求解，不能隐式扩展物理预算。已完成求解和receipt经身份核验后复用。',
        '本地原始结果：runs/results/comparison_evaluation/static_placement/；public为轻量原始曲线和统计，完整快照/请求账本/调度日志及模型不上传。',
        '![遗传适应度](../../runs/results/comparison_evaluation/static_placement/public/GA.raw_fitness.png)',
        '![副本与资源](../../runs/results/comparison_evaluation/static_placement/public/deployment_resources.png)',
        '![原始Reward与E2E](../../runs/results/comparison_evaluation/static_placement/public/physical.raw_reward_e2e.png)',
        '','## 工程失败记录','',json.dumps(failures,ensure_ascii=False,indent=2)]
    (report/'AI_RESEARCH_REVIEW.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    return z
