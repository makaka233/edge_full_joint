"""Final cross-seed decision, without any extra physics or model selection."""
from pathlib import Path
from collections import Counter
import numpy as np
from scripts import exp111_run as e
from scripts.exp109_report import aggregate,assessment
from scripts.exp110_report import metric_table
c,ROOT,DOC=e.c,e.ROOT,e.DOC


def report(p):
    results={f.stem:c.read(f) for f in (ROOT/'episodes').glob('*.json') if f.stem.startswith(('collect.','test.','extra.'))}
    status=c.read(ROOT/'progress.json').get('status') if (ROOT/'progress.json').exists() else 'registered'
    budget=e.prior.Engine(ROOT,p,ROOT).budget();logs={a:e.physics.rows_read(ROOT/f'updates/{a}.jsonl') for a in ('control','ranking')}
    equal=all(x['indices']==y['indices'] and x['content_hash']==y['content_hash'] for x,y in zip(logs['control'],logs['ranking']))
    assert equal
    full_updates=all(len(v)==1002 for v in logs.values());audit={}
    portable=ROOT/'published_compact';portable.mkdir(exist_ok=True)
    for n,z in results.items():
        m=z['metrics'];rows=z['rows'];ledger=z['ledger'];pen=[v for r in rows for v in r['penalized_delays']]
        comp=[r['finish']-r['arrival'] for r in ledger if r['finish'] is not None]
        assert len(ledger)==len(pen)==m['requests'] and len(comp)==m['completed']
        assert np.isclose(sum(comp),m['task_completed_sum']) and np.isclose(sum(pen),m['penalized_sum'])
        assert np.isclose(np.quantile(pen,.99),m['p99']) and np.isclose(np.quantile(comp,.99),m['completed_p99'])
        assert z['new_T_updates']==0 and z['T_initial']==z['T_final']
        audit[n]=dict(trace=z['trace_hash'],frozen=True,request_statistics_recomputed=True)
        keys=('period','requests','reward_raw','true_completed','true_completed_sum','e2e_penalized','t_action','q_centered','demand_rate',
            'demand_by_service','hot_service','holding_cost','switch_cost','backlog_in','backlog_out','censored','timing_observation','released_P','released_N','credit_available_micro','score_deadline')
        slim=[]
        for r in rows:
            v={k:r[k] for k in keys if k in r};v.update(P=sum(r['penalized_delays']),cpu_work=sum(x['work_pending'] for x in r['cpu']),
                actual_change=r['action']!='BOOTSTRAP' and r['old_matrix']!=r['active_matrix']);slim.append(v)
        c.write(portable/f'{n}.json',dict(rows=slim,metrics=m,case=z['case'],trace=z['trace_hash']))
    for prefix in ('test','extra'):
        for i in range(2):
            group=[z for n,z in results.items() if n.startswith(f'{prefix}.{i}.')]
            if group:
                assert len({z['trace_hash'] for z in group})==1 and len({z['rows'][0]['active_matrix'] for z in group})==1
    e.old.verify(p)
    c.write(ROOT/'statistics_audit.json',dict(trajectories=audit,identical_sampling_prefix=equal,full_equal_1002=full_updates,
        update_counts={a:len(v) for a,v in logs.items()},source_unchanged=True))
    c.write(ROOT/'sampling_exposure.json',{a:dict(Counter(i for r in v for i in r['indices'])) for a,v in logs.items()})
    outcomes={};all_complete=True
    for seed,prefix,arms in [(20261117,'test',('before','control','ranking')),(20261113,'extra',('control','ranking'))]:
        complete=all(f'{prefix}.{i}.{a}' in results for i in range(2) for a in (*arms,'2h'))
        if not complete:all_complete=False;continue
        base=[results[f'{prefix}.{i}.2h'] for i in range(2)]
        o={a:assessment([results[f'{prefix}.{i}.{a}'] for i in range(2)],base) for a in arms}
        rank=[results[f'{prefix}.{i}.ranking'] for i in range(2)];ctrl=[results[f'{prefix}.{i}.control'] for i in range(2)]
        direct=assessment(rank,ctrl)
        benefit=direct['reliable'] and all(direct[k]<=0 for k in ('completed_delta_pct','penalized_delta_pct','total_delta_pct')) and any(direct[k]<-1e-8 for k in ('completed_delta_pct','penalized_delta_pct','total_delta_pct'))
        outcomes[str(seed)]=dict(against_2h=o,ranking_vs_control=direct,replicated_benefit=benefit,
            per_scene={a:[assessment([results[f'{prefix}.{i}.{a}']],[base[i]]) for i in range(2)] for a in arms})
    promoted=all_complete and full_updates and all(v['against_2h']['ranking']['passed'] and v['replicated_benefit'] for v in outcomes.values())
    merged={}
    if all_complete:
        for a in ('control','ranking','2h'):merged[a]=aggregate([results[f'{prefix}.{i}.{a}'] for prefix in ('test','extra') for i in range(2)])
    finished=status=='complete' and all_complete and full_updates
    c.write(ROOT/'outcome.json',dict(status=status,execution_complete=finished,promoted=promoted,seeds=outcomes,request_weighted_cross_seed=merged,budget=budget))
    labels=c.read(ROOT/'labels.json')['pairs'] if (ROOT/'labels.json').exists() else []
    figures(results,logs,labels)
    manifest={str(f):dict(bytes=f.stat().st_size,sha256=c.sha(f)) for d in ('models','states','episodes') for f in (ROOT/d).glob('*') if f.is_file()}
    c.write(ROOT/'local_manifest.json',dict(files=manifest,local_only=True))
    elapsed=sum(x['seconds'] for x in e.physics.rows_read(ROOT/'sessions.jsonl'));c.write(ROOT/'runtime.json',dict(supervised_seconds=elapsed,at=c.now().isoformat()))
    verdict=('执行完整完成；'+('晋级通过：支持作为可选的成熟模型后期T训练改进。' if promoted else '晋级未通过：不再调整辅助损失或启动同类诊断，保留EXP110正面结果。')) if finished else f'执行状态：{status}；尚无完整晋级结论。'
    lines=['# EXP111：动作排序辅助学习的跨种子复现与最终晋级','',verdict,'',
        '## 目标与实验身份','',
        '目标是在维持任务时延和可靠性的条件下，减少不必要的部署变化及资源费用。D产生合法28×32矩阵，S逐请求逐阶段调度，T自主KEEP/REDEPLOY。work060、32节点、3500用户、Finish-PF/KKT、原Reward、54维输入及唯一候选规则不变。24秒代表窗口对应2宏观小时，168步终点仅8秒tail，不能称为逐秒真实14天流量仿真。','',
        f'基准提交：`{p["base"]}`。Seed17源为`{e.SOURCE}/models/last.pt`，完整恢复网络、target、Adam、Replay、RNG，实际D/S版本`{p["source_DS_version"]}`。模型SHA和完整恢复/Q复现见zero_audit.json。Seed13直接读取EXP110两臂last，按EXP110原协议校验；没有将EXP111协议冒充旧模型身份。全部历史证据只读。','',
        'EXP107是两个种子从随机初始化分阶段训练的成果；EXP110/111是成熟模型上额外的T离线训练；从随机初始化全过程采用Ranking尚未验证。不能把本轮结果移植为从零Ranking收敛。','',
        '## 固定方法与预算','',
        'Seed17三个新自然训练回合由原冻结T贪心采集。选点只根据动作前观测：每回合最大旧减候选压力差、一个相隔至少16步的最接近零差点，p2..159，规则预登记、点位在分支前封存，不因收益大小重抽场景。六点首动作K/R不同，其后同源T，8步加1普通结算步，不tail。标签含8步费用、8批请求P及首动作影响的上批信用，是短期后续策略比较而非168步最优Q。','',
        '两臂同源学习状态、501条事实和96条分支转移、相同TD采样序列，各1002更新。Control alpha=0；Ranking alpha=0.1，损失为原DDQN Huber+alpha×mean relu(|delta|−sign(delta)×(qR−qK))。保持当前D/S版本均匀Replay、原目标同步、lambda=1、gamma=1、b0及训练来源C0/P0。没有修改推理动作。所有标签保留。','',
        f'实际尝试/完成{budget["attempted"]}/{budget["completed"]}GS，上限3600；tail {budget["tail_attempted"]}/{budget["tail_completed"]}秒；D/S/T新增更新{budget["D"]}/{budget["S"]}/{budget["T"]}，工程更新{budget["engineering_T"]}。监督会话{elapsed/60:.2f}分钟，完整执行日志含失败尝试；实现编辑耗时不在进程计时中。','',
        f'两臂日志数量：{ {a:len(v) for a,v in logs.items()} }；完整1002次索引/内容一致核验={full_updates and equal}。历史更新及历史经验不冒充新增数据，采样曝光记录见sampling_exposure.json。','',
        '## 六个真实物理标签','', '|状态|K/R八批惩罚ms|K/R费用|U_R−U_K|K/R严重/截尾|','|---|---|---|---:|---|']
    for pair in labels:
        k,r=pair['K'],pair['R'];lines.append(f'|{pair["id"]}|{1000*k["P"]/k["request_n"]:.6f}/{1000*r["P"]/r["request_n"]:.6f}|{k["cost"]:.6f}/{r["cost"]:.6f}|{pair["delta_utility"]:.10f}|{k["severe"]}/{r["severe"]}；{k["censored"]}/{r["censored"]}|')
    for seed,prefix in [(20261117,'test'),(20261113,'extra')]:
        lines+=['',f'## Seed{seed}独立结果','']+metric_table({n:z for n,z in results.items() if n.startswith(prefix+'.')})
        if str(seed) in outcomes:
            o=outcomes[str(seed)];lines+=['','|策略|完成相对2h%|惩罚相对2h%|总费相对2h%|时延/可靠/费用|主验收|','|---|---:|---:|---:|---|---|']
            for a,v in o['against_2h'].items():lines.append(f'|{a}|{v["completed_delta_pct"]:.6f}|{v["penalized_delta_pct"]:.6f}|{v["total_delta_pct"]:.6f}|{v["delay"]}/{v["reliable"]}/{v["cost"]}|{v["passed"]}|')
            d=o['ranking_vs_control'];lines+=['',f'Ranking对Control：完成{d["completed_delta_pct"]:+.6f}%，惩罚{d["penalized_delta_pct"]:+.6f}%，总费{d["total_delta_pct"]:+.6f}%；逐场景可靠性不劣={d["reliable"]}；本轮保守的性能—费用不劣且至少一项改善复现判定={o["replicated_benefit"]}。','']
    lines+=['','## Seed13历史三者权衡（仅旧同流结果）','',
        'EXP110两个旧独立场景：before完成392.784321ms、总费71.946489、变化101；Control完成390.562891ms、总费73.149793、变化265；Ranking完成390.534503ms、总费72.279859、变化162。三者均无严重/截尾。Ranking比before更快但更贵，比Control保持近似时延而更省；本轮新增场景只执行既定三臂，不把旧before与新场景比较冒充同流效应。旧失败回归仅引用EXP110（400.595671ms、严重0、截尾0），不进入新测试或选模。','',
        '## 跨种子请求加权结果','', '|策略|完成E2E ms|惩罚E2E ms|完成/到达|变化|switch|total|','|---|---:|---:|---|---:|---:|---:|']
    for a,m in merged.items():lines.append(f'|{a}|{m["task_e2e"]*1000:.6f}|{m["task_penalized"]*1000:.6f}|{m["completed"]}/{m["requests"]}|{m["changes"]}|{m["switch"]:.6f}|{m["total"]:.6f}|')
    lines+=['','合并使用真实完成时延和/完成数、P/到达数，不平均种子或回合均值；逐种子失败不能由合并掩盖。P99来自请求样本。可靠性逐场景比较，censor/drop/terminal可能重叠不相加，severe沿用原Reward≤−20。total为资源代理，不含D候选推理费，不是货币或实测能耗。','',
        '## 完整保持行为','', '|轨迹|完整保持小时列表|末尾右删失小时|完成率|','|---|---|---:|---:|']
    for n,z in results.items():
        if n.startswith('collect.'):continue
        m=z['metrics'];h=m['holding_intervals'];lines.append(f'|{n}|{h["complete_hours"]}|{h["right_censored_hours"]}|{m["completion_rate"]:.8f}|')
    lines+=['','完整保持段与末段右删失分开，命令与实际变化分别统计；KEEP仍调用D候选。','', '## 原始曲线','']
    for f in sorted((ROOT/'figures').glob('*.png')):lines+=['',f'![{f.stem}](../../{f.as_posix()})']
    lines+=['','所有点保留、不平滑、不裁剪负峰。独立回合断线；冻结采集曲线不是参数收敛曲线，离线更新损失不能替代独立物理评价。','',
        '## 最终决定与复现','',verdict,'',
        '晋级成功仅支持将Ranking作为有实验依据的可选后期T改进进入论文方案对比，不自动启动长训。未晋级则保持原算法及EXP110正面记录，不继续调损失或新增相似实验。两个种子、有限场景仍不是理论收敛保证。','',
        '```powershell',r'C:\tool\python\python.exe scripts/exp111_run.py --phase all',r'C:\tool\python\python.exe scripts/exp111_run.py --phase pause',r'C:\tool\python\python.exe scripts/exp111_run.py --phase resume',r'C:\tool\python\python.exe scripts/exp111_run.py --phase report','```','',
        '暂停在完整任务结束后生效。完整物理状态和学习检查点按协议验证；未提交梯度不自动重做，预算不清零。完整账本/模型留本地，local_manifest.json列位置与哈希；轻量原始曲线、标签及更新日志随Git归档。代码提交见code_receipt.json，最终提交与远端核验见backup_receipt.json。']
    if (ROOT/'error.json').exists():lines+=['','## 失败记录','', '```',c.read(ROOT/'error.json')['trace'],'```']
    (DOC/'AI_RESEARCH_REVIEW.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    assert budget['attempted']<=3600 and budget['T']<=2004 and budget['D']==budget['S']==0
    if status in ('complete','incomplete'):c.write(ROOT/'completion_receipt.json',dict(status=status,execution_complete=finished,promoted=promoted,budget=budget,at=c.now().isoformat(),next_action='none; fixed endpoint'))


def figures(results,logs,labels):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False})
    folder=ROOT/'figures';folder.mkdir(exist_ok=True)
    for prefix in ('collect.','test.0.','test.1.','extra.0.','extra.1.'):
        group={n:z for n,z in results.items() if n.startswith(prefix)}
        if not group:continue
        fig,axes=plt.subplots(7,1,figsize=(14,15),sharex=True,layout='constrained')
        for n,z in group.items():
            rows=z['rows'];offset=int(n.split('.')[1])*168 if prefix=='collect.' else 0;x=[r['period']+offset for r in rows]
            values=[[r['reward_raw'] for r in rows],[r['true_completed_sum']/r['true_completed']*1000 if r['true_completed'] else np.nan for r in rows],
                [r['e2e_penalized']*1000 for r in rows],[r['demand_rate'] for r in rows],
                [sum(q['work_pending'] for q in r['cpu']) for r in rows],[np.nan if r['period']==1 else r['t_action'] for r in rows],
                [np.nan if r['q_centered'] is None else r['q_centered'][1]-r['q_centered'][0] for r in rows]]
            for ax,y in zip(axes,values):ax.plot(x,y,'.-',lw=.65,ms=1.4,label=n);ax.grid(alpha=.2)
        for ax,label in zip(axes,['原Reward','完成E2E/ms','惩罚E2E/ms','需求请求/s','CPU积压','T动作K0/R1','qR−qK']):ax.set_ylabel(label)
        axes[0].legend();axes[0].set_title('EXP111 '+prefix+(' 冻结采集，非收敛曲线' if prefix=='collect.' else ' 独立评价'))
        axes[-1].set_xlabel('环境步；24秒代表窗口=2宏观小时，完整168步终点8秒tail；回合断线')
        fig.savefig(folder/(prefix.rstrip('.')+'.png'),dpi=130);plt.close(fig)
    if any(logs.values()):
        fig,axes=plt.subplots(3,1,figsize=(12,10),layout='constrained')
        for arm,rows in logs.items():
            if not rows:continue
            x=[r['new_update'] for r in rows]
            axes[0].plot(x,[r['loss'] for r in rows],label=arm,lw=.7);axes[1].plot(x,[r['rank_loss'] for r in rows],label=arm,lw=.7)
            for i in range(6):axes[2].plot(x,[r['rank_gap'][i] for r in rows],label=f'{arm}.{i}',lw=.6)
        for ax,label in zip(axes,['总损失','未乘权重排序损失','六点qR−qK']):ax.set_ylabel(label);ax.legend(fontsize=7,ncol=3)
        axes[-1].set_xlabel('真实新增T更新；不是物理GS');fig.savefig(folder/'training.png',dpi=140);plt.close(fig)
    if labels:
        fig,ax=plt.subplots(figsize=(12,5),layout='constrained');ax.bar(range(6),[x['delta_utility'] for x in labels]);ax.set_xticks(range(6),[x['id'] for x in labels]);ax.axhline(0,color='gray');ax.set_ylabel('U_R−U_K');ax.set_title('六个真实8步物理标签，全部正负保留');fig.savefig(folder/'labels.png',dpi=140);plt.close(fig)
        fig,axes=plt.subplots(6,2,figsize=(14,16),layout='constrained')
        points=c.read(ROOT/'selection_sealed.json')['points']
        for i,point in enumerate(points):
            for a in (0,1):
                z=c.read(ROOT/f'episodes/pair.{i}.{a}.json');rows=[r for r in z['rows'] if point['period']<=r['period']<point['period']+8]
                axes[i,0].plot([r['period'] for r in rows],[r['reward_raw'] for r in rows],'.-',label='KEEP' if a==0 else 'REDEPLOY')
                axes[i,1].plot([r['period'] for r in rows],[r['e2e_penalized']*1000 for r in rows],'.-')
            axes[i,0].set_title(point['id']);axes[i,0].set_ylabel('原Reward');axes[i,1].set_ylabel('惩罚E2E/ms')
        axes[0,0].legend();fig.supxlabel('原回合环境步；每步24秒代表窗口，分支之间断线，无额外tail')
        fig.savefig(folder/'paired_raw.png',dpi=130);plt.close(fig)
