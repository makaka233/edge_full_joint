"""Finalize real partial/full evidence without executing or retrying any physics."""
import sys
from pathlib import Path
if __package__ in (None,''):sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json
from datetime import datetime
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scripts import exp105_common as c, exp105_run as run


def main():
    root=run.ROOT;p=c.read(root/'protocol.json');run.report(p)
    receipt=c.read(root/'completion_receipt.json');budget=receipt['budget']
    jobs=[json.loads(s) for s in (root/'jobs.jsonl').read_text(encoding='utf8').splitlines()]
    attempts=[json.loads(s) for s in (root/'attempts.jsonl').read_text(encoding='utf8').splitlines()]
    prefix=root/'prefix/train.T2.jsonl';rows=[]
    if prefix.exists():rows=[json.loads(s)['previous_scored'] for s in prefix.read_text(encoding='utf8').splitlines()]
    t2logs=root/'updates/train.T2.jsonl';logs=[json.loads(s) for s in t2logs.read_text().splitlines()] if t2logs.exists() else []
    formal=[z for z in attempts if not z['start'] and z['run'].startswith('train.')]
    receipt.update(actual_training_gs=len(formal),actual_fixed_evaluation_gs=sum(not z['start'] and z['run'].startswith('val.') for z in attempts),
        actual_fresh_evaluation_gs=sum(not z['start'] and z['run'].startswith('test.') for z in attempts),
        measured_job_seconds=sum(j['seconds'] for j in jobs),report_finalized_at=c.now().isoformat())
    c.write(root/'completion_receipt.json',receipt)
    parts=[]
    for folder,pattern,title in [(Path('runs/results/EXP104/compact'),'A.train.*.json','历史EXP104 A：168步，未重跑'),
                                 (root/'compact','train.T1.json','本轮T1：168步'),
                                 (root/'compact','train.DS2.*.json','本轮D/S2：168步')]:
        zz=[c.read(f) for f in sorted(folder.glob(pattern))]
        if zz:parts.append((title,[r for z in zz for r in z['rows']]))
    if rows:parts.append(('本轮T2：已结算1–46步；第47步已推进但未完整结算',rows))
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False})
    fig,axes=plt.subplots(len(parts),2,figsize=(15,3*len(parts)),squeeze=False)
    for aa,(title,rr) in zip(axes,parts):
        for ax,k,mul,label in zip(aa,['reward_raw','e2e_penalized'],[1,1000],['原始Reward','到达批次惩罚E2E / ms']):
            ax.plot(range(1,len(rr)+1),[r[k]*mul for r in rr],lw=.8);ax.set_title(title+'\n'+label)
            ax.grid(alpha=.2);ax.set_xlabel('阶段内环境步，每步24秒代表窗口')
    fig.tight_layout();fig.savefig(root/'figures/training_raw.png',dpi=145);plt.close(fig)
    partial=None
    if rows:
        partial=dict(complete_episode=False,physical_steps=sum(z['run']=='train.T2' for z in formal),
            settled_cohorts=len(rows),unscored_last_cohort=True,extra_tail=0,
            raw_rows=rows,update_count=len(logs),last_recorded_update=logs[-1]['update'] if logs else None,
            metrics_scope='only released cohorts; not full168 or true terminal statistics',
            requests=sum(r['requests'] for r in rows),penalized_sum=sum(sum(r['penalized_delays']) for r in rows),
            censored=sum(r['censored'] for r in rows),dropped=sum(r['drops'] for r in rows),severe=sum(r['reward_raw']<=-20 for r in rows),
            reward_sum=sum(r['reward_raw'] for r in rows),terminal=None)
        c.write(root/'T2_partial_evidence.json', {k:v for k,v in partial.items() if k!='raw_rows'})
        fields=('period','action','t_action','t_epsilon','q_centered','reward_raw','requests','completed','censored','drops',
                'e2e_completed','e2e_penalized','p99','holding_cost','switch_cost','backlog_in','backlog_out','active_matrix','old_matrix')
        c.write(root/'compact/T2.failed_prefix.json',dict(complete=False,metrics_scope=partial['metrics_scope'],
                 rows=[{k:r.get(k) for k in fields} for r in rows],physical_steps=partial['physical_steps']))
    outcome=c.read(root/'outcome.json')
    evaluations=[c.read(f) for f in sorted((root/'compact').glob('val.*.json'))]
    if evaluations:
        fig,axes=plt.subplots(len(evaluations),3,figsize=(16,3*len(evaluations)),squeeze=False)
        for aa,z in zip(axes,evaluations):
            for ax,k,mul,label in zip(aa,['reward_raw','e2e_penalized','p99'],[1,1000,1000],['原始Reward','到达批次惩罚E2E ms','到达批次P99 ms']):
                ax.plot([r['period'] for r in z['rows']],[r[k]*mul for r in z['rows']],lw=.7)
                ax.set_title(z['run']+' '+label);ax.set_xlabel('环境步，每步24秒代表窗口');ax.grid(alpha=.2)
        fig.tight_layout();fig.savefig(root/'figures/fixed_evaluation_raw.png',dpi=145);plt.close(fig)
    fixed=list(outcome['fixed'].items())
    fig,axes=plt.subplots(2,2,figsize=(13,8))
    for ax,k,label in zip(axes.flat,['changes','holding','switch','total'],['实际布局变化','持有费用','后续切换费用','总资源费用']):
        ax.bar(range(len(fixed)),[m[k] for _,m in fixed]);ax.set_title(label)
        ax.set_xticks(range(len(fixed)),[n for n,_ in fixed],rotation=25,ha='right',fontsize=8);ax.grid(axis='y',alpha=.2)
    fig.suptitle('同一已见固定场景；本轮只完成T1与D/S2评价')
    fig.tight_layout();fig.savefig(root/'figures/fixed_deployment_cost.png',dpi=145);plt.close(fig)
    if receipt['status']!='completed':
        conclusion='本轮按预登记安全规则停止，未完成第二次T训练及六组新场景评价。D/S第二次短回合更新保持了接近阶段A的固定评价性能，但T2出现严重负峰和截止截尾；完整交替方式目前尚未获得充分支持，不建议据此直接启动大规模从零长训。'
        outcome.update(conclusion=conclusion,actual_training_gs=len(formal),independent_evaluation_complete=False,
                       safe_stop=True,T2_partial=partial and {k:v for k,v in partial.items() if k!='raw_rows'},
                       recoverable_formal_updates=dict(D=21,baseline=21,S=1344,T=334),executed_formal_T_updates=budget['T'])
        c.write(root/'outcome.json',outcome)
    else:conclusion=outcome['conclusion']
    text=(run.DOC/'AI_RESEARCH_REVIEW.md').read_text(encoding='utf8')
    title,_,body=text.partition('\n\n');body=body[body.find('\n\n')+2:]
    overview=[conclusion,'',
        f"**实际完成量**：新增正式训练{len(formal)}/504步；固定检查点评价{receipt['actual_fixed_evaluation_gs']}/504步；新场景评价{receipt['actual_fresh_evaluation_gs']}/1008步；从零入口烟测80步。总尝试/完成{budget['attempted']}/{budget['completed']}步，硬上限2200；没有自动重试。",
        f"正式执行D/价值基线/S/T更新为{budget['D']}/{budget['baseline']}/{budget['S']}/{budget['T']}；工程烟测1/1/64/16另计。运行子进程合计{receipt['measured_job_seconds']/60:.2f}分钟，登记至停止{receipt['elapsed_seconds']/60:.2f}分钟。",
        '', '## 安全停止的具体证据','']
    if partial:
        r=rows[-1];overview += [f"T2已经推进47步，在第47步结束时获得第46个到达cohort的截止评分：Reward={r['reward_raw']:.9f}，惩罚E2E={r['e2e_penalized']*1000:.6f}ms，{r['requests']}个请求中{r['censored']}个超过原截止。原Reward≤−20触发登记的严重槽停止；不是因为普通1%波动停止。",
            '第42步执行R，43–46步为KEEP；正常窗口末积压依次为6、8、16、33、98。这是已记录的响应过程，不是同状态物理反事实，不能由此唯一归因于T、候选质量或旧Replay。98是正常窗口末在途数，不是世界终点残留；未添加tail，也没有将未结算第47批任务按0延迟记入。',
            f"T2已释放的{partial['settled_cohorts']}批请求共{partial['requests']}个，惩罚分子{partial['penalized_sum']:.6f}秒，部分原Reward和{partial['reward_sum']:.6f}；这些只描述已结算前缀，不能与完整168步评价直接比较。",
            f"T2真实执行{len(logs)}次更新（累计计数末值{partial['last_recorded_update']}），日志保留。由于停止发生在完整回合检查点之前，这78次更新的进程内参数及物理环境未保存为可恢复检查点。最后完整`models/DS2.pt`保留D672、价值基线672、S43008、T2880累计更新及全部优化器/Replay/随机状态；其中本轮可完整恢复D21、基线21、S1344、T334。不得把实际执行412次T更新说成均可完整恢复。",
            '最终`last.pt`不存在，不用best或DS2冒充完成T2的最终模型。六组fresh评价未启动，对新场景的1%与费用验收为**未评估**，而非已经通过或已经证明失败。',
            '', '|阶段|本轮训练步|D/基线/S/T新增更新|固定评价完成E2E ms|原Reward总和|总费用|',
            '|---|---:|---|---:|---:|---:|',
            '|起点：EXP104 A（历史）|0|0/0/0/0|393.5746|-697.783853|40.009056|',
            '|T第一次训练|168|0/0/0/334|409.7294|-718.117460|39.527705|',
            '|D/S第二次训练|168|21/21/1344/0|394.5057|-696.998976|38.033548|',
            '|T第二次训练（中断）|47|0/0/0/78|未评价|未评价|未评价|',
            '', '表中T阶段评价采用自主T，D/S阶段采用固定2h，策略不同，不把这些点连成同一策略的单调学习曲线。固定场景D/S2相对阶段A完成均值增加约0.237%，费用下降约4.94%；相对成熟387.4088ms仍有约1.832%差距。T1的固定评价退化约4.105%，随后T2出现严重负峰，不能仅凭费用下降宣称完整交替学习成功。']
    overview+=['','## 从零入口的实际交付状态','',
        '两种子完整分阶段入口已经实现并登记，随机初始化真实80步烟测和完整学习状态恢复核验通过；没有自动启动两种子长训。以下安全包装入口会拒绝自动重试已经触发安全停止的实验，避免重复同一失败轨迹。',
        r'只查看两种子计划：`C:\tool\python\python.exe scripts/exp105_entry.py --phase plan`。',
        r'用户明确决定启动两种子正式从零训练时：`C:\tool\python\python.exe scripts/exp105_entry.py --phase from-zero`。同命令仅支持未触发安全停止时的完整回合边界恢复。',
        r'完整重建本报告及失败前缀图：`C:\tool\python\python.exe scripts/exp105_entry.py --phase report`。',
        '本轮有界实验已经触发停止，`--phase all`会拒绝自动续跑。任何后续重演需另行明确授权和登记；本轮不会自动消耗剩余物理额度。',
        '', '## 下一步决定','',
        '当前不建议直接进入大规模从零训练：已有D/S短回合学习能力和T冻结D/S学习能力，尚不能由本次中断实验推导出稳定交替能力。保留已完成入口、完整阶段检查点和失败证据，本轮到此结束；不再追加局部诊断、另一算法或权重搜索。',
        '这不是把一次普通时延波动当作方案失败；停止来自提前登记的严重槽。也不等于证明所有交替训练不可能成功。最终收敛与独立费用—时延要求仍未验证。','']
    text=title+'\n\n'+'\n'.join(overview)+'\n\n'+body
    # Do not offer the unguarded entry as a safe retry after a registered stop.
    text=text.replace(r'本轮一键执行/完整边界恢复：`C:\tool\python\python.exe scripts/exp105_run.py --phase all`。',
                      '本轮已安全停止，禁止自动重复；安全入口见前文。')
    text=text.replace(r'只重建本轮报告：`C:\tool\python\python.exe scripts/exp105_run.py --phase report`。',
                      r'完整重建报告：`C:\tool\python\python.exe scripts/exp105_entry.py --phase report`。')
    text=text.replace(r'用户本地启动/完整边界恢复两种子长训：`C:\tool\python\python.exe scripts/exp105_staged.py --phase all`。',
                      r'用户本地启动/完整边界恢复两种子长训：`C:\tool\python\python.exe scripts/exp105_entry.py --phase from-zero`。')
    for name in ('fixed_evaluation_raw.png','fixed_deployment_cost.png'):
        if name not in text:text+=f'\n\n![{name}](../../runs/results/EXP105/figures/{name})\n'
    (run.DOC/'AI_RESEARCH_REVIEW.md').write_text(text,encoding='utf8')
    audit=c.read(root/'completion_audit.json');audit.update(report_finalized_at=c.now().isoformat(),
        elapsed_to_report_seconds=(c.now()-datetime.fromisoformat(p['started'])).total_seconds(),
        safe_stop=receipt['status']!='completed',independent_evaluation_complete=len(list((root/'episodes').glob('test.*.json')))==6,
        actual_training_gs=len(formal),T2_live_state_not_recoverable=bool(partial),safe_entry='scripts/exp105_entry.py')
    c.write(root/'completion_audit.json',audit)
    c.write(root/'delivery_manifest.json',dict(execution_commit='a52cfe08c150a9f971fba1226dd93a5bc855285d',
        source_execution_unchanged=True,postprocessing_only={str(f):c.sha(f) for f in [Path(__file__),Path('scripts/exp105_entry.py')]},
        backup_scope='code, protocol, compact including failed prefix, figures, logs, audits; weights and full ledgers local'))
    print('Finalized',receipt['status'],'training',len(formal),'physical',budget['completed'],'no new physics')


if __name__=='__main__':main()
