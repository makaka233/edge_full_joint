"""Only complete paired observations become comparison curves; missing stays missing."""
import gzip
import json
from pathlib import Path
import shutil
import numpy as np
from edge_joint import runtime as core
from comparison.evaluate import REPO
from .registry import REPORT

NAMES={'proposed':'Learned D/S/T','deterministic':'Frozen D/T + deterministic scheduling'}


def completed(root):
    result={}
    for f in (root/'jobs').glob('*/receipt.json'):
        receipt=core.read(f);z=f.parent/'summary.json'
        assert core.sha(z)==receipt['summary_sha256']
        value=core.read(z);assert value['complete'] and value['physical_gs']==168 and value['physical_seconds']==4040
        result[value['job']['id']]=value
    return result


def pair(root,environment,seed,results):
    names=[f'{environment}.{method}.{seed}' for method in ('proposed','deterministic')]
    if not all(n in results for n in names):return None
    a,b=(results[n] for n in names)
    assert a['request_identity']==b['request_identity'] and a['plan_identity']==b['plan_identity']
    traces=[]
    for n in names:
        with gzip.open(root/f'jobs/{n}/request_identity.json.gz','rt',encoding='utf8') as f:traces.append(json.load(f))
    assert traces[0]==traces[1],'Same seed alone is insufficient: request tuples differ'
    assert core.fp(core.read(root/f'jobs/{names[0]}/effective_runtime.json'))==core.fp(core.read(root/f'jobs/{names[1]}/effective_runtime.json'))
    am,bm=a['metrics'],b['metrics']
    return dict(environment=environment,seed=seed,request_identity=a['request_identity'],exact_requests_paired=len(traces[0]),
        delta_pct={k:100*(bm[k]/am[k]-1) if am[k] else None for k in ('task_e2e','task_penalized','completed_p99','total','switch')},
        delta_reward=bm['reward']-am['reward'],
        P1={k:am[k] for k in ('requests','completed','task_e2e','task_penalized','completed_p95','completed_p99','reward','severe','censored','dropped','terminal','total','holding','switch','changes','keep','redeploy')},
        P3={k:bm[k] for k in ('requests','completed','task_e2e','task_penalized','completed_p95','completed_p99','reward','severe','censored','dropped','terminal','total','holding','switch','changes','keep','redeploy')},
        S_Q_audit=a['q_diagnostics'])


def baseline_gate(root):
    p=core.read(root/'protocol.json');results=completed(root);checks=[]
    for seed in p['seeds']:
        paired=pair(root,'baseline',seed,results);assert paired is not None
        name=f'baseline.proposed.{seed}';z=results[name]
        oldpath=REPO/f'runs/results/EXP115/multi/seed{seed}/episodes/test.0.last.json'
        old=core.read(oldpath);assert len(old['rows'])==168
        for row,reference in zip(z['rows'],old['rows']):
            for key in ('action','active_matrix','candidate_matrix','t_action'):
                if key in reference:assert row[key]==reference[key],(seed,row['period'],key)
            for key in ('reward_raw','e2e_completed','e2e_penalized','holding_cost','switch_cost'):
                np.testing.assert_allclose(row[key],reference[key],atol=1e-10,rtol=0,err_msg=f'{seed} {row["period"]} {key}')
        with gzip.open(root/f'jobs/{name}/request_identity.json.gz','rt',encoding='utf8') as f:trace=json.load(f)
        expected=[[i,int(u[0]),u[3],int(u[2]),int(u[1])] for i,u in enumerate(u for row in old['rows'] for u in row['arriving_users'])]
        assert trace==expected
        checks.append(dict(seed=seed,passed=True,original_result_sha256=core.sha(oldpath),source=oldpath.relative_to(REPO).as_posix(),
                           all_168_rows_and_requests_equal=True,tolerance=dict(atol=1e-10,rtol=0),pair=paired))
    core.write(root/'baseline_gate.json',dict(passed=True,physical_gs=672,checks=checks))


def generate(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    p=core.read(root/'protocol.json');results=completed(root);public=root/'public';public.mkdir(exist_ok=True)
    pairs=[]
    for env in p['environments']:
        for seed in p['seeds']:
            paired=pair(root,env['key'],seed,results)
            if paired:pairs.append(paired)
    lookup={(v['environment'],v['seed']):v for v in pairs}
    attempted=finished=0
    for f in (root/'jobs').glob('*/attempts.jsonl'):
        for line in f.read_text().splitlines():
            r=json.loads(line);attempted+=bool(r['start']);finished+=not r['start']
    assert attempted<=p['hard_limit']
    remaining=[j for j in p['jobs'] if j['id'] not in results]
    failures={f.parent.name:core.read(f) for f in (root/'jobs').glob('*/failure.json')}
    z=dict(complete=len(results)==len(p['jobs']),nominal_points=len(p['points']),unique_environments=len(p['environments']),
        jobs_complete=len(results),jobs_registered=len(p['jobs']),attempted_gs=attempted,finished_gs=finished,
        hard_limit=p['hard_limit'],new_gradients=0,pairs=pairs,remaining=remaining,failures=failures)
    core.write(root/'summary.json',z);core.write(public/'summary.json',z)
    for f in ('protocol.json','execution_manifest.json','runtime_zero.json','baseline_gate.json','protection_after.json','progress.json'):
        if (root/f).exists():shutil.copyfile(root/f,public/f)
    zero=core.read(root/'preflight.json')
    core.write(public/'preflight.json',zero)
    for name,value in results.items():core.write(public/f'results/{name}.json',value)
    # Main graphs: two model seeds remain separate panels; no mean hides failures.
    for family in ('S1','S2','S3','S4','S5','S6','S7','S8'):
        axes_keys=[k for k in p['levels'] if k.startswith('S5')] if family=='S5' else [family]
        for metric,label in [('task_e2e','Completed E2E (ms)'),('task_penalized','Penalty E2E (ms)'),
                             ('reward','Original Reward'),('completed_p99','Completed P99 (ms)'),('severe','Severe Reward periods')]:
            fig,axes=plt.subplots(2,len(axes_keys),figsize=(7*len(axes_keys),8),squeeze=False);count=0
            for i,seed in enumerate(p['seeds']):
                for j,axis in enumerate(axes_keys):
                    rows=[]
                    for point in p['points']:
                        if point['axis']!=axis:continue
                        env=next(e for e in p['environments'] if e['fingerprint']==point['fingerprint'])
                        paired=lookup.get((env['key'],seed))
                        if not paired:continue
                        x=point['value']
                        if axis=='S6':x=next(r['stage_cv_mean'] for r in zero['reports'] if r['seed']==seed and r['key']==env['key'])
                        rows.append((x,paired));count+=1
                    rows.sort(key=lambda a:a[0])
                    for method,tag in (('proposed','P1'),('deterministic','P3')):
                        axes[i,j].plot([r[0] for r in rows],[r[1][tag][metric]*(1000 if metric in ('task_e2e','task_penalized','completed_p99') else 1) for r in rows],'.-',label=NAMES[method])
                    axes[i,j].set_title(f'{axis}; seed {seed}; completed pairs only')
                    axes[i,j].set_xlabel('Mean within-service CPU CV' if axis=='S6' else axis+' registered level')
                    axes[i,j].set_ylabel(label);axes[i,j].legend(fontsize=7);axes[i,j].grid(alpha=.2)
            if count:
                fig.tight_layout();fig.savefig(public/f'{family}.{metric}.png',dpi=140)
            plt.close(fig)
    for env in p['environments']:
        if not all((env['key'],seed) in lookup for seed in p['seeds']):continue
        fig,axes=plt.subplots(2,2,figsize=(13,8))
        for i,seed in enumerate(p['seeds']):
            for method in ('proposed','deterministic'):
                rows=results[f"{env['key']}.{method}.{seed}"]['rows'];xs=[r['period'] for r in rows]
                axes[i,0].plot(xs,[r['reward_raw'] for r in rows],label=NAMES[method],linewidth=.8)
                axes[i,1].plot(xs,[1000*r['true_completed_sum']/r['true_completed'] if r['true_completed'] else np.nan for r in rows],label=NAMES[method],linewidth=.8)
                axes[i,1].plot(xs,[1000*r['e2e_penalized'] for r in rows],':',linewidth=.8,label=NAMES[method]+' penalty')
            for j,title in enumerate(('Raw Reward','Request-cohort E2E (ms)')):
                axes[i,j].set_title(f"{env['key']} seed {seed}: {title}");axes[i,j].set_xlabel('GS (continuous 168)');axes[i,j].legend(fontsize=6);axes[i,j].grid(alpha=.2)
        fig.tight_layout();fig.savefig(public/f"raw.{env['key']}.png",dpi=140);plt.close(fig)
    wins=sum(r['P3']['task_e2e']<r['P1']['task_e2e'] for r in pairs)
    lines=['# 八场景冻结模型长期评价：研究交接报告','',
        f"更新时间：{core.now().isoformat()}；完成 {len(results)}/{len(p['jobs'])} 项。",
        f"新增物理尝试 {attempted}/{p['hard_limit']} GS；完成物理窗口 {finished}；新增梯度0。",
        '**当前状态：'+('全部预登记评价完成。' if z['complete'] else '尚未完成全部参数点，不声明正式比较完成。')+'**','',
        '## 方法和保护','',
        '基准为EXP114冻结环境及EXP115两种子last。生产训练代码、Reward、KKT及确定性评分不改动。每环境/方案/种子独立进程，所有学习状态冻结。S1～S8配置在World、用户计划或长期需求初始化前应用。',
        'P1为成熟学习型D/S/T；P3仅替换S，保留同种子D/T。本结果是冻结模型敏感性比较，不是各环境独立匹配训练，也不包含P2/P4/P5虚构结果。','',
        '## 参数和预算','',
        '实际43个参数点，包括S5的4个RAM及5个SSD点；9个基准引用经配置、运行时、模型和请求协议核验，合并为35个唯一环境。140项×168GS=23520GS，无自动重试预算。',
        'S3按level/3500同比缩放initial/minimum/maximum/target_max_step，其他活动时间分布及20/3500人均请求率不变。本轮同配对历史test.0是stable模式，因此各水平实际总人数恒定、个体持续更替；配置上下界并不等于本流遍历了全部范围。',
        'S4使用同一随机创新与用户活动区间；接入改变可通过原接入节点条件偏好分布改变服务构成，不能解释为完全固定业务构成下的纯集中度效应。',
        'S6仅将CPU工作重新分配到本服务阶段，利用至多几个ULP的舍入补偿保持每服务Python求和与基准完全相等；alpha=1不做算术变换。原RAM/SSD和通信保持。S8在原long_demand初始化前缩放幅度，独立核验无额外归一化消除效应。','',
        '## 完整配对结果','',
        '|环境|种子|P1 E2E ms|P3 E2E ms|差异%|P1/P3严重负峰|P1/P3截尾|P1/P3总费用|',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in pairs:
        a,b=r['P1'],r['P3'];lines.append(f"|{r['environment']}|{r['seed']}|{a['task_e2e']*1000:.4f}|{b['task_e2e']*1000:.4f}|{r['delta_pct']['task_e2e']:.4f}|{a['severe']}/{b['severe']}|{a['censored']}/{b['censored']}|{a['total']:.5f}/{b['total']:.5f}|")
    lines+=['','## 解释边界与下一阶段','',f'当前完整配对中，P3完成E2E较低的数量为{wins}/{len(pairs)}。必须同时比较惩罚E2E、费用、可靠性及逐种子结果。',
        '学习型S的全部实际合法Q排序、与当前工作量估计器的选择差异和Q差保存在逐动作压缩日志；该估计器不是物理最优真值。状态已包含CPU容量、当前与在途CPU工作、链路状态；有这些输入不等于Q估计准确。调度导致队列和D/T反馈分化，不能把全部最终差异归于单步Q误差。',
        '如果完整结果持续支持确定性调度优势，则已有学习型S未证明额外收益；价值估计误差、与共享KKT下长期后果的匹配程度、D/T联动及24秒代表窗口造成的决策空间限制仍需独立因果验证。本轮不改变算法或重新挑选模型。',
        '原Reward仍按既定环境公式，任务E2E按请求分子分母汇总；原始168点曲线不平滑、不删负峰，不跨回合连线。完整末端为4032秒普通窗口加8秒tail，不以167GS替代终局。','',
        '## 运行和恢复','',
        '```powershell','python -B -m comparison.scenarios.evaluate --phase prepare',
        'python -B -m comparison.scenarios.evaluate --phase preflight',
        'python -B -m comparison.scenarios.evaluate --phase run --workers 4 --backup-on-complete',
        'python -B -m comparison.scenarios.evaluate --phase pause',
        'python -B -m comparison.scenarios.evaluate --phase resume --workers 4 --backup-on-complete',
        'python -B -m comparison.scenarios.evaluate --phase report','```','',
        '每8GS保存完整连续物理状态，模型以校验哈希的只读源引用恢复，无需反复复制成熟权重。每项首8GS真实快照往返不增加GS。暂停在安全边界生效，已完成receipt经核验后跳过。工程失败禁止自动重试；有限性能失败完整保留。',
        '本地结果：runs/results/comparison_evaluation/eight_scenarios/。完整请求账本、物理快照和逐动作日志不上传；public目录保存轻量统计和图。源码及协议见comparison/scenarios/。',
        '','## 尚未完成','',*['- '+j['id'] for j in remaining],
        '','## 工程失败记录','',json.dumps(failures,ensure_ascii=False,indent=2)]
    REPORT.mkdir(parents=True,exist_ok=True);(REPORT/'AI_RESEARCH_REVIEW.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    return z
