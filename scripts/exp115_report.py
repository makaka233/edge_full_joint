"""Raw, reset-aware figures and explicit engineering/training/research outcomes."""
from pathlib import Path
import json,subprocess,time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from edge_joint import matched_service as e
ROOT=e.ROOT;DOC=Path('research/EXP115')
LABEL={'multi':'分阶段服务冗余部署与动态任务调度（D/S/T）','mono':'完整服务聚合部署与动态任务调度（D/S，固定2h）'}
def table(h,rows):return '\n'.join(['|'+'|'.join(h)+'|','|'+'|'.join(['---']*len(h))+'|']+['|'+'|'.join(map(str,r))+'|' for r in rows])
def fmt(x,n=3):return '无完成/未记录' if x is None else f'{x:.{n}f}'

def protocol_doc(p):
    DOC.mkdir(parents=True,exist_ok=True)
    text='''# EXP115预登记与复现协议

基线EXP114冻结提交4dfa0f09ba6f3ae36051d461569cc5615d089cd6。保护全部旧环境、模型和结果；本轮只适配训练入口。

两种子20261113/20261117；每方案每种子7056训练GS。分阶段方案D/S独立8步真实终止训练630回合，冻结D/S训练T的8×168步，再两轮21×8 D/S和168步T交替。T在连续回合内每8步更新，队列不清空。聚合方案882×8步D/S训练，全程固定2h，无T网络、优化器、Replay或时机决策。

不声称相同GS等于相同模块学习机会。分阶段每种子D/价值基线672、S43008、T3214次；聚合D/价值基线882、S56448次。真实S调度及阶段经验数量按实际记录，两种方案每请求调度次数不同。

两组织使用相同外生训练父场景、用户计划和每计划周期请求随机键。聚合方案将连续父场景切为8步独立物理回合，但需求过程从父场景相应位置开始；只重置物理队列，不更改用户计划、负载分布或请求随机流。长回合与短回合尾部结算机会不同，属于已登记训练组织差异。双方初始630个D/S回合完全配对。评价均为完整168步共同外生流。

D复用结构化Gaussian策略、合法解码器、小型既有价值基线及原信用/优化器。S复用Masked Dueling Double DQN及资源先验；聚合19维保留当前阶段语义，删除下一阶段字段，资源先验通过原字段映射计算。D/S原Reward=-10×period_mean-C，gamma=.99；分阶段T原归一化-C/C0-P/P0，lambda1、gamma1、74维观测，现版本Replay。每种子C0/P0仅由自己的5040步D/S训练计算，随后冻结。随机网络允许原资源先验与冷启动，不读取成熟权重。

固定验证：分阶段D/S 0/315/630、初始完整D/S/T、T 0/4/8、两轮altDS/altT；聚合D/S 0/315/630/672/882。672次D更新点用于学习机会分析。best按自身推理模式固定验证原Reward最大、并列取较晚；测试不用于选模、停止或调参。

四个测试场景：稳定3500、增长4500、下降2500、区域波动，均168步。两方案均测试initial、5040GS中间策略、last、best；分阶段另评价最终D/S固定2h辅助对照。中间测试在预定检查点即时执行，不保留大量中间权重，不用结果影响后续训练。best仅作辅助，last为主。

正式训练28224GS、固定验证5376GS、测试12096GS、烟测112GS；计划45808GS、硬上限46400GS。额外592GS仅供明确登记的工程恢复，不自动重复物理尝试。正式训练正常tail共25856秒，烟测32秒；T烟测80步为非终止前缀，不额外tail。每步24秒代表性物理窗口对应2小时宏观周期，不是现实两小时的全部请求。

工程失败或非有限数、守恒和身份错误停止并记录；沿用EXP112 T训练连续16个已结算严重/大截尾且积压增长停止规则。有限评价失败完整保留，不停止其他对照；不因为普通时延或Reward波动调整计划。失败不自动换种子、重启或改算法。

恢复：D/S仅完整8步回合边界原子保存；T保存完整物理队列、pending、模型/优化器/Replay/RNG及预算戳。拒绝检查点后存在未提交物理/梯度工作时自动重复。独立评价只复用完整、身份一致结果；不完整评价必须登记工程恢复。last/best与必要pending/current恢复文件独立保存在组织/种子目录。

原始图逐GS、不平滑、不删负峰、不同物理回合断线。原始训练Reward、固定验证与独立测试分开。请求加权完成/惩罚时延、P99、可靠性、资源/费用、模型更新量分别报告。分阶段相对自身最终D/S固定2h保留两项1%时延及逐场景可靠性要求；两系统设计差异包含部署、调度、内部通信及部署时机，不能只归因于某一因素。

执行顺序：零GS预检→一次112GS工程烟测→Seed13两方案→Seed17两方案→报告/归档。不加载历史模型，不自动追加训练。

```powershell
C:\\tool\\python\\python.exe scripts/exp115_train.py --phase prepare
C:\\tool\\python\\python.exe scripts/exp115_train.py --phase preflight
C:\\tool\\python\\python.exe scripts/exp115_train.py --phase smoke
C:\\tool\\python\\python.exe scripts/exp115_train.py --phase train --arm both
C:\\tool\\python\\python.exe scripts/exp115_train.py --phase pause
C:\\tool\\python\\python.exe scripts/exp115_train.py --phase resume --arm both
C:\\tool\\python\\python.exe scripts/exp115_train.py --phase report
```
'''
    amendment=DOC/'PARALLEL_EXECUTION.md'
    if amendment.exists():text+='\n\n'+amendment.read_text(encoding='utf8')
    (DOC/'PROTOCOL.md').write_text(text,encoding='utf8')

def light(root):
    return [e.read(f) for f in sorted((root/'compact').glob('*.json'))] if (root/'compact').exists() else []

def curves(root,zs,prefix):
    out=ROOT/'figures' if prefix!='smoke' else ROOT/'smoke/figures';out.mkdir(parents=True,exist_ok=True)
    paths=[];tr=[z for z in zs if z.get('train')]
    if tr:
        fig,ax=plt.subplots(8,1,figsize=(15,19),sharex=True,layout='constrained')
        for z in tr:
            rows=z['rows'];x=[z['case'].get('training_start',0)+r['period'] for r in rows];col='tab:orange' if z.get('stage')=='T' else 'tab:blue'
            def mean(r):return 1000*r['true_completed_sum']/r['true_completed'] if r.get('true_completed') else np.nan
            fields=[[r['reward_raw'] for r in rows],[mean(r) for r in rows],[1000*r['e2e_penalized'] for r in rows],
                [r['lifecycle']['active_users'] for r in rows],[r['holding_cost']+r['switch_cost'] for r in rows],
                [int(r['active_matrix']!=r['old_matrix']) for r in rows],[r['backlog_out'] for r in rows],[r['censored'] for r in rows]]
            for a,v in zip(ax,fields):a.plot(x,v,'.-',ms=1,lw=.5,color=col)
        for a,t in zip(ax,['原始训练Reward','真实完成E2E（ms）','惩罚E2E（ms）','活跃用户','持有+切换费用','实际矩阵变化（含BOOT）','窗口末未完成请求','截止截尾']):a.set_ylabel(t);a.grid(alpha=.2)
        ax[-1].set_xlabel('累计训练GS；每GS为24秒代表性物理窗口／2小时宏观周期')
        fig.suptitle(prefix+'：原始逐步记录；蓝=D/S，橙=T；每个独立物理回合断线，无平滑/删点')
        f=out/f'{prefix}_training.png';fig.savefig(f,dpi=125);plt.close(fig);paths.append(f)
    vals=sorted([z for z in zs if z['run'].startswith('val.')],key=lambda z:(z.get('training_gs',0),z['run']))
    if vals:
        fig,ax=plt.subplots(4,1,figsize=(12,11),sharex=True,layout='constrained')
        for policy in ('T','2h'):
            vv=[z for z in vals if ('T' if z.get('policy') is None and z['arm']=='multi' else '2h')==policy]
            if not vv:continue
            x=[z.get('training_gs',0) for z in vv]
            for a,k,scale in zip(ax,('reward_sum','task_e2e','task_penalized','total'),(1,1000,1000,1)):
                a.plot(x,[z['metrics'][k]*scale if z['metrics'][k] is not None else np.nan for z in vv],'.-',label=policy)
        for a,t in zip(ax,['固定验证原Reward总和','请求加权完成E2E（ms）','请求加权惩罚E2E（ms）','总费用']):a.set_ylabel(t);a.grid(alpha=.2);a.legend()
        ax[-1].set_xlabel('累计训练GS');fig.suptitle(prefix+'：同一固定场景评价，无跨种子误差带')
        f=out/f'{prefix}_validation.png';fig.savefig(f,dpi=125);plt.close(fig);paths.append(f)
    for i in range(4):
        tests=[z for z in zs if z['run'].startswith(f'test.{i}.')]
        if not tests:continue
        fig,ax=plt.subplots(3,1,figsize=(13,10),sharex=True,layout='constrained')
        for z in tests:
            rows=z['rows'];x=[r['period'] for r in rows];label=z['run'].split('.')[-1]
            for a,k,s in zip(ax,('reward_raw','e2e_penalized','backlog_out'),(1,1000,1)):a.plot(x,[r[k]*s for r in rows],'.-',lw=.7,ms=1,label=label)
        for a,t in zip(ax,['独立测试原Reward','惩罚E2E（ms）','未完成请求']):a.set_ylabel(t);a.grid(alpha=.2);a.legend(ncol=5)
        ax[-1].set_xlabel('评价回合GS：24秒代表性物理窗口／2小时宏观周期');fig.suptitle(prefix+f' 场景{i}：全部原始点')
        f=out/f'{prefix}_test{i}.png';fig.savefig(f,dpi=125);plt.close(fig);paths.append(f)
    return paths

def report(p):
    DOC.mkdir(parents=True,exist_ok=True);plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','DejaVu Sans'],'axes.unicode_minus':False,'font.size':9})
    protocol_doc(p);budget=e.Engine(ROOT/'accounting',p).budget();rows=[];figs=[];summary={};training_complete=True
    prepared=(ROOT/'preparation.json').exists();smoke=e.read(ROOT/'smoke/result.json') if (ROOT/'smoke/result.json').exists() else None
    for arm in p['arms']:
        for seed in p['seeds']:
            root=ROOT/arm/f'seed{seed}';zs=light(root);tr=sorted([z for z in zs if z.get('train') and z.get('complete_episode',True)],key=lambda z:z['case']['training_start'])
            gs=sum(len(z['rows']) for z in tr);complete=(root/'completion.json').exists();training_complete &= complete
            counts=e.read(root/'completion.json')['counts'] if complete else (tr[-1].get('counts',tr[-1].get('model_counts',{})) if tr else {})
            init=next((z for z in zs if z['run']=='val.init.T' or arm=='mono' and z['run']=='val.DS.0'),None)
            last=next((z for z in zs if z['run']==('val.altT.1' if arm=='multi' else 'val.DS.882')),None)
            learning=None if not init or not last else all(last['metrics'][k]<init['metrics'][k] for k in ('task_e2e','task_penalized')) and last['metrics']['reward_sum']>init['metrics']['reward_sum'] and all(last['metrics'][k]<=init['metrics'][k] for k in ('censored','dropped','terminal','severe'))
            summary[f'{arm}.{seed}']=dict(training_gs=gs,complete=complete,counts=counts,learning_improvement=learning)
            rows.append([LABEL[arm],seed,gs,str(complete),counts.get('D',0),counts.get('S',0),counts.get('T','不适用'),str(learning)])
            figs+=curves(root,zs,f'{arm}_{seed}')
            for z in zs:
                if z['run'].startswith('test.'):
                    summary[f'{arm}.{seed}'].setdefault('tests',{})[z['run']]=z['metrics']
    if smoke:
        for arm in p['arms']:figs+=curves(ROOT/'smoke'/arm,light(ROOT/'smoke'/arm),'smoke_'+arm)
        # Smoke contract checks the dedicated location too.
        (ROOT/'smoke/figures').mkdir(exist_ok=True)
        for f in figs:
            if f.name.startswith('smoke_'):(ROOT/'smoke/figures'/f.name).write_bytes(f.read_bytes())
    comparisons=[];allpassed=True
    for seed in p['seeds']:
        for i in range(4):
            root=ROOT/'multi'/f'seed{seed}';af=root/f'compact/test.{i}.last.json';bf=root/f'compact/test.{i}.2h.json'
            if af.exists() and bf.exists():
                a=e.read(af);b=e.read(bf);assert a['user_trace_hash']==b['user_trace_hash']
                z=e.c.acceptance(a['metrics'],b['metrics']);allpassed &= z['passed'];comparisons.append([seed,i,z['passed'],fmt(z['delay_pct']),fmt(z['total_pct'])])
            for label in ('initial','mid','last','best'):
                x=ROOT/'multi'/f'seed{seed}/compact/test.{i}.{label}.json';y=ROOT/'mono'/f'seed{seed}/compact/test.{i}.{label}.json'
                if x.exists() and y.exists():assert e.read(x)['user_trace_hash']==e.read(y)['user_trace_hash'],'Paired evaluation flow mismatch'
    research=bool(training_complete and all(z['learning_improvement'] for z in summary.values()) and len(comparisons)==8 and allpassed)
    e.write(ROOT/'outcome.json',dict(engineering_complete=prepared,training_complete=training_complete,learning_acceptance=research,results=summary,budget=budget,at=e.now().isoformat()))
    d=['# EXP115：两种服务组织方案独立从零训练研究交接',
       f"工程准备完成：{prepared}；四项正式训练完成：{training_complete}；学习与本文方案1%验收全部通过：{research}。未完成的数据不作成功结论。",
       '## 目标、环境与两套系统',
       '分阶段方案使用28×32独立冗余部署、逐请求逐阶段S调度以及74维自主T；聚合方案为10×32原子服务、每请求一次调度/计算、固定2小时部署，完全没有T。比较包含部署粒度、调度粒度、内部通信、资源灵活性与时机控制，不宣称某单因素已获因果证明。',
       '环境固定于EXP114提交4dfa0f09ba6f3ae36051d461569cc5615d089cd6。32异构节点/52链路、2500～4500动态用户、原KKT/Finish-PF、CPU/通信/Reward/费用/截止定义不变。RAM主导副本竞争；SSD保留占用与费用而硬容量较弱。24秒代表性窗口不等于逐秒生成现实2小时全部请求。',
       '## 实现与公平性',
       'D沿用共享结构Gaussian与原合法解码；S沿用原DDQN、阶段奖励及资源先验。聚合S投影为19维，并将当前资源字段映射到原先验公式，删除下一阶段专属输入。D/S采用真实终止8步回合，分阶段T连续168步内每8步更新，版本化Replay以实际D/S参数及执行配置标识。没有成熟模型导入，没有新增辅助排序损失。',
       '每方案每种子7056GS。分阶段D672/S43008/T3214次；聚合D882/S56448次、T不适用。S实际经验量本来不同。共同5040GS/630次D更新中间测试和672次D更新固定验证补充学习机会分析。相同总GS的主结论仍依据last。',
       '全部父需求场景和逐计划周期请求键预登记。聚合将父需求段分成8步真实回合，队列重置与tail次数区别如实保留；同GS的外生用户和相对到达时刻配对。两种方案的物理状态不要求相同。测试/验证均完整168步相同外生流。',
       '## 预检及真实烟测',
       '零GS核验包含冻结哈希、合法矩阵、S掩码、D/S/T输入、CPU/RAM/SSD聚合求和、用户请求配对、完整状态恢复与有界原子保存。烟测权重明确丢弃，正式训练从重建随机参数开始。',
       ('烟测已完成112GS；D/S/T真实更新分别为1/64/32，聚合D/S为1/64；T在72步完整物理状态暂停、恢复到80步，无额外tail。KEEP/R路径均真实执行；聚合无T且每请求最多一次调度、内部通信为零。' if smoke else '烟测尚未全部完成；正式训练启动条件尚未满足。'),
       '## 实际正式执行',table(['方案','种子','训练GS','完整','D更新','S更新','T更新','固定评价学习改善'],rows),
       f"物理尝试{budget['attempted']}、完成{budget['completed']}；tail尝试/完成{budget['tail_attempted']}/{budget['tail_completed']}秒；正式D/S/T更新{budget['D']}/{budget['S']}/{budget['T']}。计划45808GS，硬上限46400GS；所有失败尝试保留，不清零预算。",
       '## 完整固定评价与独立测试数据']
    for arm in p['arms']:
        for seed in p['seeds']:
            zz=[z for z in light(ROOT/arm/f'seed{seed}') if not z.get('train')]
            d += [f'### {LABEL[arm]} Seed{seed}',table(['评价','训练GS','原Reward总和','完成/惩罚ms','P99ms','截尾/丢弃/严重/残留','完成/到达','变化/R命令/KEEP','初始/持有/切换/总费用'],[
                [z['run'],z.get('training_gs','烟测'),fmt(z['metrics']['reward_sum']),'/'.join(fmt(z['metrics'][k]*1000 if z['metrics'][k] is not None else None) for k in ('task_e2e','task_penalized')),fmt(z['metrics']['p99']*1000),
                 '/'.join(str(z['metrics'][k]) for k in ('censored','dropped','severe','terminal')),f"{z['metrics']['completed']}/{z['metrics']['requests']}",
                 '/'.join(str(z['metrics'][k]) for k in ('changes','redeploy','keep')) if arm=='multi' else str(z['metrics']['changes'])+' /固定周期/不适用',
                 '/'.join(fmt(z['metrics'][k]) for k in ('initial','holding','switch','total'))] for z in zz])]
    d+=['## 本文方案相对同模型固定2h',table(['种子','场景','通过','完成时延变化%','总费用变化%'],comparisons),
        '这是冻结最终D/S上的时机辅助评价，不是额外训练的第三套算法。按真实请求分子分母计算均值，P99与可靠性逐场景保存；best仅用固定验证选出，不能替换last主结论。',
        '## 原始图与后续接手']
    for f in figs:d.append(f'![{f.stem}](../../{f.as_posix()})')
    d += ['全部回合边界断线，不平滑、不删除负峰。蓝色D/S与橙色T训练原Reward不能因为不同场景波动被称作数学收敛；固定评价与测试才支持可比学习结论。',
       '源码入口scripts/exp115_train.py；完整命令和矩阵见同目录PROTOCOL.md。结果根目录runs/results/EXP115，各组织/种子下models/last.pt、best.pt及必要pending/current保留完整优化器、target、Replay、RNG。episodes为完整本地请求账本，compact为轻量可复算统计；模型、大账本、用户计划不上传，不制作ZIP。',
       '恢复使用--phase resume --arm both；只接受科学身份和预算戳一致状态，D/S不支持未完成8步回合无损重放。工程错误停止，不自动反复重启。--phase pause在安全边界保存，不能把暂停当任务终止。',
       '正式进度和实测ETA见progress.json、worker_progress.json、formal_started.json；停止记录见stopped.json及日志。没有完成全部训练或评价时，不把入口存在或烟测通过称为研究成功。',
       '当前阶段不据测试改Reward、环境、种子或更新预算。最终若学习/可靠性验收失败，报告失败并保留原始证据，不自动启动下一实验。',f'报告生成时间：{e.now().isoformat()}。']
    amendment=DOC/'PARALLEL_EXECUTION.md'
    if amendment.exists():d.append(amendment.read_text(encoding='utf8'))
    if (ROOT/'backup_receipt.json').exists():d.append('GitHub归档凭据：'+json.dumps(e.read(ROOT/'backup_receipt.json'),ensure_ascii=False))
    (DOC/'AI_RESEARCH_REVIEW.md').write_text('\n\n'.join(d)+'\n',encoding='utf8')
    e.write(ROOT/'report_receipt.json',dict(at=e.now().isoformat(),report_sha=e.sha(DOC/'AI_RESEARCH_REVIEW.md'),new_gs=0,complete=training_complete))

def backup(p):
    assert subprocess.check_output(['git','branch','--show-current'],text=True).strip()==p['branch']
    paths=['edge_joint/matched_service.py','scripts/exp115_train.py','scripts/exp115_checks.py','scripts/exp115_report.py','scripts/exp115_parallel.py',str(DOC)]
    paths += [str(f) for f in ROOT.iterdir() if f.is_file() and f.suffix in ('.json','.jsonl')]
    paths += [str(f) for f in ROOT.rglob('*') if f.is_file() and ('compact' in f.parts or 'figures' in f.parts or f.name in ('initialization.json','completion.json','sealed_scales.json','result.json'))]
    paths += [str(f) for f in ROOT.rglob('*') if f.is_file() and f.suffix in ('.json','.jsonl','.py') and
              ('parallel_revision' in f.parts or 'parallel' in f.parts or 'updates' in f.parts or
               f.name in ('attempts.jsonl','gradient_attempts.jsonl','physical_budget.json','worker_identity.json','progress.json','stopped.json','stop_history.jsonl','checkpoint_io.jsonl'))]
    # Explicit paths only; never add model, full ledger, pending state or legacy changes.
    for i in range(0,len(paths),80):subprocess.run(['git','add','-f','--',*paths[i:i+80]],check=True)
    if subprocess.run(['git','diff','--cached','--quiet']).returncode:subprocess.run(['git','commit','-m','EXP115: matched service training progress and physical evidence'],check=True)
    commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip();q=subprocess.run(['git','push','-u','origin',p['branch']],capture_output=True,text=True)
    e.write(ROOT/'backup_receipt.json',dict(commit=commit,branch=p['branch'],pushed=q.returncode==0,stdout=q.stdout,stderr=q.stderr,at=e.now().isoformat()))
    if q.returncode:raise RuntimeError('GitHub push failed; local evidence retained')
