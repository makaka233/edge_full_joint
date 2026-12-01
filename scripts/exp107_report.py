"""Read-only raw curves, request-weighted assessment and scoped backup for EXP107."""
from pathlib import Path
import json,subprocess
import numpy as np
from scripts import exp107_engine as e
c=e.c;ROOT=e.ROOT;DOC=Path('research/EXP107')


def offset(name):
    a=name.split('.')
    if name.startswith('DS.base.'):return int(a[2])*8
    if name.startswith('T.base.'):return 5040+int(a[2])*168
    if name.startswith('DS.alt.'):return 6384+int(a[2])*336+int(a[3])*8
    if name.startswith('T.alt.'):return 6552+int(a[2])*336
    if name.startswith('val.DS.'):return int(a[2])*8
    if name.startswith('val.T.'):return 5040+int(a[2])*168
    if name.startswith('val.altDS.'):return 6552+int(a[2])*336
    if name.startswith('val.altT.'):return 6720+int(a[2])*336
    return 0


def curves(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False})
    files=sorted((root/'compact').glob('*.json'),key=lambda x:(offset(x.stem),x.stem))
    train=[c.read(f) for f in files if f.stem.startswith(('DS.','T.'))]
    vals=[c.read(f) for f in files if f.stem.startswith('val.')]
    figs=root/'figures';figs.mkdir(parents=True,exist_ok=True)
    # One plot call per TRUE episode: no line crosses a physical reset.
    if train:
        fig,ax=plt.subplots(6,1,figsize=(15,16),sharex=True);points=[]
        for z in train:
            name=z['run'];stage='D/S独立8步' if name.startswith('DS.') else 'T连续168步'
            rows=z['rows'];xs=[offset(name)+r['period'] for r in rows];color='tab:blue' if name.startswith('DS.') else 'tab:orange'
            ax[0].plot(xs,[r['reward_raw'] for r in rows],'.-',ms=1,lw=.55,color=color)
            ax[1].plot(xs,[r['e2e_penalized']*1000 for r in rows],'.-',ms=1,lw=.55,color=color)
            ax[1].plot(xs,[r.get('e2e_completed',np.nan)*1000 for r in rows],lw=.4,color='tab:green',alpha=.7)
            ax[2].plot(xs,[r.get('demand_rate',np.nan) for r in rows],'.-',ms=1,lw=.55,color=color)
            ax[3].plot(xs,[r.get('hot_service',np.nan) for r in rows],'.',ms=1,color=color)
            changed=[int(r['action']!='BOOTSTRAP' and r['active_matrix']!=r['old_matrix']) for r in rows]
            ax[4].scatter(xs,changed,s=2,color=color)
            ax[4].scatter(xs,[1.12 if r['action']=='REDEPLOY' else -.12 if r['action']=='KEEP' else .5 for r in rows],s=1,color='gray')
            ax[5].plot(xs,[r['holding_cost']+r['switch_cost'] for r in rows],'.-',ms=1,lw=.55,color=color)
            for x,r,ch in zip(xs,rows,changed):
                points.append(dict(gs=x,episode=name,case=z['case']['id'],stage=stage,reset=r['period']==1,
                    period=r['period'],reward_raw=r['reward_raw'],e2e_completed=r.get('e2e_completed'),
                    e2e_penalized=r['e2e_penalized'],demand_rate=r.get('demand_rate'),hot_service=r.get('hot_service'),
                    demand_by_service=r.get('demand_by_service'),action=r['action'],actual_change=ch,
                    holding=r['holding_cost'],switch=r['switch_cost'],requests=r['requests'],
                    backlog=r['backlog_out'],censored=r['censored'],utility_train=r.get('utility_train')))
        for a,label in zip(ax,['原始环境Reward','到达批次E2E / ms','需求强度 / 请求每秒','热门服务编号','实际变化0/1；灰点为命令','持有+切换费用']):
            a.set_ylabel(label);a.grid(alpha=.2)
            for gs in (5040,6384,6552,6720,6888):a.axvline(gs,color='black',lw=.4,ls='--')
        ax[0].set_title('全部原始点：蓝=D/S独立8步，橙=T连续168步；每次真实回合重置断线，无平滑或裁剪')
        ax[-1].set_xlabel('真实累计训练环境步GS；每步24秒代表窗口对应2宏观小时，场景ID见源数据')
        fig.tight_layout();fig.savefig(figs/'training_raw.png',dpi=140);plt.close(fig)
        c.write(figs/'training_plot_data.json',points)
        fig,ax=plt.subplots(2,1,figsize=(13,7),sharex=True)
        for policy in ('DS','T'):
            zs=[z for z in train if z['run'].startswith(policy+'.')]
            ax[0].plot([offset(z['run'])+len(z['rows']) for z in zs],[z['metrics']['task_e2e']*1000 for z in zs],'.',ms=3,label=policy+'真实完成')
            ax[0].plot([offset(z['run'])+len(z['rows']) for z in zs],[z['metrics']['task_penalized']*1000 for z in zs],'.',ms=2,label=policy+'惩罚')
            ax[1].plot([offset(z['run'])+len(z['rows']) for z in zs],[z['metrics']['changes'] for z in zs],'.',ms=3,label=policy+'实际变化')
        ax[0].set_ylabel('回合请求加权E2E / ms');ax[1].set_ylabel('每真实回合实际变化次数');ax[1].set_xlabel('累计训练GS；8步与168步回合分开标识，不比较其总数尺度')
        for a in ax:a.legend();a.grid(alpha=.2)
        fig.tight_layout();fig.savefig(figs/'episode_metrics.png',dpi=140);plt.close(fig)
    if vals:
        fig,ax=plt.subplots(4,1,figsize=(13,11),sharex=True)
        for label,select in [('固定2h',lambda z:z.get('policy')=='2h'),('自主T',lambda z:z.get('policy') is None)]:
            group=[z for z in vals if select(z)];xs=[offset(z['run']) for z in group]
            for a,k,mul in zip(ax,['reward_sum','task_e2e','task_penalized','p99'],[1,1000,1000,1000]):
                a.plot(xs,[z['metrics'][k]*mul for z in group],'.-',label=label);a.legend();a.grid(alpha=.2)
        for a,title in zip(ax,['固定验证原始Reward总和','请求加权真实完成E2E / ms','请求加权惩罚E2E / ms','请求级惩罚P99 / ms']):a.set_ylabel(title)
        ax[0].set_title('同一固定场景，无探索；仅连接真实检查点，非跨种子误差带')
        ax[-1].set_xlabel('累计训练GS；每次评价168步×24秒代表窗口+8秒终点tail')
        fig.tight_layout();fig.savefig(figs/'fixed_evaluation.png',dpi=140);plt.close(fig)
    return train,vals


def report(p):
    DOC.mkdir(parents=True,exist_ok=True)
    prep=c.read(ROOT/'preparation.json') if (ROOT/'preparation.json').exists() else {}
    budget=e.Engine(ROOT/'accounting',p).budget()
    receipt=c.read(ROOT/'completion_receipt.json') if (ROOT/'completion_receipt.json').exists() else {}
    formal=bool(budget['D'] or budget['S'] or budget['T'])
    status=receipt.get('status','awaiting_user_start' if prep.get('complete') and not formal else 'preparing_or_running')
    revision=c.read(ROOT/'code_revision.json') if (ROOT/'code_revision.json').exists() else {}
    lines=['# EXP107：两种子分阶段与交替训练','',f'生成时间（北京时间）：{c.now().isoformat()}。执行状态：**{status}**。',
        '', '**当前工程完成与研究成功分开报告。** 未执行正式训练时，没有正式学习曲线、独立测试或收敛结论。',
        '', '## 目标、边界与本轮改动','',
        '目标是D产生合法28×32完整布局、S逐请求逐阶段调度、T自主KEEP/REDEPLOY，在请求时延和可靠性基本持平时减少变化与资源费用。work060、32节点、28阶段、3500用户、Finish-PF/KKT、原负载与费用不变。24秒是两宏观小时的代表窗口，不是完整两小时请求仿真。',
        '', '本轮复用EXP093独立8步D/S训练及EXP100连续168步T训练，阶段间完整保存状态并交替更新；这不是在同一168步环境内同步更新三模块。D/S保留原环境Reward，T保留−C/C0−P/P0及lambda=1、gamma=1；S保留原阶段奖励。不同目标仍不等价，不据原Reward上涨自动宣布1%验收通过。',
        '', '修正项只有经验版本与工程集成：每条T经验的D/S版本由实际D与S online参数、执行配置和依赖指纹生成，场景ID独立。相同版本跨场景参与均匀抽样；旧版本不重标。按实际唯一经验、场景和抽样曝光报告覆盖，有放回64次抽样不等于64条独立经验。原全池均匀实现保留，零GS对照验证索引；EXP106原物理对照只作历史证据，本轮没有增加第三全量训练臂。',
        '', '## 执行量与身份','',f'基准提交：`{p["base_commit"]}`；新分支：`{p["branch"]}`；本轮源码提交：`{revision.get("commit","尚待提交")}`。全部源权重只用于最终冻结参照，正式训练不读取成熟权重、优化器或Replay。',
        '', '|项目|实际|计划/上限|','|---|---:|---:|',
        f'|物理尝试/完成GS|{budget["attempted"]}/{budget["completed"]}|23264/23520|',
        f'|正式D/原价值基线/S/T更新|{budget["D"]}/{budget["baseline"]}/{budget["S"]}/{budget["T"]}|1344/1344/86016/6428|',
        f'|烟测D/基线/S/T更新|{budget["engineering_D"]}/{budget["engineering_baseline"]}/{budget["engineering_S"]}/{budget["engineering_T"]}|1/1/64/16|',
        f'|真实tail完成秒|{budget["tail_completed"]}|11352|',
        '', '每种子7056训练GS：630×8 D/S、8×168 T、两次(21×8 D/S+168 T)。固定验证10条、三fresh场景五策略15条，另case0两条成熟参照。正式23184GS加可丢弃烟测80GS，剩余256步不自动使用。',
        '', '成熟EXP093参照使用本种子D/S；EXP100成熟T只有Seed13，比较其原Seed13 D/S+T整体。成熟参照只测每种子的test0，不能据此宣称三个场景均不退化。正式主测试统一last，best仅固定验证原Reward最大、并列取晚。',
        '', '## 轻量核验与烟测','']
    if (ROOT/'zero_checks.json').exists():lines+=['零GS核验已通过：相同版本不同场景可共同抽样；不同版本排除；均匀模式索引一致；原raw-components效用与恢复保持。']
    if (ROOT/'smoke/result.json').exists():
        z=c.read(ROOT/'smoke/result.json');seconds=z['wall_seconds'];rate=seconds/80
        lines += [f'真实烟测完成80GS，耗时{seconds:.2f}秒。D/S真实8步终止后接T非终止72步，T获得{z["actual_T_unique_experiences"]}条真实经验并更新16次；没有额外tail。全部烟测学习状态丢弃，正式训练重新随机初始化。',
            '', '模型、target、优化器、Replay、随机流、完整物理队列与下一候选恢复指纹核验通过；恢复后下一采样索引一致。没有为了恢复核验额外推进物理。',
            '', f'初步吞吐{rate:.3f}秒/GS。仅按烟测外推正式物理约{23184*rate/3600:.2f}小时；初步含写盘与高积压的不确定范围{23184*rate*.8/3600:.2f}–{23184*rate*1.8/3600+.2:.2f}小时。正式启动后才生成北京时间预计结束时刻；短烟测不能保证长训速度。']
    else:lines+=['真实烟测尚未完成；不能将零GS测试作为真实学习证明。']
    outcomes={}
    for seed in p['seeds']:
        root=ROOT/f'seed{seed}';train,vals=curves(root);counts={}
        if (root/'completion.json').exists():counts=c.read(root/'completion.json')['counts']
        lines += ['',f'## Seed {seed}','',f'已保存正式训练回合{len(train)}，固定评价{len(vals)}。完整完成计数：{counts if counts else "尚无正式完成回执"}。']
        if (root/'models/last.pt').exists():
            import torch
            ts=torch.load(root/'models/last.pt',map_location='cpu',weights_only=False)['state']['t']
            exposures=ts['meta']['exposures'];versions={}
            for i,t in enumerate(ts['replay']):
                v=t['ds_version'];record=versions.setdefault(v,dict(unique_transitions=0,scenarios=set(),sample_draws=0,unique_sampled=0))
                record['unique_transitions']+=1;record['scenarios'].add(t['world']);record['sample_draws']+=exposures[i];record['unique_sampled']+=int(exposures[i]>0)
            for v in versions.values():v['scenarios']=sorted(v['scenarios'])
            c.write(root/'replay_coverage.json',dict(active_version=ts['versioning']['current'],versions=versions,updates=ts['meta']['updates']))
            lines+=['','Replay实际版本覆盖：','', '|D/S版本前缀|唯一经验|场景数|抽样总次数|被抽到的唯一经验|','|---|---:|---:|---:|---:|']
            for v,z in versions.items():lines.append(f'|{v[:12]}|{z["unique_transitions"]}|{len(z["scenarios"])}|{z["sample_draws"]}|{z["unique_sampled"]}|')
        if vals:
            lines+=['','|检查点|原Reward总和|完成ms|惩罚ms|惩罚P99ms|截尾/严重槽|总费|','|---|---:|---:|---:|---:|---:|---:|']
            for z in vals:
                m=z['metrics'];lines.append(f'|{z["run"]}|{m["reward_sum"]:.6f}|{m["task_e2e"]*1000:.6f}|{m["task_penalized"]*1000:.6f}|{m["p99"]*1000:.6f}|{m["censored"]}/{m["severe"]}|{m["total"]:.6f}|')
        tests={k:[c.read(root/f'episodes/test.{i}.{k}.json') for i in range(3) if (root/f'episodes/test.{i}.{k}.json').exists()] for k in ('initial','last','2h','24h','keep')}
        if not all(len(v)==3 for v in tests.values()):lines+=['','三个独立场景五策略测试尚未完整，不能判断最终目标或收敛。'];continue
        totals={k:c.summarize_evaluation(v) for k,v in tests.items()}
        for k,rs in tests.items():
            ps=[x for z in rs for r in z['rows'] for x in r['penalized_delays']]
            ds=[q['finish']-q['arrival'] for z in rs for q in z['ledger'] if q['finish'] is not None]
            totals[k].update(p99=float(np.quantile(ps,.99)),completed_p99=float(np.quantile(ds,.99)),
                redeploy=sum(z['metrics']['redeploy'] for z in rs),keep=sum(z['metrics']['keep'] for z in rs),noop=sum(z['metrics']['noop'] for z in rs))
        verdict=c.acceptance(totals['last'],totals['2h'])
        verdict['checks']['reliability']=all(c.acceptance(tests['last'][i]['metrics'],tests['2h'][i]['metrics'])['checks']['reliability'] for i in range(3))
        verdict['passed']=all(verdict['checks'].values())
        learning=dict(reward=totals['last']['reward_sum']>totals['initial']['reward_sum'],completed=totals['last']['task_e2e']<totals['initial']['task_e2e'],penalty=totals['last']['task_penalized']<totals['initial']['task_penalized'])
        outcomes[str(seed)]=dict(totals=totals,verdict=verdict,learning=learning,per_case={k:[z['metrics'] for z in v] for k,v in tests.items()})
        c.write(root/'test_outcome.json',outcomes[str(seed)])
        lines+=['','|场景/策略|Reward|完成ms|惩罚ms|P99ms|censor/drop/terminal/severe|实际变化|holding|初始费|后续switch|total|','|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|']
        for k,rs in tests.items():
            for i,z in enumerate(rs):
                m=z['metrics'];lines.append(f'|{i}/{k}|{m["reward_sum"]:.4f}|{m["task_e2e"]*1000:.6f}|{m["task_penalized"]*1000:.6f}|{m["p99"]*1000:.6f}|{m["censored"]}/{m["dropped"]}/{m["terminal"]}/{m["severe"]}|{m["changes"]}|{m["holding"]:.6f}|{m["initial"]:.6f}|{m["switch"]:.6f}|{m["total"]:.6f}|')
        lines += ['',f'三场景按真实分子分母汇总，last相对同模型2h验收：**{verdict["passed"]}**；完成E2E变化{verdict["delay_pct"]:+.6f}%，总费变化{verdict["total_pct"]:+.6f}%。随机初始化至last：原Reward改善={learning["reward"]}，完成时延下降={learning["completed"]}，惩罚时延下降={learning["penalty"]}。',
                  '', '完整保持段、右删失末段、候选调用/解码耗时及实际变化明细保存在test_outcome.json的逐场景指标中；右删失不计作完成周期。只有两个初始化及少量场景，尚不能据此证明普遍或理论收敛。']
        lines+=['','|三场景合计策略|完成ms|惩罚ms|原Reward总和|变化/R/KEEP/no-op|持有/后续switch/总费|','|---|---:|---:|---:|---|---|']
        for k,m in totals.items():lines.append(f'|{k}|{m["task_e2e"]*1000:.6f}|{m["task_penalized"]*1000:.6f}|{m["reward_sum"]:.4f}|{m["changes"]}/{m["redeploy"]}/{m["keep"]}/{m["noop"]}|{m["holding"]:.6f}/{m["switch"]:.6f}/{m["total"]:.6f}|')
        lines+=['','|last逐场景保持|完整段数|均值h|最长h|>=24h完整段|末尾右删失h|','|---|---:|---:|---:|---:|---:|']
        for i,z in enumerate(tests['last']):
            h=z['metrics']['holding_intervals'];lines.append(f'|{i}|{h["complete_count"]}|{h["mean"]}|{h["maximum"]}|{h["ge24"]}|{h["right_censored_hours"]}|')
        refs={}
        for label in ('DS093','DST100'):
            f=root/f'episodes/reference.{label}.json'
            if f.exists():refs[label]=c.read(f)['metrics']
        if refs:
            refs['last.test0']=tests['last'][0]['metrics'];lines+=['','成熟基准只作test0同流比较：','', '|策略|完成ms|惩罚ms|总费|严重槽/截尾|','|---|---:|---:|---:|---:|']
            for label,m in refs.items():lines.append(f'|{label}|{m["task_e2e"]*1000:.6f}|{m["task_penalized"]*1000:.6f}|{m["total"]:.6f}|{m["severe"]}/{m["censored"]}|')
        import matplotlib.pyplot as plt
        labels=list(totals);xx=np.arange(len(labels));fig,ax=plt.subplots(3,1,figsize=(12,10))
        ax[0].bar(xx-.18,[totals[k]['task_e2e']*1000 for k in labels],.36,label='真实完成')
        ax[0].bar(xx+.18,[totals[k]['task_penalized']*1000 for k in labels],.36,label='惩罚');ax[0].legend();ax[0].set_ylabel('三场景请求加权E2E / ms')
        bottom=np.zeros(len(labels))
        for field,label in [('initial','初始'),('holding','持有'),('switch','后续切换')]:
            ys=np.array([totals[k][field] for k in labels]);ax[1].bar(xx,ys,bottom=bottom,label=label);bottom+=ys
        ax[1].legend();ax[1].set_ylabel('三场景资源费用合计')
        ax[2].bar(xx,[totals[k]['changes'] for k in labels]);ax[2].set_ylabel('三场景实际变化合计')
        for a in ax:a.set_xticks(xx,labels);a.grid(axis='y',alpha=.2)
        ax[0].set_title('三个独立场景：每策略各168GS×24秒代表窗口+8秒tail；不平滑、不删失败')
        fig.tight_layout();fig.savefig(root/'figures/test_metrics.png',dpi=140);plt.close(fig)
    if (ROOT/'stopped.json').exists():
        s=c.read(ROOT/'stopped.json');lines+=['','## 停止记录','',f'状态{s["status"]}，种子{s["seed"]}，原因：{s["error"]}。完整trace保留stopped.json，不自动重试。']
    lines+=['','## 当前结论与交接','',
        '代码集成、烟测、正式训练、学习改善和最终目标分别核验。当前未启动的阶段没有结果，不用烟测曲线替代正式学习曲线。普通训练波动不证明退化，独立评价失败也不能删除。正式两种子结果完整前，不宣称收敛或可靠长期KEEP。',
        '', '原Reward图按真实8步或168步回合分段，不跨环境重置连线；训练与固定验证分图。每步需求、热门服务、动作、实际变化、费用、时延与场景ID见figures/training_plot_data.json；未产生的数据不绘制虚构曲线。原环境Reward与T实际归一化效用分别保留。',
        '', ('当前用户要求准备完毕等待手动启动，未安排后台正式训练。' if not formal else '正式执行记录见各阶段回执，未完成阶段不能视为完成。')+'完整命令均从项目根目录执行：','',
        '```powershell','C:\\tool\\python\\python.exe scripts/exp107_run.py --phase prepare',
        'C:\\tool\\python\\python.exe scripts/exp107_run.py --phase all',
        'C:\\tool\\python\\python.exe scripts/exp107_run.py --phase pause',
        'C:\\tool\\python\\python.exe scripts/exp107_run.py --phase resume',
        'C:\\tool\\python\\python.exe scripts/exp107_run.py --phase report','```','',
        'all由用户主动启动，两种子串行且无无限重试。pause在D/S真实回合或T完整物理边界保存；resume仅接受暂停及匹配身份，安全/异常停止不自动绕过。D/S中途崩溃不能假称任意步无损恢复。完整模型与物理快照留本机；GitHub仅代码、协议、compact、原图和轻量证据。',
        '', '源模型SHA与依赖完整清单见protocol.json；完整本地请求账本见各seed的episodes/，模型best/last及完整恢复见models/和states/current.pkl。源码SHA在code_revision.json，推送回执在backup_receipt.json。']
    (DOC/'AI_RESEARCH_REVIEW.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    c.write(ROOT/'outcome.json',dict(status=status,formal_started=formal,completed_seeds=list(outcomes),results=outcomes,budget=budget))


def backup(p):
    """Explicit EXP107 whitelist; never stage weights, old dirty files or large ledgers."""
    sources=['edge_joint/versioned_timing.py','scripts/exp107_engine.py','scripts/exp107_run.py','scripts/exp107_report.py']
    files=[Path(f) for f in sources]+list(DOC.glob('*.md'))
    for f in ROOT.rglob('*'):
        if not f.is_file() or f.suffix not in ('.json','.jsonl','.png'):continue
        if any(k in f.parts for k in ('episodes','states','models','node_dispatch','prefix')):continue
        if f.name in ('backup_receipt.json',):continue
        if f.stat().st_size<=30_000_000:files.append(f)
    manifest={str(f):dict(bytes=f.stat().st_size,sha256=c.sha(f)) for f in ROOT.rglob('*') if f.is_file() and (f.suffix in ('.pt','.pkl') or 'episodes' in f.parts)}
    c.write(ROOT/'local_manifest.json',manifest);files.append(ROOT/'local_manifest.json')
    def git(*args):return subprocess.check_output(['git',*args],text=True,encoding='utf8',stderr=subprocess.STDOUT).strip()
    try:
        assert git('branch','--show-current')==p['branch']
        assert not git('diff','--cached','--name-only'),'Do not incorporate pre-staged user work'
        for i in range(0,len(files),80):git('add','-f','--',*[str(x) for x in files[i:i+80]])
        if git('diff','--cached','--name-only'):git('commit','-m','EXP107 staged training evidence and research handoff')
        sha=git('rev-parse','HEAD');git('push','-u','origin',p['branch'])
        remote=git('ls-remote','origin','refs/heads/'+p['branch']).split()[0];assert remote==sha
        c.write(ROOT/'backup_receipt.json',dict(commit=sha,remote=remote,pushed=True,at=c.now().isoformat()))
    except Exception as ex:c.write(ROOT/'backup_receipt.json',dict(pushed=False,error=str(ex),at=c.now().isoformat()))
