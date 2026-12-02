"""UTF-8 handoff and unsmoothed data plots. No model or request-ledger publication."""
from pathlib import Path
import subprocess
import numpy as np
from scripts import exp112_engine as e
from scripts.exp107_report import offset
c=e.c;ROOT=e.ROOT;DOC=Path('research/EXP112')

def protocol_doc(p):
    DOC.mkdir(parents=True,exist_ok=True)
    text='''# EXP112 预登记协议

本轮只自动执行工程核验、80步可丢弃学习烟测、24步物理检查和8条旧模型冻结参考。正式双种子训练由用户本地启动。旧实验只读。

基准为 exp111-ranking-cross-seed / 44e7ce18b9c914e74e7875c7988f491401fceba7。使用同一源码目录的新分支 exp112-dynamic-user-lifecycle。

## 环境与个人计划

固定32节点、52无向链路、10服务、28阶段、work060工作量、资源、Finish-PF/KKT、最短路、即时部署及原截止规则。1步代表24物理秒与2宏观小时；168步代表14天需求形状，不是连续模拟14天请求。独立8步D/S回合和168步T回合仅在真实终点增加8秒tail。

初始3500、范围2500—4500。用户ID由独立计划种子及注册顺序组成。身份、区域、接入节点和个人五类偏好保持不变；活动区间为整数[s,e)，退出不清队列。每次登入先确定8—36周期时长，至少离线2周期后可重返；新登入人数中最多35%复用已离线身份。

波动计划的目标人数在2500—4500均匀抽取，目标保持12—30周期，每周期目标迁移不超过100人；退出只能按既有个人期限，不能提前取消。注册/重返填补到目标的缺口，因此实际下降可能晚于目标下降。区域登入热点每次目标切换重抽，权重4；基础节点权重对数正态sigma0.43、个人偏好混合Dirichlet alpha2。没有固定锯齿。稳定场景人数3500但仍有人员更替；增长/下降场景从3500向4500/2500推进，目标第84周期到达，允许个人期限造成下降滞后。完整参数在 configs/exp112_lifecycle.json。

计划跨度182期，在物理执行前生成并封存JSON与SHA256，支持case.lifecycle.plan_file指定外部计划，缺失则报错。D/S短回合从预登记0—159偏移处截取8期，场景类型按稳定/增长/下降/波动轮换。计划完整起点3500，短回合可开始于其他活跃规模。完整T回合从第1期开始。

固定人均20/3500请求/秒；无其他因子时2500/3500/4500对应14.285714/20/25.714286请求/秒。保留日内、长期强度、区域和服务偏好随机性；EXP112绕开旧work060每期总流量重归一化，人口及区域构成真实影响总负载。原场景不启用新配置。用户计划、需求创新、解码和探索使用分离随机流。

## 状态与学习

D原19维逐阶段节点特征加20维计划摘要，仍是原结构化Gaussian92维输出及合法28×32解码。T原53维加20维计划摘要加剩余期限，共74维；两者保留原隐藏层宽度。20维为当前及未来1/3/6期的全网和4区域人数，统一除以3500。摘要仅由登记计划产生，不读取未来随机业务、任务或奖励。S及D原小价值基线保持结构不变。旧EXP107参考用原D19维/T54维，丢弃新增计划信息，不改历史权重。

D原Reward=-10×period_mean惩罚时延−费用，gamma=.99；S原阶段DDQN；T=-C/C0−P/P0、lambda1、gamma1和原中心化/target规则。不同人口下D仍按环境步均值而T使用请求总量，目标不是完全相同；本轮披露差别而不修改权重。C0/P0仅用本种子5040步D/S训练数据封存为每步平均分子×168，后续固定。人口变化不会在T单步内重新归一化消除。

每种子D/S630×8，T8×168，再两次(D/S21×8+T168)，7056训练步。预期D/原价值基线各672，S43008，T3214真实更新。各阶段保留优化器、target、回放与RNG；T经验只抽取实际D/S版本相符样本，同版本不同场景可共用，记录唯一经验与真实抽样次数。无排序辅助项。分阶段交替更新不等于同一连续回合同步更新三模块。

## 数据、验收与预算

两种子20261113/20261117，独立EXP112命名空间。固定验证D/S0/315/630回合、T0/4/8回合及两轮交替各阶段末，共10×168步/种子。四类未见测试各168步，对照initial、last、同last D/S固定2h、固定24h和KEEP。相同外生用户及请求流逐条哈希核对，后继物理队列允许因策略不同分化。验证best按原Reward最大、并列取晚；测试统一last。

正常总量：正式训练14112 + 固定验证3360 + 测试6720 + 冻结旧模型参考1344 + 烟测80 + 检查24 =25640GS。硬上限26000，额外360只用于明确登记的工程失败/恢复尝试，禁止自动重试或追加算法。tail和事件另记。第一种子完整执行且未触发安全停止才进入第二种子，普通1%波动不设额外准入门槛。

非有限数、身份/资源守恒错误停止；连续3个已结算严重槽(原Reward≤−20)或大量截尾槽(≥10且≥1%)并伴随积压增长，停止后续运行。独立失败槽保留，不据此删点或调参。评价使用同一持续严重失效规则。失败后不自动重启。

最终逐种子、逐场景报告请求加权真实完成/惩罚均值、P99、截尾/drop/终局残留/完成率/severe；重叠失败计数不相加。相对同模型2h两项均值≤1.01，可靠性不降低、实际变化及switch严格减少、total不增加。400ms仅是期望量级。跨场景重新汇总分子分母，不能平均均值掩盖失败。

## 恢复与运行

DS只支持真实8步边界提交；T保存完整物理队列、环境、pending信用、下一实际候选和学习状态，可在请求暂停时恢复。未提交异常前缀保留并计账，不伪称任意断电无损，不自动重做梯度。预算文件与协议共同校验，不能换目录清零。

在项目根目录执行 C:\\tool\\python\\python.exe scripts/exp112_run.py --phase prepare，然后 --phase smoke。工程完成后等待用户运行 --phase train；--phase pause 请求安全暂停，--phase resume 仅接受明确暂停状态，--phase report 重建报告，--phase backup 仅归档轻量证据。正式训练完成自动报告与GitHub备份，权重/计划全表/完整请求账本/物理快照留本机。
'''
    (DOC/'PROTOCOL.md').write_text(text,encoding='utf8')

def curves(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False})
    zs=[c.read(f) for f in sorted((root/'compact').glob('*.json'))]
    if not zs:return []
    target=root/'figures';target.mkdir(exist_ok=True)
    train=sorted([z for z in zs if z.get('train') or z.get('stage')=='DS'],key=lambda z:offset(z['run']))
    groups=[('training_raw',train)] if train else []
    groups.extend((z['run'],[z]) for z in zs if z not in train)
    for name,episodes in groups:
        if not episodes:continue
        fig,ax=plt.subplots(8,1,figsize=(14,19),sharex=True)
        for z in episodes:
            rows=z['rows'];base=offset(z['run']) if name=='training_raw' else 0
            xs=[base+r['period'] for r in rows];color='tab:blue' if z.get('stage')=='DS' else 'tab:orange'
            data=[[r['reward_raw'] for r in rows],[1000*r.get('e2e_completed',np.nan) if r.get('e2e_completed') is not None else np.nan for r in rows],
                  [r.get('lifecycle',{}).get('active_users',np.nan) for r in rows],
                  [r.get('demand_rate',np.nan) for r in rows], [r.get('offered_cpu_load',np.nan) for r in rows],
                  [r.get('t_action',1) for r in rows], [r['backlog_out'] for r in rows],
                  [r['holding_cost']+r['switch_cost'] for r in rows]]
            for a,ys in zip(ax,data):a.plot(xs,ys,'.-',ms=1,lw=.5,color=color)
            ax[1].plot(xs,[1000*r['e2e_penalized'] for r in rows],lw=.6,color='tab:red',label='惩罚')
            for i in range(4):ax[2].plot(xs,[r.get('lifecycle',{}).get('region_users',[np.nan]*4)[i] for r in rows],lw=.5)
            ax[3].plot(xs,[r['requests']/24 for r in rows],lw=.5,color='tab:green')
            ax[5].scatter(xs,[int(r['active_matrix']!=r['old_matrix']) for r in rows],s=2,color='black')
            ax[7].plot(xs,[r['switch_cost'] for r in rows],lw=.5,color='tab:green')
        for a,label in zip(ax,['原始环境Reward','完成/惩罚E2E ms','全网与4区域活跃人数','理论/实际请求每秒','提供CPU负载','T动作/实际矩阵变化','窗口末积压请求','holding+switch / switch']):
            a.set_ylabel(label);a.grid(alpha=.2)
        ax[0].set_title(name+'：全部原始点；独立回合断线；蓝色D/S、橙色T/评价')
        ax[-1].set_xlabel('训练GS或回合环境步；每步24物理秒代表2宏观小时，E2E为真实请求时延')
        fig.tight_layout();fig.savefig(target/(name+'.png'),dpi=120);plt.close(fig)
    vals=sorted([z for z in zs if z['run'].startswith('val.')],key=lambda z:offset(z['run']))
    if vals:
        fig,ax=plt.subplots(3,1,figsize=(12,9),sharex=True)
        for policy in ('2h',None):
            vs=[z for z in vals if z.get('policy')==policy];xs=[offset(z['run']) for z in vs]
            for a,k,scale in zip(ax,['reward_sum','task_e2e','task_penalized'],[1,1000,1000]):
                a.plot(xs,[z['metrics'][k]*scale for z in vs],'.-',label=policy or '自主T');a.legend();a.grid(alpha=.2)
        for a,label in zip(ax,['固定评价Reward','请求加权完成E2E ms','请求加权惩罚E2E ms']):a.set_ylabel(label)
        ax[-1].set_xlabel('累计训练GS；同一用户计划与外生请求流；每次168步+8秒tail')
        fig.tight_layout();fig.savefig(target/'fixed_validation.png',dpi=130);plt.close(fig)
    return zs

def report(p):
    protocol_doc(p);DOC.mkdir(parents=True,exist_ok=True)
    budget=e.Engine(ROOT/'accounting',p).budget();zero=c.read(ROOT/'zero_checks.json') if (ROOT/'zero_checks.json').exists() else {}
    ready=(ROOT/'preparation.json').exists() and c.read(ROOT/'preparation.json')['complete']
    lines=['# EXP112 动态终端用户生命周期与分阶段D/S/T训练','',
        f"生成时间（北京时间）：{c.now().isoformat()}。基准提交 `{p['base_commit']}`；分支 `{p['branch']}`。",
        '',f"**工程准备：{'完成' if ready else '尚未全部通过'}。正式训练：{'已由用户启动，以下按实际账本报告' if (ROOT/'formal_started.json').exists() else '未启动，等待用户本地运行'}。工程核验不能替代收敛或独立研究验收。**",'',
        '目标是用户加入、退出及区域业务变化时维持低请求时延与可靠性，通过自主KEEP减少不必要的重部署和费用。D产生合法完整28×32矩阵，S逐请求逐阶段调度，T选择KEEP/REDEPLOY。保持原资源竞争与即时切换。',
        '', '## 实际修改与数学边界','',
        '旧需求路径在用户数变化时反调人均率，work060还重归一化总流量。新增独立配置绕开这两处抵消，固定人均20/3500请求/秒。节点、链路、阶段负载、原Reward及KKT没有改动。新用户ID不覆盖、不重编号；每次活动区间提前确定；用户退出只取消新的到达资格，在途任务继续执行。计划JSON及身份哈希保留本地。',
        'D增加20维计划摘要，原19维扩为39维；T从54扩为74维；S与D小价值基线不变。当前和未来1、3、6期的全网及四区域人数是已登记信息，不是未来随机请求。旧EXP107模型使用原接口，权重只读。',
        '无其他随机因子时2500/3500/4500用户对应14.285714/20/25.714286请求/秒；实际还乘原长期、日内和区域因子。D仍优化环境步平均惩罚时延，T使用全请求惩罚分子，因此跨人口规模的目标权重不完全相同。本轮不调Reward。C0/P0在各种子D/S基础训练后仅由其训练数据封存，人口增多对T惩罚总量的影响不会每期被抵消。',
        '完成E2E=真实完成时延总和/真实完成数；惩罚E2E=惩罚总和/到达数。晚完成与原截止截尾同时保留。汇总重新累加分子分母，原Reward与T训练效用分别保存。',
        '', '## 预登记执行量与恢复','',
        '每种子7056训练GS：630×8步D/S、8×168步T、两轮168步D/S与168步T。两种子正式24192GS（训练14112、固定验证3360、四场景五臂测试6720），旧模型参考1344，工程104，正常25640；尝试硬上限26000。预期每种子D/价值基线各672、S43008、T3214次更新。',
        f"实际总尝试 **{budget['attempted']}GS**，完成 **{budget['completed']}GS**；tail尝试/完成 {budget['tail_attempted']}/{budget['tail_completed']}秒；物理事件 {budget['events']}。",
        f"正式梯度 D={budget['D']}、价值基线={budget['baseline']}、S={budget['S']}、T={budget['T']}。工程梯度单列 D={budget['engineering_D']}、价值基线={budget['engineering_baseline']}、S={budget['engineering_S']}、T={budget['engineering_T']}。",
        'D/S仅在真实8步回合提交；T保存真实队列、在途请求、环境、下一候选、pending信用、target、优化器、回放与RNG。正常暂停支持恢复；异常未提交尝试仍计账，不静默重跑。不同场景同D/S版本共享有效Replay，旧版本不得重标。',
        '', '## 核验结果','',f"零GS核验：{'通过' if zero.get('passed') else '未完成'}。明细见 `runs/results/EXP112/zero_checks.json`。"]
    for name in ('smoke/result.json','physical_checks.json'):
        f=ROOT/name
        if f.exists():
            z=c.read(f);lines+=['',f'`{f}`：'+json_summary(z)]
    outcomes={}
    for root in [ROOT/'smoke',ROOT/'references',*[ROOT/f'seed{s}' for s in p['seeds']]]:
        zs=curves(root)
        if not zs:continue
        lines+=['',f'## {root.name} 实际结果','',
            '|回合/策略|到达/真实完成|完成ms|惩罚ms|惩罚/完成P99 ms|Reward总和|截尾/drop/残留/severe|变化/R/KEEP/no-op|initial/holding/switch/total|',
            '|---|---:|---:|---:|---:|---:|---|---|---|']
        chosen=[z for z in zs if not z['run'].startswith(('DS.base.','DS.alt.','T.base.','T.alt.'))]
        for z in chosen:
            m=z['metrics'];lines.append(f"|{z['run']}|{m['requests']}/{m['completed']}|{m['task_e2e']*1000:.4f}|{m['task_penalized']*1000:.4f}|{m['p99']*1000:.3f}/{m['completed_p99']*1000:.3f}|{m['reward_sum']:.5f}|{m['censored']}/{m['dropped']}/{m['terminal']}/{m['severe']}|{m['changes']}/{m['redeploy']}/{m['keep']}/{m['noop']}|{m['initial']:.5f}/{m['holding']:.5f}/{m['switch']:.5f}/{m['total']:.5f}|")
        lines+=['',f"全部逐点图与源统计位于 `{root}/figures/`、`{root}/compact/`，完整请求账本位于 `{root}/episodes/`。图不平滑、不删点、不裁负峰，回合重置断线。"]
        if root.name.startswith('seed'):
            if (root/'completion.json').exists():lines+=['',json_summary(c.read(root/'completion.json'))]
            tests={z['run']:z for z in zs if z['run'].startswith('test.')};res=[]
            for i in range(4):
                if f'test.{i}.last' in tests and f'test.{i}.2h' in tests:
                    a=c.acceptance(tests[f'test.{i}.last']['metrics'],tests[f'test.{i}.2h']['metrics']);res.append(a)
                    lines+=['',f"场景{i}最终last对同模型2h：{'通过' if a['passed'] else '未通过'}；完成时延变化{a['delay_pct']:.4f}%，total变化{a['total_pct']:.4f}%。"]
            outcomes[root.name]=res
            if len(res)==4:
                agg={label:c.summarize_evaluation([tests[f'test.{i}.{label}'] for i in range(4)]) for label in ('initial','last','2h','24h','keep')}
                c.write(root/'test_aggregate.json',agg);lines+=['',f"四场景按请求重新汇总：initial完成{agg['initial']['task_e2e']*1000:.4f}ms，last {agg['last']['task_e2e']*1000:.4f}ms，2h {agg['2h']['task_e2e']*1000:.4f}ms。各场景可靠性以表中结果为准。"]
    c.write(ROOT/'outcome.json',dict(engineering=ready,research_complete=all((ROOT/f'seed{s}/completion.json').exists() for s in p['seeds']),per_seed=outcomes))
    lines+=['','## 当前结论与复现','',
        '只有两种子实际训练、固定评价和四场景测试完成后，才能判断学习改善、趋稳和用户规模泛化。单次烟测梯度变化仅证明链路接通。旧模型参考只检查新环境兼容及风险，不能代替新模型训练。即使完成全部步数，也不能预先宣布收敛。',
        '稳定、增长、下降、区域波动来自预登记计划；高负载失败不得通过限流、加算力或强制部署隐藏。不同请求规模仍可能主导T总惩罚梯度，需用实际分层指标判断。当前只为计划新增状态，不声称其充分表达所有未来业务。',
        '', '```powershell',r'C:\tool\python\python.exe scripts/exp112_run.py --phase prepare',r'C:\tool\python\python.exe scripts/exp112_run.py --phase smoke',r'C:\tool\python\python.exe scripts/exp112_run.py --phase train',r'C:\tool\python\python.exe scripts/exp112_run.py --phase pause',r'C:\tool\python\python.exe scripts/exp112_run.py --phase resume',r'C:\tool\python\python.exe scripts/exp112_run.py --phase report','```',
        '训练命令由用户在项目根目录主动执行。日志在 `runs/results/EXP112/logs/`，进度与ETA在 `progress.json`，失败在 `stopped.json`/工程日志，累计账本在 `physical_budget.json` 与 `attempts.jsonl`。模型不上传。']
    f=ROOT/'sessions.jsonl'
    if f.exists():
        import json
        sessions=[json.loads(x) for x in f.read_text(encoding='utf8').splitlines() if x.strip()]
        lines+=['',f"已登记运行活动墙钟合计：{sum(x['seconds'] for x in sessions):.3f}秒（每次kind分列在sessions.jsonl，不包含未登记人工开发时段）。"]
    smoke=ROOT/'smoke/result.json'
    if smoke.exists():
        z=c.read(smoke);rate=(z['DS_seconds']/8*10752+z['T_seconds']/72*13440)/24192
        lines+=['',f"烟测估算正式24192GS约{rate*24192/3600:.2f}小时，初步范围{rate*24192*.8/3600:.2f}—{rate*24192*1.8/3600:.2f}小时；随机模型积压可能延长，正式启动后按实测修订北京时间ETA。"]
    receipt=ROOT/'backup_receipt.json'
    if receipt.exists():lines+=['',f"最近归档回执：`{receipt}`；提交 `{c.read(receipt).get('commit','未成功')}`。"]
    (DOC/'AI_RESEARCH_REVIEW.md').write_text('\n'.join(lines)+'\n',encoding='utf8')

def json_summary(z):
    # Short factual receipt, never substitutes raw dictionaries for research explanation.
    keys=('complete','passed','physical_gs','additional_gs','wall_seconds','counts','exited_users_pending_requests','those_finished_later','models_optimizer_replay_rng_roundtrip','full_physics_fingerprint_roundtrip','next_batch_exact')
    return '；'.join(f'{k}={z[k]}' for k in keys if k in z)

def backup(p):
    sources=['edge_d/user_lifecycle.py','edge_joint/lifecycle_learning.py','edge_joint/adaptive_training.py','scripts/exp088_run.py','scripts/exp106_physics.py','configs/exp112_lifecycle.json',*[f'scripts/exp112_{s}.py' for s in ('engine','checks','run','report')]]
    files=[Path(f) for f in sources]+list(DOC.glob('*.md'))
    manifest={}
    for f in ROOT.rglob('*'):
        if not f.is_file():continue
        if f.suffix in ('.pt','.pkl') or any(k in f.parts for k in ('episodes','plans','prefix','states')):
            manifest[str(f)]=dict(bytes=f.stat().st_size,sha256=c.sha(f));continue
        if f.name=='backup_receipt.json':continue
        if f.suffix in ('.json','.jsonl','.png','.log') and f.stat().st_size<30_000_000:files.append(f)
    c.write(ROOT/'local_manifest.json',manifest);files.append(ROOT/'local_manifest.json')
    def git(*args):return subprocess.check_output(['git',*args],text=True,encoding='utf8',stderr=subprocess.STDOUT).strip()
    try:
        assert git('branch','--show-current')==p['branch']
        assert not git('diff','--cached','--name-only'),'Preserve pre-staged work'
        for i in range(0,len(files),70):git('add','-f','--',*[str(f) for f in files[i:i+70]])
        if git('diff','--cached','--name-only'):git('commit','-m','EXP112 dynamic users, plan observations and staged training preparation')
        sha=git('rev-parse','HEAD');git('push','-u','origin',p['branch'])
        remote=git('ls-remote','origin','refs/heads/'+p['branch']).split()[0];assert remote==sha
        c.write(ROOT/'backup_receipt.json',dict(commit=sha,remote=remote,pushed=True,at=c.now().isoformat()))
    except Exception as ex:
        c.write(ROOT/'backup_receipt.json',dict(pushed=False,error=str(ex),at=c.now().isoformat()));raise
