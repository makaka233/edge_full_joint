"""Read-only EXP100 figures and Chinese single-file handoff."""
from pathlib import Path
import json
import hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('runs/results/EXP100');DOC=Path('research/EXP100')
ARMS=('fixed_lambda','adaptive_lambda');POLICIES=('initial',*ARMS,'2h','24h','keep')
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def write(p,z):Path(p).write_text(json.dumps(z,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
def aggregate(items):
    ms=[z['metrics'] for z in items]
    out={k:sum(m[k] for m in ms) for k in ('requests','completed','task_completed_sum','penalized_sum','censored','dropped','terminal','severe','changes','redeploy','keep','noop','initial','holding','switch','total','candidate_calls','candidate_seconds')}
    out.update(task_e2e=out['task_completed_sum']/out['completed'],task_penalized=out['penalized_sum']/out['requests'],
               reward=float(np.mean([z['reward_raw'] for x in items for z in x['rows']])),
               utility_eval1=sum(m['utility_eval1'] for m in ms))
    return out
def generate(p):
    figures=ROOT/'figures';figures.mkdir(exist_ok=True)
    records=[read(f) for f in (ROOT/'compact').glob('*.json')]
    progress=read(ROOT/'progress.json') if (ROOT/'progress.json').exists() else {'status':'registered'}
    budget=read(ROOT/'physical_budget.json') if (ROOT/'physical_budget.json').exists() else {}
    trains={a:sorted([z for z in records if z['train'] and z['run'].endswith(a)],key=lambda z:z['case']['index']) for a in ARMS}
    tests={a:sorted([z for z in records if z['case']['part']=='test' and z['run'].endswith('.'+a)],key=lambda z:z['case']['index']) for a in POLICIES}
    vals=sorted([z for z in records if z['case']['part']=='validation'],key=lambda z:z['run'])
    feeds=[read(f) for f in sorted((ROOT/'feedback').glob('*.json'))]
    full_test=all(len(x)==3 for x in tests.values());summary={a:aggregate(x) for a,x in tests.items() if x};judgments={}
    same_flow=None
    if full_test:
        same_flow=all(len({tests[a][i]['trace_hash'] for a in POLICIES})==1 for i in range(3));assert same_flow
        base=summary['2h']
        for arm in (*ARMS,'24h','keep'):
            m=summary[arm]
            lat=m['task_e2e']<=1.01*base['task_e2e'] and m['task_penalized']<=1.01*base['task_penalized']
            reli=all(all(x['metrics'][k]<=b['metrics'][k] for k in ('censored','dropped','terminal','severe')) and x['metrics']['completion_rate']>=b['metrics']['completion_rate'] for x,b in zip(tests[arm],tests['2h']))
            cost=m['changes']<base['changes'] and m['switch']<base['switch'] and m['total']<=base['total']
            judgments[arm]=dict(latency=bool(lat),reliability=bool(reli),cost=bool(cost),passed=bool(lat and reli and cost),
              e2e_relative_percent=100*(m['task_e2e']/base['task_e2e']-1),cost_relative_percent=100*(m['total']/base['total']-1),
              per_case_latency=[bool(x['metrics']['task_e2e']<=1.01*b['metrics']['task_e2e'] and x['metrics']['task_penalized']<=1.01*b['metrics']['task_penalized']) for x,b in zip(tests[arm],tests['2h'])])
    counts={a:dict(episodes=len(trains[a]),steps=168*len(trains[a]),T_updates=trains[a][-1]['T_updates'] if trains[a] else 0,
                   lambda_last=trains[a][-1]['lambda_collection'] if trains[a] else 1.) for a in ARMS}
    outcome=dict(status=progress['status'],actual=counts,independent_test_complete=full_test,same_flow=same_flow,
                 results=summary,criteria=judgments,formal_D_updates=0,formal_S_updates=0)
    write(ROOT/'outcome.json',outcome)
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False})
    if any(trains.values()):
        fig,axes=plt.subplots(2,2,figsize=(14,8))
        for j,a in enumerate(ARMS):
            for z in trains[a]:
                x=[z['case']['index']*168+v['period'] for v in z['rows']]
                axes[0,j].plot(x,[v['reward_raw'] for v in z['rows']],lw=.65,color='tab:blue')
                axes[1,j].plot(x,[1000*v['true_completed_sum']/v['true_completed'] if v['true_completed'] else np.nan for v in z['rows']],lw=.65,color='tab:blue')
                axes[1,j].plot(x,[1000*v['e2e_penalized'] for v in z['rows']],lw=.6,ls='--',color='tab:orange')
                for ax in axes[:,j]:ax.axvline(x[0],lw=.4,color='gray',alpha=.4)
            axes[0,j].set_title(a);axes[0,j].set_ylabel('原始 Reward（EXP093 定义）')
            axes[1,j].set_ylabel('该步请求完成/惩罚 E2E / ms');axes[1,j].set_xlabel('累计训练环境步')
        for ax in axes.flat:ax.grid(alpha=.2)
        fig.suptitle('EXP100 全部原始训练记录；不平滑、不删负峰\n每168步一个回合，每步24秒代表2宏观小时；不同回合请求流不同')
        fig.tight_layout();fig.savefig(figures/'T_training_raw.png',dpi=150);plt.close(fig)
    if vals:
        fig,axes=plt.subplots(1,2,figsize=(12,4.5))
        initial=next((z for z in vals if z['run'].endswith('.initial')),None)
        for a in ARMS:
            items=([initial] if initial else [])+sorted([z for z in vals if '.'+a+'.' in z['run']],key=lambda z:int(z['run'].split('.')[-1]))
            if not items:continue
            x=[0 if z is initial else int(z['run'].split('.')[-1])*168 for z in items]
            axes[0].plot(x,[z['metrics']['reward'] for z in items],'o-',label=a)
            axes[1].plot(x,[z['metrics']['task_e2e']*1000 for z in items],'o-',label=a+' 完成')
            axes[1].plot(x,[z['metrics']['task_penalized']*1000 for z in items],'s--',label=a+' 惩罚')
        for label in ('2h','24h','keep'):
            z=next((z for z in vals if z['run'].endswith('.'+label)),None)
            if z:
                axes[0].axhline(z['metrics']['reward'],ls=':',label=label)
                axes[1].axhline(z['metrics']['task_e2e']*1000,ls=':',label=label)
        for ax in axes:ax.grid(alpha=.2);ax.legend(fontsize=7);ax.set_xlabel('累计训练环境步')
        axes[0].set_ylabel('固定评价原始 Reward / 步');axes[1].set_ylabel('请求加权 E2E / ms')
        fig.suptitle('同一168步固定评价回合；只连接真实检查点；24秒物理窗口/步')
        fig.tight_layout();fig.savefig(figures/'T_fixed_validation.png',dpi=150);plt.close(fig)
    if feeds:
        fig,axes=plt.subplots(2,1,figsize=(10,6),sharex=True);x=[z['index']+1 for z in feeds]
        axes[0].plot(x,[z['lambda_used'] for z in feeds],'o-',label='本回合实际使用λ')
        axes[0].plot(x,[z['lambda_next_proposed'] for z in feeds],'s--',label='下一回合建议λ（末次不应用）')
        axes[1].plot(x,[100*z['g_raw'] for z in feeds],'o-',label='原始超限百分比');axes[1].axhline(0,color='gray')
        for ax in axes:ax.legend();ax.grid(alpha=.2)
        axes[1].set_xlabel('训练回合');fig.tight_layout();fig.savefig(figures/'lambda_feedback.png',dpi=150);plt.close(fig)
    if full_test:
        fig,axes=plt.subplots(2,3,figsize=(14,7))
        for i in range(3):
            labels=list(POLICIES);x=np.arange(len(labels))
            axes[0,i].bar(x,[tests[a][i]['metrics']['task_e2e']*1000 for a in labels])
            axes[1,i].bar(x,[tests[a][i]['metrics']['total'] for a in labels])
            for ax in axes[:,i]:ax.set_xticks(x,labels,rotation=40,ha='right');ax.grid(axis='y',alpha=.2)
            axes[0,i].set_title(f'独立测试场景{i}');axes[0,i].set_ylabel('完成 E2E / ms');axes[1,i].set_ylabel('总资源费用代理')
        fig.suptitle('EXP100 独立测试；每策略168步、末尾8秒结算；模型冻结')
        fig.tight_layout();fig.savefig(figures/'independent_test.png',dpi=150);plt.close(fig)
    t=['# EXP100：恢复EXP093后的T持续训练','',
       f"执行状态：**{progress['status']}**。EXP093的D/S算法、物理代码和训练回合未修改；T阶段正式D/S新增更新均为0。以下以实际完成文件计数，不把未执行项目视为通过。",'',
       '## 起点、保护与方法','',
       f"唯一源码基线：{p['base']}；新分支{p['branch']}。原EXP097–099路线不参与本轮。历史分支、模型、日志及未提交修改保留，350个文件逐字节保护记录位于preservation/manifest.json。EXP093两种子模型initial/best/last/resume与各自proof哈希核对；各原5040步、630次D更新、40320次S更新。",'',
       '原D/S仍是630个8步训练回合。仅用丢弃副本运行一次原8步D/S烟测；成熟模型不会被烟测更新。T固定使用新环境Seed20261113 last，S target按EXP093已用评价加载契约复制源online，所有D/S网络冻结；T从随机参数、空Adam与空Replay开始，两臂初始张量/采样/探索种子相同。', '',
       '每个T回合168步，队列、布局和在途任务在8步更新边界连续；只在真正末尾进行8秒tail。D每步产生唯一合法候选，T只决定KEEP/REDEPLOY，无候选池、最短保持或动作配额。每步仍执行D候选推理。work060、32节点、28阶段、3500用户、Finish-PF/KKT及原费用/Reward全部保留。24秒是代表窗口，不是完整两小时事件仿真。','',
       'T沿基线54→32→16 Dueling DDQN；lr=3e-4、batch64、均匀Replay20000、Huber、clip5、每64次更新hard target。每8环境步执行最多16次更新，且不超过该批新事实转移数的2倍；Replay未满64时跳过且不补做。这是把既有每经验2次更新分散到连续短批次，不使用回合末334次集中更新。每臂计划2546次正式更新。','',
       '明确采用168步有限任务：γ=1、剩余时长h输入保留；非终止8步边界done=False并bootstrap，末步done=True。没有将γ=.99的信用直接移植。本轮不声称无限期平均成本已解决。','',
       f"归一化尺度仅由EXP093 Seed13训练日志计算：C0={p['scales']['C0']:.12g}，P0={p['scales']['P0']:.12g}。效用为−C/C0−λP/P0，P为所有请求惩罚分子；原Reward保持−10×该步请求惩罚均值−C。两种量分别保存。固定b0={p['b0']:.12g}，Q=q+h*b0；TD目标为u−b0+(1−done)q_target，λ改变时仍用原始分子重算。",'',
       'cohort1在第2步释放；中间步释放上一cohort，末步同时释放最后两cohort；绝对截止不变。每回合验证Σu=−(C_total−c1)/C0−λP_total/P0。c1包含首步持有与初始费用，完整比较仍计入全部成本。普通批次不提前判失败或读取未来结果。','',
       '固定臂λ=1；自适应臂g=P_train/P_2h−1.01，λ_next=clip(λ+10*clip(g,−.1,.1),1,10)。每回合先运行同流2h参照，两臂采集并按8步更新；完整采集结束才形成反馈，下一回合开始应用并继续真实学习。最后一次只报告建议值，不把未经训练的新λ贴到last。两臂在同样的7个回合边界同步target。反馈来自带探索训练轨迹，不是确定性策略的独立约束保证。','',
       '## 实际训练与检查','', '|训练臂|已完成回合/8|环境步|T更新|最后实际λ|','|---|---:|---:|---:|---:|']
    for a,v in counts.items():t.append(f"|{a}|{v['episodes']}|{v['steps']}|{v['T_updates']}|{v['lambda_last']:.6f}|")
    if (ROOT/'smoke.json').exists():
        s=read(ROOT/'smoke.json');t += ['',f"烟测：原D/S 8步、D更新{s['DS']['D_updates']}、S更新{s['DS']['S_updates']}；T非终止72步。工程T实际共{s['engineering_T_updates']}次更新：初次16次加2次恢复检查；首次内存副本共享Adam缓存导致检查失败，改用实际文件保存加载后，复用已有71条经验重做16+2次更新，未新增物理步。恢复后下一批参数与采样RNG一致={s['restored_next_update_identical']}；工程参数与Replay不进入正式训练。",'']
    t += ['## 全部固定评价与独立测试','',
          '完整请求均值按真实分子/分母计算；不同场景不简单平均均值。censor与晚完成可能重叠；severe仍为原Reward≤−20诊断项。P99不新增为硬门槛。','',
          '|记录|原Reward/步|完成/惩罚E2E ms|P99完成/惩罚 ms|到达/完成|截尾/drop/终残/severe|KEEP/R/实际变化/no-op|初始/持有/后续switch/总费|U_eval(λ=1)|',
          '|---|---:|---|---|---|---|---|---|---:|']
    for z in vals+[z for a in POLICIES for z in tests[a]]:
        m=z['metrics'];t.append(f"|{z['run']}|{m['reward']:.6f}|{1000*m['task_e2e']:.4f}/{1000*m['task_penalized']:.4f}|{1000*m['completed_p99']:.4f}/{1000*m['p99']:.4f}|{m['requests']}/{m['completed']}|{m['censored']}/{m['dropped']}/{m['terminal']}/{m['severe']}|{m['keep']}/{m['redeploy']}/{m['changes']}/{m['noop']}|{m['initial']:.5f}/{m['holding']:.5f}/{m['switch']:.5f}/{m['total']:.5f}|{m['utility_eval1']:.6f}|")
    t += ['', 'U_eval只是固定λ=1的统计，不改写被测检查点的实际λ。费用不包含D候选推理成本，候选次数和解码耗时另存metrics。','',
          '## 总体验收与研究结论','']
    if full_test:
        t += ['|策略|完成/惩罚均值 ms|实际变化|后续switch|总费|','|---|---|---:|---:|---:|']
        for a,m in summary.items():t.append(f"|{a}|{m['task_e2e']*1000:.4f}/{m['task_penalized']*1000:.4f}|{m['changes']}|{m['switch']:.5f}|{m['total']:.5f}|")
        for a,j in judgments.items():t += ['',f"{a}：任务加权1%时延={j['latency']}，逐场景可靠性={j['reliability']}，部署/费用={j['cost']}，完整通过={j['passed']}；逐场景1%结果{j['per_case_latency']}；总体时延差{j['e2e_relative_percent']:+.4f}%，总费用差{j['cost_relative_percent']:+.4f}%。"]
        for a in ARMS:
            m=summary[a];b=summary['initial']
            t += ['',f"{a}相对随机T：完成E2E {b['task_e2e']*1000:.4f}→{m['task_e2e']*1000:.4f}ms，惩罚E2E {b['task_penalized']*1000:.4f}→{m['task_penalized']*1000:.4f}ms，总费{b['total']:.5f}→{m['total']:.5f}。"]
            for z in tests[a]:
                h=z['metrics']['holding_intervals'];t += [f"{z['run']}：完整保持{h['complete_count']}段，平均/最长{h['mean']}/{h['maximum']}小时，≥24小时{h['ge24']}段，末段右删失{h['right_censored_hours']}小时；最差原Reward {z['metrics']['worst_reward']:.6f}，所在步{z['metrics']['worst_period']}。"]
        if any(judgments[a]['passed'] for a in ARMS):
            t += ['', '至少一条T臂获得完整开发门槛支持。最小后续联合方案应保留EXP093成熟D/S冻结对照及模型回滚点，以小比例D/S更新和相同独立评价检查协同收益；必须分别核验D/S固定2h质量不退化。该方案本轮不执行。']
        else:t += ['', '本轮没有T臂通过全部开发验收，不把真实更新、单独效用改善或两种动作出现当成成功；本轮不启动三模块联合训练。']
        t += ['', '自适应λ是否有额外价值以两臂相同预算的独立性能/费用表判断；不得因新反馈未获胜而弱化固定λ对照。三个测试场景属于同一T初始化，不构成跨初始化收敛或统计非劣证明。']
    else:t += ['独立测试尚未完整完成，T学习收益、λ机制收益、相对2h/24h的验收和动作稳定性尚无完整结论。未执行项保留为未完成。']
    t += ['', '## 运行预算、恢复与证据','',f"截止{p['deadline']}；当前累计活动{progress.get('elapsed_seconds',0):.1f}秒，从任务开始计入实现时间。计划8480物理步，上限8816（多余336仅供必要失败重试）；正式T更新上限5092，工程T上限{p['engineering_T_update_limit']}。计数：{budget}。原DS烟测1/64次更新为丢弃副本，与正式D/S零更新分列。",'',
          '训练8回合×两臂加同流2h参考=4032步；固定验证8条=1344步；三个独立测试场景×6策略=3024步；D/S烟测8步，T烟测72步。总50个完整T评价/训练回合，尾部合计408秒（含D/S烟测8秒）。不是一条连续的多日事件仿真。','',
          '只支持完整回合检查点恢复；中途失败从最近完整学习状态重演，失败物理前缀和尝试计数保留。缺失完整账本的前缀不当完成结果。λ反馈由回合编号幂等登记，last不重复更新。监督进程在08:00前留出归档时间；若保守估计无法完成完整计划，则明确停止，不偷偷缩短回合。','',
          '`C:\\tool\\python\\python.exe scripts/exp100_run.py --phase all`：一键执行/相同身份恢复。`--phase report`：仅读取结果重画报告。`--phase pause`：在当前任务结束后停止新增任务。模型与Replay位于models/，完整请求账本在episodes/，失败前缀在prefix/。','',
          '模型、源码依赖、原始结果身份见protocol.json、restoration_audit.json；当前进度progress.json，ETA在eta.json；实际尝试attempts.jsonl，梯度日志updates/，λ反馈feedback/。旧EXP093证据只读，没有调用旧register/train。','']
    if (ROOT/'error.json').exists():t += ['实际停止/错误记录：', '```',read(ROOT/'error.json')['trace'],'```','']
    for name in ['EXP093.20261113.train.raw.png','EXP093.20261117.train.raw.png','EXP093.20261113.fixed.png','EXP093.20261117.fixed.png','T_training_raw.png','T_fixed_validation.png','lambda_feedback.png','independent_test.png']:
        if (figures/name).exists():t += [f'![{name}](../../runs/results/EXP100/figures/{name})','']
    t += ['Git提交见backup_receipt.json；模型与完整账本只保留本机，不上传权重，不制作ZIP。','']
    DOC.mkdir(exist_ok=True);(DOC/'AI_RESEARCH_REVIEW.md').write_text('\n'.join(t),encoding='utf8')
    manifests={}
    for f in [*(ROOT/'models').glob('*.pt'),*(ROOT/'episodes').glob('*.json')]:
        h=hashlib.sha256()
        with f.open('rb') as stream:
            for chunk in iter(lambda:stream.read(4*1024*1024),b''):h.update(chunk)
        manifests[str(f)]=dict(bytes=f.stat().st_size,sha256=h.hexdigest())
    write(ROOT/'local_manifest.json',manifests)
    write(ROOT/'completion_audit.json',dict(status=progress['status'],actual=counts,test_complete=full_test,
          physical=budget,formal_D_updates=0,formal_S_updates=0,criteria=judgments))
