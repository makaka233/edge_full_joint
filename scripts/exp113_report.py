"""Rebuild EXP113 tables, raw scientific plots and single-file handoff (zero GS)."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scripts.exp113_run import ROOT,DOC,read,write,sha,fp,verify,now,world

def table(headers,rows):
    return '\n'.join(['|'+'|'.join(headers)+'|','|'+'|'.join(['---']*len(headers))+'|']+
                    ['|'+'|'.join(str(x) for x in row)+'|' for row in rows])
def f(x,d=3):return '未定义' if x is None else f'{x:.{d}f}'

def report():
    p=verify();cfg=read('configs/exp113_resources.json');res=read(ROOT/'resource_tables.json');static=read(ROOT/'static.json');budget=read(ROOT/'budget.json')
    outputs=[read(ROOT/f"compact/{c['id']}.{a}.json") for c in p['cases'] for a in p['arms'] if (ROOT/f"compact/{c['id']}.{a}.json").exists()]
    audit=[]
    for z in outputs:
        assert z['protocol']==fp(p) and sha(ROOT/z['ledger_file'])==z['ledger_sha']
        assert z['matrix_sha']==fp(static[z['arm']]['layout']['matrix']), 'Archived physical layout changed'
        ledger=read(ROOT/z['ledger_file']);s=z['summary'];rows=z['rows']
        assert len(rows)==z['case']['h'] and s['arrivals']==len(ledger)
        true=[r['finish']-r['arrival'] for r in ledger if r['finish'] is not None]
        assert np.isclose(sum(true),s['completed_sum']) and np.isclose(sum(r['penalized_delay'] for r in ledger),s['penalized_sum'])
        assert np.isclose(sum(r['reward_raw'] for r in rows),s['reward_sum'])
        assert all(np.isfinite(r['reward_raw']) for r in rows)
        assert s['parameter_updates']==0
        audit.append(dict(name=z['name'],ledger_sha=z['ledger_sha'],requests=len(ledger),steps=len(rows),passed=True))
    for case in p['cases']:
        arms=[x for x in outputs if x['case']['id']==case['id']]
        if len(arms)==2:assert arms[0]['trace_hash']==arms[1]['trace_hash'] and arms[0]['plan_identity']==arms[1]['plan_identity']
    complete=len(outputs)==12 and budget['completed_gs']==736 and budget['attempted_gs']==736 and budget['tail_seconds']==96
    write(ROOT/'completion_audit.json',dict(time=now(),complete=complete,conclusion='需要校准',ledger_audit=audit,
      source_hashes_unchanged=True,paired_requests_identical=True,budget=budget,training=False,gradients=0))
    figdir=ROOT/'figures';figdir.mkdir(exist_ok=True)
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','DejaVu Sans'],'axes.unicode_minus':False,'font.size':9})
    names={'smoke':'稳定烟测','stable':'3500人稳定','grow':'增长末段','decline':'下降末段','regional':'区域波动','grow_full':'完整增长回合'}
    colors={'multi':'#2466a8','mono':'#db682b'};labels={'multi':'分阶段','mono':'完整聚合'}
    for case in p['cases']:
        sets=[z for z in outputs if z['case']['id']==case['id']]
        if not sets:continue
        fig,axes=plt.subplots(3,2,figsize=(12,10),layout='constrained')
        for z in sets:
            rows=z['rows'];x=[r['step'] for r in rows];col=colors[z['arm']];lab=labels[z['arm']]
            axes[0,0].plot(x,[r['reward_raw'] for r in rows],'.-',lw=.8,ms=2,label=lab,color=col)
            axes[0,1].plot(x,[r['true_e2e']*1000 if r['true_e2e'] is not None else np.nan for r in rows],'.-',lw=.8,ms=2,label=lab+'完成',color=col)
            axes[0,1].plot(x,[r['e2e_penalized']*1000 for r in rows],':',lw=1,label=lab+'惩罚',color=col)
            axes[1,0].plot(x,[r['p99']*1000 for r in rows],'.-',lw=.8,ms=2,label=lab,color=col)
            axes[1,1].plot(x,[r['cpu_work'] for r in rows],'.-',lw=.8,ms=2,label=lab,color=col)
            axes[2,0].plot(x,[r['link_work'] for r in rows],'.-',lw=.8,ms=2,label=lab,color=col)
        rows=sets[0]['rows'];x=[r['step'] for r in rows]
        ax=axes[2,1];ax.plot(x,[r['lifecycle']['active_users'] for r in rows],color='#333',label='活跃人数')
        twin=ax.twinx();twin.plot(x,[r['requests']/24 for r in rows],color='#23935c',label='实际请求/秒',lw=.9)
        twin.plot(x,[r['theoretical_rate'] for r in rows],color='#23935c',ls=':',label='当期理论请求/秒')
        twin.legend(loc='lower right',fontsize=7);twin.set_ylabel('请求/秒')
        titles=['原始环境Reward','请求加权E2E（毫秒）','惩罚口径P99（毫秒）','窗口末CPU剩余工作（CU）','窗口末有线剩余工作（Mbit）','人口与外生需求']
        for ax,title in zip(axes.flat,titles):ax.set_title(title);ax.set_xlabel('本回合环境步（GS）');ax.legend(fontsize=7);ax.grid(alpha=.2)
        fig.suptitle(f"EXP113 {names.get(case['id'],case['id'])}：零梯度物理轨迹\n每GS为24秒物理窗口，代表2小时宏观周期；回合间不连线；无平滑、无删点")
        fig.savefig(figdir/f"raw_{case['id']}.png",dpi=160);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(12,7),layout='constrained')
    for j,arm in enumerate(p['arms']):
        usage=np.asarray(static[arm]['layout']['usage']);caps=np.asarray([[n['available_ram'],n['available_ssd']] for n in res['nodes']])
        for d in range(2):
            axes[d,j].bar(range(32),usage[:,d]);axes[d,j].plot(range(32),caps[:,d],'k.-',label='可用容量')
            axes[d,j].set_title(labels[arm]+(' RAM' if d==0 else ' SSD'));axes[d,j].set_xlabel('节点ID');axes[d,j].set_ylabel('GiB');axes[d,j].legend()
    fig.suptitle('静态合法部署资源占用（不含CPU排队能力保证）');fig.savefig(figdir/'resource_usage.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained',sharey=True)
    for j,arm in enumerate(p['arms']):
        zs=[z for z in outputs if z['arm']==arm];x=np.arange(len(zs));bottom=np.zeros(len(zs))
        for part,col in [('wireless','#7eb0d5'),('wired','#fd7f6f'),('compute','#7aaf80')]:
            v=np.asarray([z['summary']['components_mean'][part]*1000 for z in zs]);axes[j].bar(x,v,bottom=bottom,label=part,color=col);bottom+=v
        axes[j].set_xticks(x,[names.get(z['case']['id'],z['case']['id']) for z in zs],rotation=30);axes[j].set_ylabel('真实完成E2E（毫秒）');axes[j].set_title(labels[arm]);axes[j].legend()
    fig.suptitle('实际事件时间分解：无线入口／有线排队与传输／CPU排队与执行\n每环境步为24秒物理窗口，代表2小时宏观周期；按真实完成请求汇总');fig.savefig(figdir/'delay_components.png',dpi=160);plt.close(fig)
    doc=['# EXP113：资源参数校准与物理时延可达性验证',
      '**结论：需要校准。** 本轮已完成预登记物理矩阵的状态：'+('全部完成。' if complete else '尚未全部完成。')+
      ' 两种组织的合法部署及事件引擎可运行，不等于真实业务资源参数已经得到实测支持。本轮无强化学习、无成熟权重、无梯度更新。',
      '## 1. 研究起点与保护边界',
      f"源提交 `{p['base_commit']}`，分支 `exp113-resource-physical-calibration`。EXP112已验收环境为旧参数唯一来源，缺失的此前候选表未被当作事实。源文件身份逐一核对；原EXP112模型和账本未修改。",
      '32节点、52条无向物理链路、10种服务、28阶段（前8种各3阶段，后2种各2阶段）。CPU、无线入口、有线容量、固定最短路、原Finish-PF与KKT、用户生命周期和请求生成保持不变。',
      '聚合方式逐服务相加CPU工作量、RAM及SSD，保留首阶段输入及末阶段输出，改为一次整体计算。资源求和不利用容器层去重或模型共享。原引擎E2E截止于最后计算完成，不含返回终端的最终输出传输；两组织边界相同。这是现有模型局限，并未在本轮改写。',
      '旧EXP112阶段SSD实际范围为3.7438～43.0724，节点SSD为80～160；没有查到115～140GB阶段表。原值是仿真容量指标，不能未经溯源称为真实业务磁盘测量。本轮替换RAM/SSD容量与占用，保留旧CPU及输入输出数值。',
      '## 2. 参数依据、单位与未验证部分',
      'RAM统一用GiB；设备标称SSD的十进制GB按GB×10^9/2^30换算GiB。每区按原CPU升序分配相同的8个容量角色，节点ID与CPU不变；角色在物理测试之前登记。CPU单位CU/s不是某款CPU的实测吞吐，不能从设备型号反推本工程的实际延迟。',
      f"官方NUC12预装配置包含8/16GB内存和500GBSSD，内存规格支持最高64GB。不同容量组合是本研究候选配置，并非所有组合均为官方出厂型号。[预装配置]({cfg['sources']['nuc_preinstalled']}) [内存上限]({cfg['sources']['nuc_memory_limit']})。",
      f"Dell R350支持最高128GB内存及多种磁盘位；64GB为可配置等级。[官方规格]({cfg['sources']['dell_r350']})。250/500/1000GB SSD容量等级可由Samsung官方资料核验，但服务器盘型应另行匹配，不能声称NVMe970EVO就是R350兼容盘。[容量来源]({cfg['sources']['ssd_capacity']})。",
      '系统和已有业务预留量是预登记假设，未测量真实后台业务。Kubernetes将可分配资源与系统/组件预留区分，但不为本表具体数值背书。[Node Allocatable](https://kubernetes.io/docs/tasks/administer-cluster/reserve-compute-resources/)。',
      '### 32节点最终候选表',
      table(['ID','区域/CPU排名','CPU原值CU/s','旧RAM/SSD','容量角色','物理RAM/SSD(GiB)','系统RAM/SSD','业务RAM/SSD','可用RAM/SSD'],[
       [n['id'],f"{n['region']}/{n['cpu_rank']}",f(n['original_cpu']),f"{n['original_ram']}/{n['original_ssd']}",n['role'],
       f"{n['ram_gib']}/{f(n['ssd_physical_gib'])}",f"{n['system_ram']}/{n['system_ssd']}",f"{n['business_ram']}/{n['business_ssd']}",f"{n['available_ram']}/{f(n['available_ssd'])}"] for n in res['nodes']]),
      '### 28阶段最终候选表',
      '功能名称依据原内部消息目录解释，并非已经实现这些生产应用。CPU/input/output完整沿用work060。原CPU工作量没有经过下列参考神经网络的实际benchmark映射。R=ResNet18的11,689,512参数，M=MobileNetV3Small的2,542,856参数，H=假设小型MLP的262,144参数；均以FP32四字节计算。仅作为权重存储量参考。[ResNet18](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.resnet18.html) [MobileNet](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.mobilenet_v3_small.html)。',
      '每阶段RAM=运行时+workspace+常驻模型+索引；SSD=镜像+模型文件+索引+缓存。feature/model/decision的运行时RAM分别0.5/0.5/0.25GiB，workspace与镜像具体以配置及下表为准；这些是未实测的预算，不是实测峰值RSS。缓存采用10万条记录，每条=max(256,原输出字节)，上限64KiB；该上限只定义保留的缓存记录，未截断任何物理请求或通信。条目数、留存策略缺少真实业务数据，因此不能宣称已冻结。',
      '只有阶段4配置100万条256维向量的IVFFlat示例索引，4d+8字节/条，约0.961GiB，RAM和SSD各计一份；未假设索引仅占磁盘。[Faiss索引公式](https://github.com/facebookresearch/faiss/wiki/Faiss-indexes)。115～140GiB若全部来自该索引，需约1.20～1.46亿条同维向量；本项目没有相应语料/保留期证据，故不保留该大数来人为增强约束。',
      table(['阶段/服务','功能','CPU CU','输入/输出Mbit','旧RAM/SSD','RAM GiB','SSD GiB','模型参考'],[
       [f"{r['id']}/{next(s for s,c in enumerate(res['chains']) if r['id'] in c)}",r['function'],f(r['original_cpu'],6),f"{f(r['input_mbit'],6)}/{f(r['output_mbit'],6)}",f"{f(r['original_ram'])}/{f(r['original_ssd'])}",f(r['ram'],6),f(r['ssd'],6),r['model_reference'].replace('_parameters','')] for r in res['stages']]),
      table(['阶段','运行时RAM','workspaceRAM','模型RAM/SSD','索引RAM/SSD','镜像SSD','缓存SSD'],[
       [r['id'],r['runtime_ram'],r['workspace_ram'],f(r['model_ram'],6),f(r['index_ram'],6),r['image_ssd'],f(r['cache_ssd'],6)] for r in res['stages']]),
      '所有分项均为GiB，模型/索引RAM与SSD列数值分别占用两类资源，不应互相合并。镜像指解包后保留预算，不是已经拉取验证的容器。RAM和SSD异构性独立，没有共同倍率。',
      '## 3. 整数规划与可行部署',
      '变量x[k,n]∈{0,1}；覆盖sum_n x[k,n]≥r；逐节点sum_k m[k]x[k,n]≤M[n]、sum_k d[k]x[k,n]≤D[n]。诊断r分别为1/2/3；区域诊断将节点集合限于某一区。求解器为SciPy/HiGHS，12秒限时、1%相对gap。物理布局另加连续变量t及sum_n CPU[n]x[k,n]≥t·work[k]，目标min(-t+10^-6 sum x)。它只是部署的CPU覆盖启发式，同一个节点的CPU会被多个阶段共同使用，不能据此宣称真实负载可承载。',
      '至少1/2/3副本只用于静态分析；实际布局没有人为副本配额。两个布局各生成一次，所有需求场景共用。合法二值矩阵、各节点占用、求解状态和gap完整位于`runs/results/EXP113/static.json`。',
      table(['组织','全局1/2/3副本可行','区域可行数/12','布局副本总数','RAM/SSD利用率','RAM单独/SSD单独/共同不适配位置','布局求解状态/gap'],[
       [labels[a],'/'.join(str(static[a][f'global.r{j}']['feasible']) for j in (1,2,3)),sum(v['feasible'] for k,v in static[a].items() if k.startswith('region')),
        sum(static[a]['layout']['copies']),'/'.join(f(v*100,2)+'%' for v in static[a]['restrictions']['global_utilization']),
        '/'.join(str(static[a]['restrictions'][k]) for k in ('ram_only','ssd_only','both')),
        f"{static[a]['layout']['status']}/{f(static[a]['layout']['gap'],5)}"] for a in p['arms']]),
      table(['组织','仅RAM最大化副本的可行值','仅SSD最大化副本的可行值','两约束最大化副本的可行值','布局剩余可加位置','碎片RAM/SSD GiB'],[
       [labels[a],*[-static[a][f'maxcopies.{k}']['objective'] for k in ('ram','ssd','both')],static[a]['restrictions']['additional_pairs_fit'],
       f"{f(static[a]['restrictions']['residual_ram_unusable'])}/{f(static[a]['restrictions']['residual_ssd_unusable'])}"] for a in p['arms']]),
      '“不适配位置”指一个副本单独放入空节点；不能用该计数推断多副本不竞争。本候选集多副本主要受到RAM限制，SSD不能独立约束当前业务。碎片量指本布局中已无法再放入任一尚未部署单元的节点剩余容量，并非所有布局的最小碎片。限时可行解不等于严格最优；各求解器界与gap应随证书查看。',
      '![资源占用](../../runs/results/EXP113/figures/resource_usage.png)',
      '## 4. 真实物理执行与统计边界',
      f"实际{budget['attempted_gs']}次尝试、{budget['completed_gs']}个完整GS，tail共{budget['tail_seconds']}秒，事件{budget['events']:,}，物理执行墙钟{f(budget['wall_seconds'])}秒。训练更新0。正常计划736GS，上限900。完整请求账本保留本地`runs/results/EXP113/ledgers/`，逐条文件哈希在compact及completion_audit中。",
      '上述墙钟仅为各物理轨迹执行及落盘之和，不包括资源溯源、零GS求解、代码实现与报告归档；工程活动未从首次接手统一埋点，不将该数值冒充本轮总工时。',
      '分阶段和聚合使用原HeuristicScheduler，其依据当前CPU工作、队列数量和固定路由负载作确定性选择。没有训练权重、未来请求或在线候选筛选。每个物理步24秒代表2小时需求检查；独立回合之间重置，单回合内部不重置队列。短测计划偏移只选取已登记用户计划片段，不宣称拥有此前真实积压；完整168步增长回合从3500持续到4500以检查该局限。',
      '每个请求按原始到达窗口归属，截止为窗口末+8秒。截止删失与回合结束前真实完成可同时存在。惩罚均值=sum惩罚/到达数，真实均值=sum真实完成/完成数。P99同时保留真实完成和惩罚口径。severe是原Reward≤-20的环境步，不是额外SLA阈值。各场景完整请求ID、用户ID、到达时间、服务、接入节点哈希一致。',
      table(['场景/组织','GS','请求/完成','完成/惩罚ms','完成/惩罚P99ms','删失/严重槽/残留','原Reward总和','initial/holding/total'],[
       [z['name'],z['case']['h'],f"{z['summary']['arrivals']}/{z['summary']['completed']}",
        f"{f(z['summary']['completed_e2e']*1000)}/{f(z['summary']['penalized_e2e']*1000)}",
        f"{f(z['summary']['p99_completed']*1000)}/{f(z['summary']['p99_penalized']*1000)}",
        f"{z['summary']['censor']}/{z['summary']['severe']}/{z['summary']['terminal']}",f(z['summary']['reward_sum']),
        '/'.join(f(z['summary'][k],5) for k in ('initial','holding','total'))] for z in outputs]),
      '本轮均为静态布局，BOOT=1、后续布局变化=0、后续switch=0；这不是T学会KEEP或降低部署频率的证据。费用为原资源占用比例代理，系数不变，但RAM/SSD容量分母与占用已改变，不能直接将其与EXP112费用当成同一物理货币比较。',
      table(['场景/组织','无线/有线/计算ms','入口/内部传输Mbit·hops','窗口末CPU峰值CU','窗口末链路峰值Mbit','终点CPU/链路'],[
        [z['name'],'/'.join(f(z['summary']['components_mean'][k]*1000) for k in ('wireless','wired','compute')),
         f"{f(z['summary']['entry_wire_mbit_hops'])}/{f(z['summary']['internal_wire_mbit_hops'])}",f(z['summary']['cpu_peak_work']),f(z['summary']['link_peak_work']),
         f"{f(z['summary']['cpu_end_work'])}/{f(z['summary']['link_end_work'])}"] for z in outputs]),
      '时间分项由真实事件trace计算：无线入口从arrival到first_ready；每阶段ready到compute为有线排队/传输；compute到finish为CPU排队/执行。三项逐请求守恒；没有把失败惩罚分摊成真实计算时间。聚合内部传输工作严格为零，但总E2E差同时受到布局、调度、计算粒度和共享资源竞争影响，不能把总差全部归因为消除通信。',
      '完整增长场景的分阶段/聚合CPU时间分别为285.36/350.76ms，有线时间为31.60/48.52ms，无线均为31.33ms。聚合消除了16,886.26 Mbit·hops内部传输，却没有降低总有线等待：两种布局和入口路径不同。这一结果不支持“只要聚合就一定更快”。两者全网平均CPU利用率约15.8%/16.0%，最热节点约80.7%/64.0%；平均有线利用率约0.58%/0.82%，最热线路约2.62%/8.09%。没有全网CPU或有线持续超载证据，局部CPU排队与完整服务调度粒度仍明显影响时延。',
      '![时间分解](../../runs/results/EXP113/figures/delay_components.png)',
      '## 5. 全部原始轨迹']
    # Stage metadata is persisted by prepare; fail loudly if a producer omits it.
    for case in p['cases']:
        doc.extend([f"### {names.get(case['id'],case['id'])}",f"![原始曲线](../../runs/results/EXP113/figures/raw_{case['id']}.png)"])
    doc+=['## 6. 400ms证据、限制与冻结决定',
      '正常场景按预登记350–450ms区间检查；这是确定性物理可达性参考，不能冒充训练后最优策略或理论下界。人口与请求率不曾为获得400ms而调整。所有场景原始数值完整保留，不能用烟测代替完整增长回合。',
      '分阶段稳定短测342.08ms、完整增长348.29ms略低于候选区间下界；增长末段375.79ms、区域波动352.77ms在区间内，下降末段328.84ms。该证据支持约400ms量级可实现，低于350ms不意味着资源不可承载，也不应为贴合400ms而人为放慢环境。全12条轨迹没有截止截尾、严重槽或终局残留，完成率均100%；这仅限已登记的有限场景，不能外推任意负载。',
      table(['分阶段场景','完成E2E ms','350–450ms区间','CPU平均利用率/最热节点','链路平均利用率/最热线路'],[
       [z['case']['id'],f(z['summary']['completed_e2e']*1000),350<=z['summary']['completed_e2e']*1000<=450,
        f"{f(np.mean([r['utilization'] for r in z['telemetry']['cpu']])*100,2)}%/{f(max(r['utilization'] for r in z['telemetry']['cpu'])*100,2)}%",
        f"{f(np.mean([r['utilization'] for r in z['telemetry']['wired']])*100,2)}%/{f(max(r['utilization'] for r in z['telemetry']['wired'])*100,2)}%"] for z in outputs if z['arm']=='multi']),
      '需要校准的具体对象不是请求率或奖励：①真实应用模型/镜像/索引语料及保留策略尚未落实，runtime/workspace和缓存记录数只是显式假设；②节点后台业务预留尚无实测；③原CU工作与参考设备CPU未建立benchmark映射；④SSD容量在当前候选业务规模中不构成独立限制，不能声称已经验证强SSD约束下的优势。缺乏业务依据时不得抬高阶段SSD来制造困难。',
      '如果有局部积压，先查看逐节点CPU利用率、窗口末工作及布局分布；低全网利用率不能排除局部集中。这里的启发式结果不能唯一归因于资源瓶颈，也不能证明学习策略无法达到目标。聚合方案可能消除内部通信而仍变慢，须结合上表CPU分项理解，不将任何组织预设为胜方。',
      '**当前不冻结为论文最终资源环境，不启动匹配从零训练。** 下一步应取得业务清单、实际容器峰值RSS/解包磁盘大小、索引条目规模及设备吞吐映射后再确认容量候选；保留本轮作为可复算的设计与物理可达性证据。不是再搜索有利负载或重新设计RL。',
      '## 7. 工程记录、复现和归档',
      '零GS求解接口曾发现时间限制参数名错误及NumPy节点ID不能直接JSON序列化，均在物理执行之前修复，修订登记保留；没有为这些错误消耗物理步。所有历史源文件依赖哈希保持一致。物理中断不会自动重跑，保留尝试记录，须先登记恢复原因；本入口只支持复用完整且通过哈希验证的轨迹，不承诺任意队列状态无损恢复。',
      '本机一键核验已有结果并重建报告（没有train入口）：\n```powershell\nC:\\tool\\python\\python.exe scripts/exp113_run.py --phase run\nC:\\tool\\python\\python.exe scripts/exp113_run.py --phase report\n```\n首次执行顺序曾为prepare、static、smoke、run、report。已完成后不要再次执行static：限时MILP可能产生不同的可行解；复现应复用已封存的static.json矩阵。',
      '已完成轨迹由run核验后跳过。报告重建不执行物理。另一机器从GitHub取得轻量档案后，可先用`C:\\tool\\python\\python.exe scripts/exp113_restore_plans.py`从固定随机键重建并核验计划；完整账本未随Git发布，缺失时报告会明确失败，不能冒称已经复算原始请求。重新物理复现必须使用单独账本并另行登记预算，不能覆盖本轮完成记录。代码/配置/协议/资源表/矩阵证书/轻量逐GS曲线/本报告上传GitHub；完整请求账本、用户计划不上传、不制作ZIP。提交与推送凭据在本目录`ARCHIVE.md`及结果目录`backup_receipt.json`。',
      f'报告生成时间：{now()}。计算量使用最后完成账本快照，没有预先写成完成。']
    if (ROOT/'backup_receipt.json').exists():
        receipt=read(ROOT/'backup_receipt.json')
        doc.append(f"首次完整代码与证据归档提交：`{receipt['evidence_commit']}`；已推送分支`{receipt['branch']}`。后续归档回执提交不改变物理结果。")
    (DOC/'AI_RESEARCH_REVIEW.md').write_text('\n\n'.join(doc)+'\n',encoding='utf8')
    write(ROOT/'report_receipt.json',dict(time=now(),complete=complete,report_sha=sha(DOC/'AI_RESEARCH_REVIEW.md'),
       figures={x.name:sha(x) for x in figdir.glob('*.png')},new_physical_gs=0))
    print(json.dumps(dict(complete=complete,conclusion='需要校准',gs=budget['completed_gs']),ensure_ascii=False))

if __name__=='__main__':report()
