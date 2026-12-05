"""EXP114 deterministic reporting. No physics, model selection or training."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scripts.exp114_run import ROOT,DOC,CONFIG,BASE,read,write,sha,fp,now,verify

def f(x,n=3):return '无完成/不适用' if x is None else f'{x:.{n}f}'
def table(h,rows):return '\n'.join(['|'+'|'.join(h)+'|','|'+'|'.join(['---']*len(h))+'|']+['|'+'|'.join(map(str,r))+'|' for r in rows])
def formula(s):
    text=' × '.join(f'{k}={v:g}' for k,v in s['factors'].items())
    if 'additional_factors' in s:text+=' + '+' × '.join(f'{k}={v:g}' for k,v in s['additional_factors'].items())
    return text

def report(preflight=False):
    p=verify();DOC.mkdir(exist_ok=True);cfg=read(CONFIG);tab=read(ROOT/'resource_tables.json')
    static=read(ROOT/'static.json');competition=read(ROOT/'resource_competition.json');b=read(ROOT/'budget.json')
    if preflight:
        text='# EXP114零GS报告接口核验\n\n资源表32节点/28阶段，部署矩阵28×32和10×32均合法。'+table(['组织','布局副本数','新增位置RAM/SSD/共同限制'],[
            [a,sum(static[a]['layout']['copies']),'/'.join(str(competition[a][k]) for k in ('ram_only','ssd_only','both'))] for a in ('multi','mono')])
        (DOC/'PREFLIGHT_REPORT.md').write_text(text+'\n\n未执行物理评价，不宣称冻结或学习成功。\n',encoding='utf8')
        write(ROOT/'preflight_report_receipt.json',dict(time=now(),sha256=sha(DOC/'PREFLIGHT_REPORT.md'),new_gs=0))
        return
    outputs=[read(ROOT/f"compact/{c['id']}.{a}.json") for c in p['cases'] for a in p['arms'] if (ROOT/f"compact/{c['id']}.{a}.json").exists()]
    audit=[]
    for z in outputs:
        s=z['summary'];ledger=read(ROOT/z['ledger_file'])
        assert z['protocol']==fp(p) and z['matrix_sha']==competition[z['arm']]['layout_hash']
        assert sha(ROOT/z['ledger_file'])==z['ledger_sha']
        assert z['trace_hash']==read(BASE/f"compact/{z['name']}.json")['trace_hash']
        assert s['arrivals']==len(ledger) and len(z['rows'])==z['case']['h']
        true=[r['finish']-r['arrival'] for r in ledger if r['finish'] is not None]
        assert np.isclose(sum(true),s['completed_sum']) and np.isclose(sum(r['penalized_delay'] for r in ledger),s['penalized_sum'])
        assert all(np.isfinite(r['reward_raw']) for r in z['rows']) and s['parameter_updates']==0
        assert np.isclose(sum(r['reward_raw'] for r in z['rows']),s['reward_sum'])
        audit.append(dict(name=z['name'],ledger_sha=z['ledger_sha'],requests=len(ledger),passed=True))
    complete=len(outputs)==12 and b['completed_gs']==736 and b['attempted_gs']<=900 and b['tail_seconds']==96
    reliable=bool(outputs) and all(z['summary']['censor']==z['summary']['severe']==z['summary']['terminal']==0 for z in outputs)
    reference=next((z for z in outputs if z['name']=='stable.multi'),None)
    plausible=reference is not None and reference['summary']['completed_e2e']<=.45
    feasible=all(static[a]['global.r1']['feasible'] for a in ('multi','mono'))
    decision='可以冻结' if complete and reliable and plausible and feasible else '需要进一步校准'
    if not feasible:decision='不可采用'
    write(ROOT/'completion_audit.json',dict(time=now(),complete=complete,decision=decision,budget=b,gradients=0,
       request_audit=audit,paired_and_exp113_flow_identical=True,physical_identity_verified=True,
       freeze_scope='Declared capacity-model benchmark, not measured application/hardware performance'))
    write(ROOT/'environment_identity.json',dict(status=decision,environment_config_sha=sha(CONFIG),tables_sha=sha(ROOT/'resource_tables.json'),
        physics_source_hashes={k:v for k,v in p['dependencies'].items() if k.startswith('edge_d/') or k.startswith('edge_joint/')},
        interface='edge_d.resource_catalog.adapt(env,tables,plan,offset,organization)',
        organizations=dict(multi_units=28,mono_units=10,D_outputs=[92,38],S_inputs=[24,19],T_inputs=74),
        no_training_authorized=True,old_weights_compatible=False))
    figdir=ROOT/'figures';figdir.mkdir(exist_ok=True)
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','DejaVu Sans'],'axes.unicode_minus':False,'font.size':9})
    labels={'multi':'分阶段','mono':'完整聚合'};colors={'multi':'#2365aa','mono':'#da6530'}
    names={'smoke':'稳定烟测','stable':'3500人稳定','grow':'增长末段','decline':'下降末段','regional':'区域波动','grow_full':'完整增长168步'}
    for case in p['cases']:
        zs=[z for z in outputs if z['case']['id']==case['id']]
        if not zs:continue
        fig,axs=plt.subplots(3,2,figsize=(12,9),layout='constrained')
        for z in zs:
            rows=z['rows'];x=[r['step'] for r in rows];col=colors[z['arm']];lab=labels[z['arm']]
            values=[[r['reward_raw'] for r in rows],[(r['true_e2e'] or np.nan)*1000 for r in rows],
                    [r['p99']*1000 for r in rows],[r['cpu_work'] for r in rows],[r['link_work'] for r in rows]]
            for ax,v in zip(axs.flat,values):ax.plot(x,v,'.-',lw=.7,ms=2,color=col,label=lab)
            axs[0,1].plot(x,[r['e2e_penalized']*1000 for r in rows],':',color=col,label=lab+'惩罚')
        rows=zs[0]['rows'];x=[r['step'] for r in rows];ax=axs[2,1]
        ax.plot(x,[r['lifecycle']['active_users'] for r in rows],color='black',label='活跃用户')
        alt=ax.twinx();alt.plot(x,[r['requests']/24 for r in rows],color='green',label='实际请求/秒');alt.set_ylabel('请求/秒');alt.legend(loc='lower right',fontsize=7)
        for ax,t in zip(axs.flat,['原始Reward','完成/惩罚E2E（ms）','惩罚P99（ms）','CPU窗口末剩余工作（CU）','有线窗口末剩余工作（Mbit）','用户与真实请求']):
            ax.set_title(t);ax.set_xlabel('本回合GS');ax.grid(alpha=.2);ax.legend(fontsize=7)
        fig.suptitle(f"EXP114 {names[case['id']]}：确定性基准，无学习更新\n每GS为24秒代表性物理窗口／2小时宏观周期；不平滑、不删点、不跨回合连线")
        fig.savefig(figdir/f"raw_{case['id']}.png",dpi=150);plt.close(fig)
    fig,axs=plt.subplots(2,2,figsize=(12,7),layout='constrained')
    caps=np.asarray([[n['available_ram'],n['available_ssd']] for n in tab['nodes']])
    for j,a in enumerate(p['arms']):
        use=np.asarray(static[a]['layout']['usage'])
        for k in range(2):
            axs[k,j].bar(range(32),use[:,k],label='布局占用');axs[k,j].plot(range(32),caps[:,k],'k.-',label='可部署容量')
            axs[k,j].set_title(labels[a]+(' RAM' if k==0 else ' SSD'));axs[k,j].set_ylabel('GiB');axs[k,j].set_xlabel('节点ID');axs[k,j].legend()
    fig.suptitle('EXP114静态资源占用：不代表CPU实时承载率');fig.savefig(figdir/'resources.png',dpi=150);plt.close(fig)
    def link(k):return f"[{k}]({cfg['sources'][k]})"
    d=['# EXP114：RAM/SSD最终校准与仿真环境冻结审阅',
       f"**结论：{decision}。** 执行完成：{complete}。本轮实际{b['completed_gs']}GS，梯度更新0。冻结范围是明确业务规模假设下、SSD仅作为容量与费用的可复现仿真基准；不把参考设备配置或应用预算称为实际测量，也不声称两种方案已完成学习对比。",
       '## 1. EXP113复核与本轮改动',
       f"基准`{p['base_commit']}`，独立分支`exp114-resource-freeze`。EXP113物理736GS和负面结论保留；其统一10万条缓存、以所有阶段输出推算留存、无业务解释的SSD预留是本轮明确修订对象。EXP112模型和物理引擎不改动。",
       '保留32节点/52无向链路、10服务/28阶段、work060 CPU工作及全部通信负载、动态用户2500～4500、固定最短路、Finish-PF/KKT、即时部署、原Reward和费用系数。聚合服务将每条链CPU/RAM/SSD分别求和，每请求一次计算，不做模型共享或容器层去重以优惠某一臂。',
       '采用单一候选配置，一次登记后未根据性能修改资源或需求。所有外生随机键、用户计划与EXP113一致；本轮是资源条件对照，不称新的独立需求泛化。',
       '## 2. 设备容量与节点可部署预算',
       '官方NUC12资料提供8/16GB内存与500GBSSD预装配置，并允许最高64GB内存；32/64GiB是可配置等级，非所有组合的出厂保证。'+link('nuc')+' '+link('nuc_memory')+'。R350设备等级及SSD250/500/1000GB容量沿用已核规格，参考容量不代表CU/s与具体SKU实测性能一一对应。'+link('dell')+' '+link('ssd'),
       '设备按各区域原CPU能力升序固定分配角色，不按算法结果选设备。RAM沿用EXP113各角色OS与业务分配预算，未统一缩放；它们是隔离给服务的配置预算，不冒称实测RSS。SSD重新拆为物理容量、已有占用、管理预留及可部署量。GB×10^9/2^30=GiB；RAM标称二进制容量按GiB计。',
       'SSD可部署量 = 物理GiB − OS与软件20GiB − 已有容器数×0.75GiB镜像 − 每容器100MB日志 − 背景业务存量 − (物理容量5%维护空间+2份4GiB升级包)。OS/镜像/维护空间是明确的管理假设；日志上限参考Docker local驱动的5×20MB，不假定已压缩节省。'+link('logs')+' '+link('reservations'),
       '背景数据是此前已形成的只读存量快照；不是另外向当前仿真注入视频或监测流，也不重复扣除CPU/带宽。较大视频存量来自明确的路数×码率×保留时间；码率2Mbps及保留期是场景选择而非Axis实测推荐值。Axis资料支持码率与保留期的容量计算方法。'+link('axis'),
       table(['CPU排名','已有容器数','已有业务存量定义','字节公式'],[[i,cfg['node_storage']['old_container_counts_by_cpu_rank'][i],q['name'],formula(q)] for i,q in enumerate(cfg['node_storage']['business_snapshots_by_cpu_rank'])]),
       '### 32节点最终候选表（容量均GiB；CPU为原CU/s）',
       table(['节点','区域/排名','设备容量角色','原CPU','RAM物理/系统/业务/可用','SSD标称GB/物理GiB','OS+镜像+日志占用','背景占用','管理预留','可部署SSD','EXP113可用SSD'],[
         [n['id'],f"{n['region']}/{n['cpu_rank']}",n['role'],f(n['original_cpu']),f"{n['ram_gib']}/{n['system_ram']}/{n['business_ram']}/{n['available_ram']}",
         f"{n['ssd_decimal_gb']}/{f(n['ssd_physical_gib'])}",f(n['ssd_os_occupied']+n['ssd_existing_images']+n['ssd_existing_logs']),f(n['ssd_existing_data']),f(n['ssd_management_reserved']),f(n['available_ssd']),f(n['previous_available_ssd'])] for n in tab['nodes']]),
       '## 3. 28阶段资源与留存计算',
       '节点表中新的ssd_os_occupied、ssd_existing_images、ssd_existing_logs、ssd_existing_data、ssd_management_reserved是本轮SSD分项。为保留来源，JSON继承的system_ssd/business_ssd仍是EXP113旧字段，不参与本轮容量计算；不得将新旧预留重复扣减。',
       '每副本RAM=运行时预算+工作缓冲预算+常驻模型+常驻索引。每副本SSD=解包镜像预算+模型仓库(两版本)+索引快照(两版本)+业务留存+100MB日志。RAM和SSD没有统一倍率。配置列出全部分项以及合理范围，不进行范围扫参。',
       '运行时、workspace和镜像是按业务类别登记的服务分配预算，不是自动推断的真实RSS。视觉/点云有较大工作区，FFT/日志/规则处理用较小预算；解析中间量大小由原消息目录确定，CPU任务队列占用的额外宿主内存仍在原模型之外。采用配置预算建模可冻结仿真身份，但不能保证任意生产软件都能装入此预算。容器内存限制概念参照'+link('memory_allocations')+'，具体MiB值为建模假设。',
       '模型参数量参考ResNet18及MobileNetV3Small存储规模，FP32四字节；跟踪、FFT、规则等不再无依据地放一份MLP。声明MLP预算为65,536或262,144参数；音频/三维模型的ResNet规模仅是容量代理，不声称真的运行图像ResNet或以其CPU耗时替换原work060。'+link('resnet')+' '+link('mobilenet'),
       '### 资源组成（GiB；所有原CPU/input/output完整保存在resource_tables.json）',
       table(['阶段/服务','功能','运行时/缓冲RAM','模型/索引RAM','RAM总计','镜像/模型仓库/索引SSD','留存/日志SSD','SSD总计','EXP113 RAM/SSD'],[
         [f"{r['id']}/{r['service']}",r['function'],f"{f(r['runtime_ram'],4)}/{f(r['workspace_ram'],4)}",f"{f(r['model_ram'],4)}/{f(r['index_ram'],4)}",f(r['ram'],6),
         '/'.join(f(r[k],4) for k in ('image_ssd','model_ssd','index_ssd')),f"{f(r['cache_ssd'],6)}/{f(r['logs_ssd'],6)}",f(r['ssd'],6),f"{f(r['previous_ram'])}/{f(r['previous_ssd'])}"] for r in tab['stages']]),
       '### 每阶段留存语义、独立生成率与计算公式',
       table(['阶段','原CPU工作CU','输入/输出Mbit','参数数目','模型容量依据'],[[r['id'],f(r['original_cpu'],6),f"{f(r['input_mbit'],6)}/{f(r['output_mbit'],6)}",r['model_parameters'],r['model_reference']] for r in tab['stages']]),
       table(['阶段','保存内容与周期','字节数计算','结果GiB','依据/假设'],[[r['id'],r['persistent_spec']['name'],formula(r['persistent_spec']),f(r['cache_ssd'],6),r['persistent_spec']['source']+'；率/留存为建模假设'] for r in tab['stages']]),
       '这里所有率均是独立业务容量假设，与24秒代表性请求窗口计数无关。原始视频/音频/图像在没有留存职责的阶段不写入持久缓存；事件短片只在对应输出阶段保留一次。每个副本预留其声明的完整数据集/留存快照，不根据路由请求多少偷偷缩小数据。部署瞬间数据可用和磁盘IO不进入时延，沿用原即时切换的容量模型；不能用于研究实际迁移或磁盘吞吐。',
       '向量检索：100万条×(256维×4字节+8字节ID)+4096×256×4字节质心+4097×8字节偏移；常驻RAM一份，SSD两份快照。百万级参考Faiss公开benchmark，256维由原业务消息决定，不把SIFT原128维伪称256维；未增加图库图像。'+link('faiss')+' '+link('million_scale'),
       '音频使用16kHz单声道PCM16，字节=秒×16000×2；YAMNet资料支持16kHz输入及1024维嵌入，事件率和保留7天仍属本轮假设。'+link('audio')+'。点云XYZI每点四个float32，4096点=65536字节，另计256字节文件头预算；只保存已下采样帧。'+link('pcd')+'。其余记录用明确的uint32/uint64/float32字段或登记的元数据填充预算。',
       '### 合理范围及边界（仅披露，不扫描）',table(['参数','范围'],[[k,v] for k,v in cfg['assumption_ranges'].items()]),
       '## 4. RAM、SSD与联合MILP',
       '二值x[k,n]；覆盖sum_n x≥r；逐节点sum_k RAM[k]x≤RAM[n]、sum_k SSD[k]x≤SSD[n]。分别启用RAM、SSD、两者。全局/四区域的r=1,2,3仅是分析，不限制实际副本数。物理布局复用EXP113目标max min_k(sum_n CPU[n]x/work[k])，微小副本数项打破平局，12秒/1%gap。共享CPU覆盖不是并发可调度性证明。',
       table(['组织','全局1/2/3可行','四区域1/2/3可行数','仅RAM副本目标可行值','仅SSD可行值','联合可行值','RAM/SSD/联合gap','物理布局副本数'],[
         [labels[a],'/'.join(str(static[a][f'global.r{r}']['feasible']) for r in (1,2,3)),sum(v['feasible'] for k,v in static[a].items() if k.startswith('region')),
         *[-static[a][f'maxcopies.{k}']['objective'] for k in ('ram','ssd','both')],'/'.join(f(static[a][f'maxcopies.{k}']['gap'],5) for k in ('ram','ssd','both')),sum(static[a]['layout']['copies'])] for a in p['arms']]),
       '以上是求解器可行目标值；gap非零不能称严格最大值。完整矩阵、状态、gap及区域证书在static.json。物理布局另存哈希，不能在运行后重新求解并替换。',
       '本配置联合约束与仅RAM约束的副本目标可行值相同（分阶段788、聚合260）；SSD单独允许全部896/320个位置。分阶段788仍有0.508%最优界差，不能称严格最大788。SSD在本容量情形中不是决定性合法性瓶颈，这是允许的资源条件结论。',
       table(['组织','未部署位置','可新增','RAM单独阻止','SSD单独阻止','二者共同阻止','RAM/SSD占用率','RAM/SSD归一化费用基数'],[
         [labels[a],competition[a]['missing_pairs'],competition[a]['fits'],competition[a]['ram_only'],competition[a]['ssd_only'],competition[a]['both'],
         '/'.join(f(v*100,2)+'%' for v in static[a]['restrictions']['global_utilization']),f"{f(competition[a]['normalized_ram'])}/{f(competition[a]['normalized_ssd'])}"] for a in p['arms']]),
       table(['组织/区域','缺席服务单元','新增位置RAM/SSD/共同阻止','已部署每单元副本数'],[
         [f"{labels[a]}/{r['region']}",r['absent_units'],'/'.join(str(r[k]) for k in ('ram_only','ssd_only','both')),r['copies']] for a in p['arms'] for r in competition[a]['region']]),
       '新增位置分析使用实际布局剩余容量，而不是仅判断空节点能否放下一份。SSD硬容量弱与SSD费用为零是两回事：holding按0.08×(RAM归一化基数+SSD基数)，BOOT按0.04×总基数，SSD始终进入费用。不能因SSD未卡住合法性而删掉其费用，也不能扩大数据集制造硬约束。',
       table(['组织','未能新增任何缺席单元的节点残余RAM/SSD GiB'],[[labels[a],'/'.join(f(static[a]['restrictions'][k]) for k in ('residual_ram_unusable','residual_ssd_unusable'))] for a in p['arms']]),
       '上述残余可能来自缺席单元太大，也可能是该节点已经部署全部单元；它不是纯粹的资源碎片量，不能据此称全部SSD无法利用。每个单元在空节点的32个位置均可单副本适配，限制主要来自已有布局的组合竞争。',
       '![资源](../../runs/results/EXP114/figures/resources.png)',
       '## 5. 真实物理结果',
       f"尝试{b['attempted_gs']}GS，完成{b['completed_gs']}GS，12条轨迹正常tail共{b['tail_seconds']}秒，事件{b['events']:,}，物理执行及落盘墙钟{f(b['wall_seconds'])}秒；该时间不含资料溯源、开发和求解，非总工程工时。硬上限900，未追加算法或训练。",
       '3500稳定、增长末段、下降末段、区域变动的短测各48步；烟测8步；完整增长168步。每GS24物理秒代表2小时宏观周期，末尾8秒真实tail。短测为空队列独立初态，不能称有真实历史积压；完整增长回合补充检验持续性。同场景两臂请求ID、用户ID、arrival、service、access完整哈希相同，并与EXP113一致。',
       table(['场景/组织','请求/完成','完成/惩罚E2E ms','完成/惩罚P99 ms','censor/drop/严重槽/终局','原Reward总和','初始/持有/后续切换/总费用'],[
         [z['name'],f"{z['summary']['arrivals']}/{z['summary']['completed']}",'/'.join(f(z['summary'][k]*1000) for k in ('completed_e2e','penalized_e2e')),
          '/'.join(f(z['summary'][k]*1000) for k in ('p99_completed','p99_penalized')),'/'.join(str(z['summary'][k]) for k in ('censor','drop','severe','terminal')),f(z['summary']['reward_sum']),
          '/'.join(f(z['summary'][k],5) for k in ('initial','holding','switch','total'))] for z in outputs]),
       '完成和惩罚均值按真实请求分子分母计算，不能平均每GS均值。截止仍是到达窗口末+8秒，晚完成保留真实时间且不删除历史删失。severe定义为原Reward≤−20。全部逐点曲线无平滑、无删点、无跨回合连线。',
       table(['场景/组织','无线/有线/CPU时间ms','内部传输Mbit·hops','窗口末CPU/链路峰值','CPU均值/最热利用率','有线均值/最热利用率'],[
         [z['name'],'/'.join(f(z['summary']['components_mean'][k]*1000) for k in ('wireless','wired','compute')),f(z['summary']['internal_wire_mbit_hops']),f"{f(z['summary']['cpu_peak_work'])}/{f(z['summary']['link_peak_work'])}",
          '/'.join(f(v*100,2)+'%' for v in (np.mean([r['utilization'] for r in z['telemetry']['cpu']]),max(r['utilization'] for r in z['telemetry']['cpu']))),
          '/'.join(f(v*100,2)+'%' for v in (np.mean([r['utilization'] for r in z['telemetry']['wired']]),max(r['utilization'] for r in z['telemetry']['wired'])))] for z in outputs]),
       '该部署固定、调度采用原HeuristicScheduler，不是训练策略。每轨迹BOOT1次，后续实际变化和switch均0；不能据此宣布T学会保持。聚合内部通信为0，但入口布局路径、调度及CPU作业粒度也改变，总E2E差不能全归因于内部通信。最终输出返回终端未进入原引擎E2E，两臂保持同边界。',
       '## 6. 原始轨迹']
    for case in p['cases']:d+=[f"### {names[case['id']]}",f"![{case['id']}](../../runs/results/EXP114/figures/raw_{case['id']}.png)"]
    d+=['## 7. 冻结依据与未验证主张',
       f"**本轮判定：{decision}。** 两组织覆盖可行：{feasible}；所有有限物理轨迹无截止删失/严重槽/终局残留：{reliable}；稳定分阶段平均E2E不高于450ms：{plausible}。低于350ms的数值照实保留，不调整CPU、请求率或完成时间。",
       '容量模型可以以公开格式/设备等级与明确规模假设冻结，不要求SSD一定主导合法性。冻结不表示资源预算已经等同生产RSS或真实磁盘占用；真实业务若改变模型、采样/保留期或迁移规则，应另立环境身份，而非沿用本次比较结论。本轮没有证明RL收敛、真实设备400ms、SSD IO时延或任意高负载可靠性。',
       '## 8. 后续匹配训练接口与证据边界',
       '环境身份在environment_identity.json：容量配置/表/物理源文件SHA256。适配入口edge_d.resource_catalog.adapt，组织multi/mono分别28/10原子单元。D共享结构输出92/38维，原合法解码不变；S观测24/19维，聚合去除下一阶段专属字段；T仍74维，仅按实际K切分并使用同一统计池化。K=28前48维与原EXP085数值核对，D/S/T随机前向、合法解码及状态保存恢复已在零GS通过。',
       '这只是环境与观测接口核验，尚未接通或执行两组织的正式匹配长训。旧exp112_run.py含28阶段硬编码，不能把它不加适配地直接启动为聚合训练。后续应使用本环境身份、同外生计划、相同训练预算和独立last评价，分别新初始化模型；旧模型不加载为新训练起点。此次没有自动启动训练。',
       '## 9. 复现、预算与归档',
       '项目根目录首次执行：\n```powershell\nC:\\tool\\python\\python.exe scripts/exp114_run.py --phase prepare\nC:\\tool\\python\\python.exe scripts/exp114_run.py --phase static\nC:\\tool\\python\\python.exe scripts/exp114_run.py --phase preflight\nC:\\tool\\python\\python.exe scripts/exp114_run.py --phase smoke\nC:\\tool\\python\\python.exe scripts/exp114_run.py --phase run\nC:\\tool\\python\\python.exe scripts/exp114_run.py --phase report\n```'.replace('\\\\','\\'),
       'run只复用完整且通过模型/协议/矩阵/请求哈希的结果，不自动重跑中断前缀；static存在时复用封存矩阵，避免限时MILP重算产生不同布局。报告重建0GS。完整账本和计划保留本地，GitHub只发源码、配置、轻量聚合指标、图、协议及报告，无模型、无ZIP。',
       '本机完整账本位于runs/results/EXP114/ledgers/，逐文件SHA256记录在对应compact/*.json及completion_audit.json；计划位于plans/，哈希在protocol.json。preflight复算还依赖本机EXP113的smoke.multi完整账本；只有GitHub轻量文件的接手者需取得该本地输入，不能把缺失输入当作通过核验。',
       '零GS开发记录：曾修正新配置stages/persistent_data字段与解析器命名不一致，发生在物理启动前，未消耗物理步；最终预检以实际配置运行通过。',f'最终报告生成：{now()}。']
    if (ROOT/'backup_receipt.json').exists():d.append('归档固定提交：`'+read(ROOT/'backup_receipt.json')['evidence_commit']+'`；分支`exp114-resource-freeze`。')
    (DOC/'AI_RESEARCH_REVIEW.md').write_text('\n\n'.join(d)+'\n',encoding='utf8')
    write(ROOT/'report_receipt.json',dict(time=now(),complete=complete,decision=decision,report_sha=sha(DOC/'AI_RESEARCH_REVIEW.md'),
        figures={x.name:sha(x) for x in figdir.glob('*.png')},new_gs=0))
    print(json.dumps(dict(complete=complete,decision=decision,gs=b['completed_gs']),ensure_ascii=False))

if __name__=='__main__':report()
