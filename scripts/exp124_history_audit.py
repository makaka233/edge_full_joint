"""EXP124 zero-GS read-only EXP123 failure localization and model verification."""
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone,timedelta
import gzip,hashlib,json
from pathlib import Path
import numpy as np

SRC=Path('runs/results/EXP123');ROOT=Path('runs/results/EXP124');DOC=Path('research/EXP124')
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def write(p,x):
    p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for x in iter(lambda:f.read(4*1024*1024),b''):h.update(x)
    return h.hexdigest()
def matrix(h):return np.unpackbits(np.frombuffer(bytes.fromhex(h),dtype=np.uint8)).reshape(28,32).astype(bool)
def first_growth(values):
    return next((i+1 for i in range(1,len(values)-2) if all(values[j]>values[j-1]+1e-9 for j in range(i,i+3))),None)
def first_persistent(values,threshold,windows=5):
    return next((i+1 for i in range(len(values)-windows+1) if all(v>=threshold for v in values[i:i+windows])),None)

def audit():
    tables=read('runs/results/EXP114/resource_tables.json')
    capacity=np.array([r['original_cpu'] for r in tables['nodes']])
    result=dict(at=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'),physical_GS=0,new_gradients=0,
        criteria=dict(first_increase='first of 3 consecutive increases in total end-of-window CPU CU; descriptive and may identify harmless fluctuation',
            first_persistent='first of 5 consecutive windows whose max-node queued CPU work/capacity is at least24 seconds',
            first_severe='first scored originalReward<=-20',
            timing='row p CPU is at24p before terminal tail; Reward cohort p becomes known at original24p+8; action p is at24(p-1)',
            scope='criteria fixed for this read-only audit; not preregistered before EXP123'),runs=[],models=[],inputs={})
    cases={}
    for seed in (20310111,20310112):
        for arm in ('J0','J1'):
            name=f'eval.test.{arm}.{seed}.gs256';path=SRC/'jobs'/name/'summary.json';z=read(path);cases[(arm,seed)]=z
            rows=z['rows'];cpu=np.array([[q['work_pending'] for q in r['cpu']] for r in rows]);wired=np.array([sum(q['work_pending'] for q in r['wired']) for r in rows])
            total=cpu.sum(1);drain=(cpu/capacity).max(1);severe=next((r['period'] for r in rows if r['reward_raw']<=-20),None)
            persistent=first_persistent(drain,24.);anchor=severe or persistent or int(total.argmax()+1)
            bottleneck=int(cpu[max(0,anchor-1):min(len(rows),anchor+5)].sum(0).argmax())
            detail=[]
            selected=set(range(max(1,anchor-5),min(168,anchor+8)+1))
            if seed==20310111:selected |= set(range(66,80))|set(range(124,131))
            for r in rows:
                if r['period'] not in selected:continue
                mat=matrix(r['active_matrix']);old=matrix(r['old_matrix']);candidate=matrix(r['D_candidate_matrix'])
                detail.append(dict(period=r['period'],action=r['action'],Q_KEEP=r['q_macro'][0],Q_REDEPLOY=r['q_macro'][1],
                    Q_gap=r['q_macro'][1]-r['q_macro'][0],Reward=r['reward_raw'],E2E_penalty=r['e2e_penalized'],censored=r['censored'],
                    copies=int(mat.sum()),RAM_SSD_GiB=r['ram_ssd_used'],holding=r['holding_cost'],switch=r['switch_cost'],
                    CPU_total=float(cpu[r['period']-1].sum()),CPU_node=int(cpu[r['period']-1].argmax()),CPU_max=float(cpu[r['period']-1].max()),
                    CPU_on_focus_node=float(cpu[r['period']-1,bottleneck]),wire_total=float(wired[r['period']-1]),
                    inflight=r['backlog_out'],hot_region=r['hot_region'],hot_service=r['hot_service'],demand_rate=r['demand_rate'],
                    changed_bits=r['changed_bits'],added=np.argwhere(mat&~old).tolist(),removed=np.argwhere(old&~mat).tolist(),
                    focus_node=bottleneck,focus_node_stages=np.flatnonzero(mat[:,bottleneck]).tolist(),
                    copies_by_stage=mat.sum(1).tolist(),old_matrix=r['old_matrix'],active_matrix=r['active_matrix'],candidate_matrix=r['D_candidate_matrix'],
                    candidate_vs_active_hamming=int(np.count_nonzero(candidate!=mat))))
            # Actual globally ordered stage decisions; request.index is within its service chain.
            service={q[0]:int(q[3]) for q in z['request_trace']};counts=defaultdict(Counter);node_counts=defaultdict(Counter);probe20=defaultdict(Counter)
            stage_source=SRC/'stage_decisions'/f'{name}.jsonl.gz'
            with gzip.open(stage_source,'rt',encoding='utf8') as stream:
                for line in stream:
                    d=json.loads(line);p=min(168,int(float(d['time'])//24)+1)
                    stage=int(tables['chains'][service[d['request']]][d['stage']])
                    node_counts[p][int(d['action'])]+=1
                    if d['action']==bottleneck:counts[p][stage]+=1
                    if d['action']==20:probe20[p][stage]+=1
            for d in detail:
                p=d['period'];d['focus_node_stage_dispatch_counts']={str(k):v for k,v in sorted(counts[p].items())}
                d['all_node_dispatch_counts']={str(k):v for k,v in sorted(node_counts[p].items())}
                d['node20_stage_dispatch_counts']={str(k):v for k,v in sorted(probe20[p].items())}
                d['node20_CPU']=float(cpu[p-1,20])
            before=Counter();after=Counter()
            for p in range(max(1,anchor-5),anchor):before.update(counts[p])
            for p in range(anchor,min(169,anchor+5)):after.update(counts[p])
            kept=[];begin=None
            for r in rows+[dict(period=169,action='END')]:
                if r['action']=='KEEP':
                    if begin is None:begin=r['period']
                elif begin is not None:
                    kept.append(dict(first=begin,last=r['period']-1,length=r['period']-begin));begin=None
            rr=dict(job=name,seed=seed,arm=arm,metrics=z['metrics'],request_identity=z['request_identity'],
                first_three_growth=first_growth(total),first_persistent_cpu_24s=persistent,first_severe_reward=severe,
                first_censored=next((r['period'] for r in rows if r['censored']),None),
                focus_period=anchor,focus_node=bottleneck,max_CPU_period=int(total.argmax()+1),max_CPU_total=float(total.max()),
                max_CPU_drain_seconds=float(drain.max()),max_wire_total=float(wired.max()),KEEP_runs=kept,
                focus_dispatch=dict(before_periods=[max(1,anchor-5),anchor-1],after_periods=[anchor,min(168,anchor+4)],before=dict(before),after=dict(after)),
                detail=detail,series=[dict(period=r['period'],reward=r['reward_raw'],CPU_total=float(total[i]),CPU_max=float(cpu[i].max()),
                    CPU_node=int(cpu[i].argmax()),CPU_drain_seconds=float(drain[i]),wire_total=float(wired[i]),
                    action=r['action'],Q_gap=r['q_macro'][1]-r['q_macro'][0],censored=r['censored'],copies=sum(r['active_replicas'])) for i,r in enumerate(rows)])
            result['runs'].append(rr);result['inputs'][str(path)]=sha(path);result['inputs'][str(stage_source)]=sha(stage_source)
    for seed in (20310111,20310112):
        assert cases['J0',seed]['request_trace']==cases['J1',seed]['request_trace']
    result['paired_layout_comparison']={str(seed):[
        dict(period=a['period'],same_active_matrix=a['active_matrix']==b['active_matrix'],
             same_T_command=a['action']==b['action'])
        for a,b in zip(cases['J0',seed]['rows'],cases['J1',seed]['rows'])] for seed in (20310111,20310112)}
    manifest=read(SRC/'artifact_manifest.json')['files']
    def modelcheck(item):
        name,known=item;path=SRC/name;actual=sha(path)
        assert actual==known['sha256'] and path.stat().st_size==known['bytes'],name
        return dict(path=str(path),bytes=known['bytes'],sha256=actual,matched_manifest=True)
    modelitems=[(n,v) for n,v in manifest.items() if n.startswith('models/') and n.endswith('.pt')]
    with ThreadPoolExecutor(max_workers=4) as pool:result['models']=list(pool.map(modelcheck,modelitems))
    result['model_manifest']=dict(path=str(SRC/'artifact_manifest.json'),sha256=sha(SRC/'artifact_manifest.json'),checked=len(modelitems))
    result['limitations']=['Window-boundary CPU work is not a continuous-time maximum.',
        'The original scored P99 is a penalty-deadline metric; actual eventual-completion P99 is separately retained.',
        'These trajectories show temporal association and actual executed decisions. They do not identify individual causal effects without same-state forks.',
        'No full physical snapshot at every EXP123 evaluation decision exists; graph summaries cannot recreate all jobs and event callback state.',
        'S stage-choice counts identify work routing, not marginal optimality of alternative nodes. No P3 supervision is used.']
    write(ROOT/'history_audit.json',result)
    report(result)
    print(json.dumps(dict(physical_GS=0,models_verified=len(result['models']),cases=[{k:r[k] for k in ('job','first_three_growth','first_persistent_cpu_24s','first_severe_reward','focus_node')} for r in result['runs']])))
    return result

def report(z):
    lines=['# EXP124：EXP123失稳零GS定位','',f"历史模型校验通过：{len(z['models'])}份本轮EXP123 checkpoint，逐文件匹配原artifact_manifest。新增物理GS=0，梯度=0。",'',
        '## 指标与时间口径','',
        '轻微连续增长定义为总CPU剩余工作连续3期增加；持续超窗口积压定义为最大节点剩余工作/容量至少24秒且连续5期成立。严重Reward定义为原Reward≤−20。前者可能只是正常波动，不能称失稳。规则用于本次事后只读定位，不冒充EXP123事前门槛。',
        '动作发生在期初，CPU/链路统计在24秒窗口末；本期原Reward按窗口末+8秒deadline结算，通常下一普通窗口才获知。指标横轴是被评分到达cohort的GS，不是奖励获知时刻。', '',
        '|种子|组|首次3次增长|首次持续≥24秒CPU积压|首次Reward≤−20|重点节点|完成E2E秒|惩罚E2E秒|截尾|',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in z['runs']:
        m=r['metrics'];lines.append(f"|{r['seed']}|{r['arm']}|{r['first_three_growth']}|{r['first_persistent_cpu_24s']}|{r['first_severe_reward']}|{r['focus_node']}|{m['task_e2e']:.6f}|{m['task_penalized']:.6f}|{m['censored']}|")
    lines+=['','## 已执行源码核验','',
        '|执行位置|已核验事实|尚未识别的因果问题|','|---|---|---|',
        '|edge_d/placement.py:48–64 StructuredPlacementPolicy|8个全局量与28×3阶段量串接；没有逐阶段—节点输出|不能仅凭维度认定性能失败|',
        '|scripts/exp123_train.py:196–216 prepare|采样旧Gaussian latent并调用原decode_placement；评价均值解码|采样/均值布局差对本次崩溃的贡献未知|',
        '|edge_joint/joint_value.py:160 GraphValue.q_values|同一候选编码同时进入两动作Q头，KEEP结构上依赖候选|具体哪些KEEP拒绝错误尚无反事实|',
        '|scripts/exp123_train.py:326–360 update_macro|D实际log probability乘n步回报−候选无关V；Q只拟合已选动作|非零梯度不代表值排序准确|',
        '|edge_d/_engine/edge_rl/physics.py:354–356,399–405,421–423|原局部路径在同请求下一阶段ready时结算阶段耗时经验|不同请求的共享竞争外部性不是该局部信用的直接目标|',
        '|scripts/exp123_train.py:248–323 physical_step|三模块已在连续物理轨迹中收集更新；物理连续不等于优化目标一致|不能把工程闭环当成已经学到协作|',
        '', '复现：项目根目录执行`python -B -m scripts.exp124_history_audit`。只读取EXP123/EXP114，输出仅写EXP124。','',
        '## 逐种子事实','']
    for r in z['runs']:
        lines +=[f"### {r['job']}",'',f"峰值CPU总剩余工作{r['max_CPU_total']:.6f}CU，出现在GS{r['max_CPU_period']}；最大单节点排空代理{r['max_CPU_drain_seconds']:.6f}秒。最长KEEP命令段：{max(r['KEEP_runs'],key=lambda x:x['length']) if r['KEEP_runs'] else '无'}。",'',
            '|GS|动作|Q差(R−K)|原Reward|截尾|副本|CPU总CU|重点节点CU|链路总Mbit|矩阵改变位|',
            '|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for d in r['detail']:
            lines.append(f"|{d['period']}|{d['action']}|{d['Q_gap']:.6f}|{d['Reward']:.6f}|{d['censored']}|{d['copies']}|{d['CPU_total']:.6f}|{d['CPU_on_focus_node']:.6f}|{d['wire_total']:.6f}|{d['changed_bits']}|")
        lines+=['', '逐期完整矩阵、RAM/SSD占用、增加/删除位置、阶段副本数、重点节点实际S阶段调度频次和全部节点分布见`runs/results/EXP124/history_audit.json`对应detail。','']
        f=r['focus_dispatch']
        lines += [f"重点节点{r['focus_node']}实际阶段调度次数：GS{f['before_periods']}为{f['before']}；GS{f['after_periods']}为{f['after']}。均为实际ready时的节点选择次数，不能直接解释为CPU工作量或反事实效益。",'']
    lines += ['## Seed20310111同请求流、同评分周期对照','',
        '|组|GS|节点20 CPU CU|节点20实际阶段调度次数|RAM/SSD占用|', '|---|---:|---:|---|---|']
    for r in z['runs']:
        if r['seed']!=20310111:continue
        for d in r['detail']:
            if 69<=d['period']<=74:lines.append(f"|{r['arm']}|{d['period']}|{d['node20_CPU']:.6f}|{d['node20_stage_dispatch_counts']}|{d['RAM_SSD_GiB']}|")
    lines += ['','两条路径请求身份完全一致。GS69和GS71当期完整矩阵逐位相同，但从GS1开始历史布局已经不同，GS70矩阵也不同；同当期矩阵不等于同决策前物理状态。GS71的节点20阶段18/11/22调度分别为J0的93/32/32和J1的35/2/4，指向实际CPU工作路由的显著分化，但不能单独归因于S参数、当前部署或历史积压。此处是配对轨迹事实，不是同状态反事实。','']
    lines+=['## 因果边界与对新算法的意义','',
        'Seed20310111/J0的大范围延迟与同一CPU节点工作持续积累相伴，早于长KEEP段出现。不能把整个失稳简单写成T拒绝候选触发；在REDEPLOY期间已经开始恶化。长KEEP随后延续了该布局，但未执行候选的有限期真实收益未知，不能宣布任何一次拒绝都是错误。',
        '布局变化、需求演化、已有队列和S路由共同参与后继演化；没有同状态分叉就不能把多个连续决策的条件后果拆成各模块独立贡献。J1没有截尾仅证明同流下最终表现不同，不证明共享编码器本身是唯一原因。',
        'Seed20310112没有严重负峰/截尾；仍报告正常压力峰值和调度分布，不能将Seed11的触发机制强加到另一种子。',
        '旧92维Actor、固定规则decoder、候选相关KEEP头、同请求S后继是已核验的结构事实。它们各自贡献多少时延仍未识别；新架构必须分别验收动作可控性、KEEP结构不变性与全局事件信用守恒。','',
        '缺失证据：EXP123评价没有在每一个开口永久保存完整物理事件图；已保留的行统计、请求账本和逐阶段行为不能唯一还原候选接纳后的反事实。因此本审计不新增物理实验，也不妨碍已有明确源码依据的新D/T/S实现。']
    DOC.mkdir(parents=True,exist_ok=True);(DOC/'HISTORY_AUDIT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')

if __name__=='__main__':audit()
