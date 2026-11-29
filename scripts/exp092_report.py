"""Read-only EXP092 evidence/report assembly. No simulator, torch or optimizer imports."""
from pathlib import Path
import json,time,hashlib
from datetime import datetime,timezone,timedelta
from collections import defaultdict

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'runs/results/EXP092';OLD=ROOT/'runs/results/EXP091'
def read(p):return json.loads(p.read_text(encoding='utf8'))
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

def report():
    b=read(OUT/'task_budget.json');reg=read(OUT/'registration.json');contract=read(OLD/'research_contract.json')
    groups=defaultdict(lambda:dict(worlds=0,gs=0,events=0,window_wall=0.,physical=0.,world_wall=0.));timeline=[]
    for path in sorted((OLD/'worlds').glob('*.json')):
        w=read(path);g=groups[w['case']['part']];g['worlds']+=1;g['world_wall']+=w['seconds']
        for r in w['rows']:
            g['gs']+=1;g['events']+=r['events'];g['window_wall']+=r['wall_seconds'];g['physical']+=r['profile']['physical_seconds']
            if path.stem=='shared_collect.20261117.05.shared':
                timeline.append(dict(period=r['period'],action=r['action'],events=r['events'],s_decisions=r['s_decisions'],window_wall=r['wall_seconds'],profile=r['profile'],layout_sha256=hashlib.sha256(r['active_matrix'].encode()).hexdigest(),trace=r['trace_sha256']))
    for g in groups.values():g.update(window_ms_per_event=1000*g['window_wall']/g['events'],physical_ms_per_event=1000*g['physical']/g['events'],world_seconds_per_gs=g['world_wall']/g['gs'])
    pairs=[]
    for a in (0,1):
        p=read(OLD/f'pairs/shared_collect.20261117.05.shared.p85.{a}.json');r=p['row']
        pairs.append(dict(action=a,opening=p['opening'],events=r['events'],s_decisions=r['s_decisions'],window_wall=r['wall_seconds'],profile=r['profile'],trace=r['trace_sha256']))
    write(OUT/'historical_timing.json',dict(phases=dict(groups),shared05_timeline=timeline,p85_pairs=pairs,denominator='main-window row.events, excluding tails and extra branches'))
    before={k.replace('\\','/'):v for k,v in read(OUT/'preservation_before.json').items()}
    after={p.relative_to(ROOT).as_posix():[p.stat().st_size,p.stat().st_mtime_ns] for p in OLD.rglob('*') if p.is_file()}
    changed=[k for k in set(before)|set(after) if before.get(k)!=after.get(k)]
    protected={k:sha(ROOT/k)==v['sha256'] for k,v in reg['files'].items() if k.startswith(('runs/results/EXP091/','runs/results/EXP081/'))}
    deps={n.split('::')[0] for n in contract['dependencies']}|{'scripts/exp092_runtime_audit.py','scripts/exp092_report.py','scripts/exp091_resume.py','scripts/exp027_cases.py'}
    write(OUT/'execution_dependencies.json',{n:dict(size=(ROOT/n).stat().st_size,sha256=sha(ROOT/n)) for n in sorted(deps)})
    trials=[]
    for t in b['trials']:
        p=OUT/f'trial{t["number"]}/result.json'
        if p.exists():trials.append(dict(**t,result=read(p)))
    rows=[r for t in trials for r in t['result']['rows']]
    comparison=read(OUT/'comparison.json') if (OUT/'comparison.json').exists() else {}
    if 'analysis_completed_epoch' not in b:
        b['analysis_completed_epoch']=time.time();write(OUT/'task_budget.json',b)
    now=b['analysis_completed_epoch'];bj=lambda x:datetime.fromtimestamp(x,timezone(timedelta(hours=8))).isoformat(timespec='seconds')
    a=dict(status='bounded_audit_complete_root_cause_unresolved',at_beijing=bj(now),task_elapsed_seconds=now-b['started_epoch'],
        child_seconds=sum(t['charged_seconds'] for t in b['trials']),trials=len(b['trials']),attempted_gs=sum(t.get('attempted_gs',t['charged_gs']) for t in b['trials']),completed_gs=sum(t.get('completed_gs',0) for t in b['trials']),timeouts=sum(t['status']=='timeout' for t in b['trials']),
        events=sum(r['events'] for r in rows),s_decisions=sum(r['s_decisions'] for r in rows),tail_seconds=0,gradients=dict(D=0,S=0,T=0),
        old_files=len(before),old_metadata_changed=changed,protected_sha256_checks=protected,semantic_hashes_equal=comparison.get('semantic_hashes_equal'),production_fix=False,
        original_stop=read(OLD/'STOPPED_BY_USER.json'),confirmation_opened=False,execution_adapter_sha256=read(OUT/'input_identity.json')['adapter_sha256'],final_runner_sha256=sha(ROOT/'scripts/exp092_runtime_audit.py'))
    write(OUT/'completion_audit.json',a)
    proposal=dict(status='design_only_NOT_EXECUTED',pair=20261113,start='B.P, 2048 updates, lambda=1',
        control='Reuse development.20261113.00 explicitly as controller/development data, not independent validation',
        stages=[dict(name='verify assets and current frozen evaluation; propose one lambda change',gs=0,updates=0,minutes=[3,8]),dict(name='one finite closed training world',gs=168,updates=160,minutes=[20,35]),dict(name='one frozen post-update comparison',gs=168,updates=0,minutes=[18,35]),dict(name='report/backup',gs=0,updates=0,minutes=[4,10])],
        total_gs=336,tail_seconds=16,updates=160,new_factual=167,update_remainder=7,new_paired_gs=0,estimate_minutes=[45,88],hard_total_minutes=90,hard_world_minutes=35,stop_new_work_minute=80,
        reuse=['shared Replay/scales after identity checks','B.P/I/A.P and 2h/24h/KEEP/p13 frozen results'],
        limitation='One pair, reused controller case; lambda plus extra training jointly change policy. Not isolated lambda causality, convergence or independent generalization.',
        basis='Old closed world 24.56min; development 19.57min, not fastest short EXP092 speed; timeout can leave cycle incomplete')
    write(OUT/'next_learning_budget_proposal.json',proposal)
    lines=['# EXP092：有界耗时诊断完成，历史慢速根因尚未确定','',
        '1. **未复现历史约十倍慢速。** 从现存GS120完整状态，在独立进程内作原状态、fork和重复原设置三次短复现均快速。不存在GS85前完整快照，没有从头补跑85槽；不能称精确复现原异常。',
        '2. **没有定位可证实根因，没有实施生产性能修复。** GC占step墙钟不足0.04%，fork没有使随后推进变慢。没有证据支持关闭GC、修改线程设置或事件引擎。已实现有硬停止的诊断监督，属于安全设施。',
        f'3. 本报告生成时总墙钟 **{a["task_elapsed_seconds"]/60:.2f}分钟**；诊断子进程累计 **{a["child_seconds"]:.3f}秒**；尝试/完成 **{a["attempted_gs"]}/{a["completed_gs"]}GS**，超时 **{a["timeouts"]}**。D/S/T更新均0。最终备份收尾时间见backup_receipt.json。',
        f'4. EXP091的{a["old_files"]}个文件大小/mtime逐项不变：{not changed}；关键快照、停止标记、合同及两成熟模型SHA256不变：{all(protected.values())}。原停止状态与8808次执行/8800次可恢复更新均保留。',
        '5. **不适合按原速度承诺恢复大规模EXP091。** 可另行授权带外层硬停止的小规模学习验证；历史长时慢速仍未解释。本次快跑不能保证下一次长跑不再变慢。',
        '6. 下一轮只建议一个配对的一次控制闭环：复用当前冻结评价→一次lambda调整→1条168GS真实训练→1条168GS冻结比较。新增336GS、160次更新，估计45–88分钟，总硬限90分钟。**本轮未执行。**','',
        '## 身份、边界与已完成工作','',
        '基准1323c6c0fee295f8230ce72f38355377d052d536；新分支exp092-runtime-audit。沿用单一checkout；未修改或清理用户原有未跟踪工作。',
        f'开始：{b["started_beijing"]}；停止新增：{bj(b["stop_new_work_epoch"])}；绝对截止：{bj(b["deadline_epoch"])}。本轮不要求用满预算。',
        '输入：runs/results/EXP091/states/closed_train.20261113.01.B.pkl，保存至p120、下一动作p121；预先登记两槽KEEP动作，相同冻结D/S、需求/请求/调度流与候选。固定动作仅用于同状态计时，不修改在线策略。普通24s窗口、无tail、无清队列。',
        '已完成：旧日志计时口径核对、真实快照恢复、串行硬预算监督、三次物理短复现、全状态一致性检查、资产保护核验、下一轮预算设计、单文件报告。未做：新模型训练、lambda校准、confirmation、生产性能改动、历史GS85精确重演。',
        'EXP091阶段性成果仍按原报告：12条共享、四臂各2048次预训练、3条完整闭环及第4条中断；lambda从未校准、仍为1。唯一开发case的B.P虽然优于2h，但相对初始化E2E +0.7432%、总费 +3.3857%，也不及24h/KEEP；不能据此宣布约束学习成功或失败。',
        '运行前登记registration.json和PROTOCOL.md；完整执行依赖追加execution_dependencies.json。实际执行脚本留存executed_adapter.py；最终入口只追加只读报告汇总，分别记录hash。','',
        '## 历史异常：窗口与纯物理计时分开','',
        '|GS|动作|事件|S决策|窗口墙钟s|纯事件循环s|窗口ms/事件|物理ms/事件|','|---|---|---:|---:|---:|---:|---:|---:|']
    for r in timeline:
        if r['period'] in (84,85,124,125):lines.append(f'|{r["period"]}|{r["action"]}|{r["events"]}|{r["s_decisions"]}|{r["window_wall"]:.6f}|{r["profile"]["physical_seconds"]:.6f}|{1000*r["window_wall"]/r["events"]:.6f}|{1000*r["profile"]["physical_seconds"]/r["events"]:.6f}|')
    lines+=['','四槽布局相同、T尚未预训练。事件量变化不足以解释每事件耗时的数量级差异。旧profile是perf_counter墙钟，不是CPU计时；没有当时的CPU/GC记录，无法事后判明计算增长或调度等待。',
        '|p85分支|事件/S决策|纯事件循环s|S推理s|特征s|KKT s|','|---|---|---:|---:|---:|---:|']
    for r in pairs:lines.append(f'|{r["action"]}|{r["events"]}/{r["s_decisions"]}|{r["profile"]["physical_seconds"]:.6f}|{r["profile"]["s_inference_seconds"]:.6f}|{r["profile"]["feature_seconds"]:.6f}|{r["profile"]["kkt_seconds"]:.6f}|')
    lines+=['','S、特征、KKT同时变慢；S耗时占比只是位置，不是根因。两臂动作不同，因此也不是同动作严格计时对照。主入口及恢复入口都有torch.set_num_threads(1)，不能归因于恢复遗漏线程设置。',
        '|旧阶段|完整世界/GS|窗口ms/事件|纯物理ms/事件|整世界墙钟s/GS|','|---|---|---:|---:|---:|']
    for k,v in groups.items():lines.append(f'|{k}|{v["worlds"]}/{v["gs"]}|{v["window_ms_per_event"]:.6f}|{v["physical_ms_per_event"]:.6f}|{v["world_seconds_per_gs"]:.4f}|')
    lines+=['','前两列以主窗口row.events作分母，排除tail和额外分支；原停止报告用整世界events作分母，小差异源于口径，原数值不改写。整世界计时包含fork/优化/状态保存等外层工作，不能当纯物理吞吐。S/特征/KKT为物理循环内的分项，不能再与physical相加。',
        '源码定位：adaptive_training.py的period_tick→rows.append为窗口计时；physics.py的ready/observation记录S和特征；exp091_run.py的world/branch_pair在外层记录fork、推进和更新；主/恢复线程配置分别见exp091_run.py与exp091_resume.py。','',
        '## 同状态实测','',
        '|试验|设置|子进程全寿命s|导入/初始化s|加载/核验s|fork/核验s|2GS step墙钟s|2GS CPU s|step GC秒|','|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for t in trials:
        r=t['result'];rr=r['rows'];lines.append(f'|{t["number"]}|{"fork" if r["spec"]["fork"] else "原状态"}|{t["charged_seconds"]:.4f}|{r["initialization_seconds"]:.4f}|{r["load"]["wall"]:.4f}|{r["copy_seconds"]:.4f}|{sum(x["wall"] for x in rr):.6f}|{sum(x["cpu"] for x in rr):.6f}|{sum(z["wall"] for x in rr for z in x["gc"]):.7f}|')
    lines+=['',f'合计{a["events"]}个事件、{a["s_decisions"]}次S决策，144秒微观推进、0尾部；同一两槽重复三次，不是六个独立状态。完整状态指纹一致：{a["semantic_hashes_equal"]}。逐槽S/特征/KKT、GC回调、请求流和状态hash见trial*/result.json；保存计时见events.jsonl。',
        'CPU时间接近墙钟，本次未观察到大量等待。Windows CPU计时粒度会使短时比值略大于1；不能据此反推历史慢速也是计算主导。',
        'torch intra-op=1、interop配置=16；不是实际活跃线程数。psutil未安装，本轮不新增依赖，因此实际OS线程数/RSS缺失。GC enabled=True、阈值700/10/10，未改默认行为。',
        '全请求/事件堆/资源账目/RNG/布局/外置ctx终态指纹精确匹配，冻结模型张量前后相同。未独立保存逐次S动作序列，不夸大为逐动作独立核验。未作生产修复，因此没有未经验证的提速结论。',
        '父进程在go闸门前将子进程加入Windows kill-on-close Job，单调时钟180秒硬限，只终止本任务进程树；串行、文件锁、先预扣预算。没有发生超时，真实超时终止分支未实测。异常退出保守保留预扣，重启不会重置预算或自动重复已有试验。','',
        '## 可支持的判断与剩余假设','',
        '- 历史慢速发生在T预训练之前，不能归咎于T梯度；慢速已经出现在普通窗口内部，不能仅以快照写盘解释。',
        '- 当前p120状态本身可快速推进；一次fork约1.44秒，未使随后两个窗口变慢。不能外推多次fork及长期对象生命周期。',
        '- 本次GC占比极小，关闭GC的预登记条件未满足，因此没有执行该控制，也未用第四次额度搜索别的修复。',
        '- 历史进程的长期对象存活、内存压力、GC、处理器频率/温度、宿主调度争用均未排除。单次机器快照不足以证明任一根因。',
        '- 恢复到新进程可能消除了历史进程条件；缺失GS85完整状态和历史CPU数据，目前无法区分。','',
        '## 下一轮最小方案：仅设计，未执行','',
        '|EXP091原组成|完整轨迹|GS|作用|','|---|---:|---:|---|',
        '|共享|12|2016|Replay采集，支持预训练更新|',
        '|闭环|32|5376|真实交互和T更新|',
        '|校准|36|6048|4条2h参照+16条B控制器评价+16条A对照，均无梯度/入池|',
        '|开发|24|4032|4检查点与强基线；初始可精确复用2条|',
        '|确认|12|2016|条件独立验收，尚未开启|',
        '','完整轨迹7392/19488GS（37.93%）直接供给学习数据；校准31.03%、开发20.69%、确认10.34%。另336分支GS也供给Replay。大部分完整轨迹预算并非梯度训练本身，校准不能称独立评价。',
        '建议仅Seed13 B.P（2048更新、lambda=1）执行一次完整控制闭环。身份核验后复用共享Replay、sealed scales以及已完成的development.20261113.00上B.P评价，将该已见世界明确用作下一轮控制器/开发case；不再称独立验证，不回写EXP091旧合同。',
        '选P是因为已有对应完整冻结评价与同流基线，能省一次整世界；不是按成绩挑最佳checkpoint。它不等于最新闭环中断模型，不声称继续EXP091原进度。若必须使用最新中断模型，则缓存评价不匹配，需另登记额外168GS；不暗中塞进本最小预算。',
        '从已有惩罚时延分子和2h参照提出一次lambda变化，随后1条完整168GS真实训练，再在同控制case冻结比较。保留I、A.P、固定2h/24h/KEEP/p13的已有强参照。无需重采共享、重新预训练、A重复校准或密集检查点，也不打开confirmation。',
        '167条新事实转移、每8条8更新，得到160次更新，余数7保存；冻结评价0更新。新增336GS、16秒tail、0分支。它只能检验一次控制闭环的方向：lambda变化与额外训练共同作用，不能单独归因于lambda，更不能宣称收敛或泛化。',
        '|阶段|新增GS/更新|预计墙钟|硬上限|','|---|---|---|---|',
        '|身份/缓存核验及一次lambda提案|0/0|3–8分钟|不新增控制世界|',
        '|1条闭环训练|168/160|20–35分钟|子进程35分钟|',
        '|1条冻结比较|168/0|18–35分钟|子进程35分钟|',
        '|报告备份|0/0|4–10分钟|总90分钟；80分钟停止新增|',
        '','总估计45–88分钟，依据EXP091闭环平均24.56分钟/世界、开发平均19.57分钟/世界及慢速余量，不用本轮0.7秒/GS外推。任何阶段触限即保留未完成状态，不自动补跑、不增加额度；长时异常尚未解释，因此即便此小方案也可能触限。若可用预算不足90分钟，不能承诺完成。多配对多场景独立确认留待后续正式验收。','',
        '## 文件、复现与备份','',
        '```powershell','python scripts/exp092_runtime_audit.py','python scripts/exp092_runtime_audit.py --report-only','```','',
        '现有台账存在时一键入口不会新增物理，只重算报告；不调用EXP091 register/train/all。结果位于runs/results/EXP092：task_budget.json、registration.json、input_identity.json、historical_timing.json、trial*/spec/result/events、comparison.json、preservation_before.json、execution_dependencies.json、completion_audit.json、next_learning_budget_proposal.json。',
        '旧大快照、账本和模型原位保留；执行版与报告扩展版源码分开记hash。Git提交/推送和最终总耗时见backup_receipt.json；不上传模型、不ZIP、不合并默认分支。','',
        '**本轮有界诊断完成，根因尚未确定；没有恢复EXP091、应用lambda、打开confirmation或开始下一轮实验。**','']
    receipt=OUT/'backup_receipt.json'
    if receipt.exists():
        backup=read(receipt)
        lines+=['## 备份回执','',f'源码/证据提交：{backup["artifact_commit"]}；远程分支：exp092-runtime-audit。',
                f'远程核对：{backup["remote_verified"]}；含首次推送的实际总墙钟：{backup["elapsed_through_initial_push_seconds"]/60:.2f}分钟。',
                '本回执随后随最终文档提交归档；没有启动额外物理或训练。','']
    (ROOT/'research/EXP092/AI_RESEARCH_REVIEW.md').write_text('\n'.join(lines),encoding='utf8')
    print('EXP092 report complete; zero additional physics/gradients; historical cause unresolved.')

if __name__=='__main__':report()
