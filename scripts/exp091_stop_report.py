"""Read existing EXP091 artifacts after user stop. NO rollouts or optimization."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.dont_write_bytecode=True
import collections
from datetime import datetime
import hashlib
import json
import subprocess
import cloudpickle
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scripts import exp091_run as run

R=Path('runs/results/EXP091'); OUT=R/'stop_analysis'; OUT.mkdir(exist_ok=True)
def read(p):return json.loads(p.read_text(encoding='utf8'))
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf8')
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def pct(a,b):return 100*(a/b-1)

def main():
    stop=read(R/'STOPPED_BY_USER.json');assert stop['status']=='stopped_by_user'
    contract=read(R/'research_contract.json');assert run.dependencies()==contract['dependencies']
    models={}
    for s in run.SEEDS:
        m=contract['models'][str(s)];models[str(s)]=dict(file_sha256=sha(Path(m['path'])),tensors=run.physics.frozen_hashes(run.physics.frozen(s)))
        assert models[str(s)]['file_sha256']==m['sha256'] and models[str(s)]['tensors']==m['tensors']
    worlds={p.stem:read(p) for p in sorted((R/'worlds').glob('*.json'))}
    partial_path=R/'states/closed_train.20261113.01.B.pkl'
    with partial_path.open('rb') as f:partial=cloudpickle.load(f)
    assert partial['contract']==run.fp(contract)
    agents={};state_counts={}
    for s in run.SEEDS:
        bundle=torch.load(R/f'seed{s}/resume_latest.pt',weights_only=True,map_location='cpu')
        state_counts[str(s)]=dict(closed_completed=bundle['closed_completed'],blocks_applied=bundle['blocks_applied'])
        for arm,a in bundle['agents'].items():
            if s==20261113 and arm=='B':a=partial['agent']
            agents[f'{s}/{arm}']=a
    counts={k:dict(updates=a['meta']['updates'],decisions=a['meta']['decisions'],replay=len(a['replay']),
        regular_syncs=a['meta']['regular_syncs'],lambda_value=a['meta']['lam'],lambda_version=a['meta']['lambda_version'],
        online_sha256=run.wd(a['online']),target_sha256=run.wd(a['target'])) for k,a in agents.items()}
    physical=read(R/'physical_budget.json');gradient=read(R/'gradient_budget.json')
    profile=collections.defaultdict(collections.Counter)
    for name,v in worlds.items():
        g=profile[v['case']['part']];g['worlds']+=1;g['gs']+=168;g['wall_seconds']+=v['seconds'];g['events']+=v['events']
        for row in v['rows']:
            for k in ('physical_seconds','s_inference_seconds','feature_seconds','kkt_seconds'):g[k]+=row['profile'].get(k,0)
    prof={k:dict(v,wall_seconds_per_gs=v['wall_seconds']/v['gs'],physical_ms_per_event=1000*v['physical_seconds']/v['events']) for k,v in profile.items()}
    shared={}
    for s in run.SEEDS:
        rr=read(R/f'seed{s}/shared_replay.json');assert len(rr['transitions'])==1074
        shared[str(s)]={}
        for source in ('factual','branch'):
            rows=[t for t in rr['transitions'] if t['source']==source]
            shared[str(s)][source]=dict(count=len(rows),max_age=max(t['age'] for t in rows),
                ge_hours={str(h):sum(t['age']>=h for t in rows) for h in (24,48,72,240)})
    ev={label:read(R/f'evaluation/development.20261113.00.{label}.json') for label in ('I','P')}
    metrics=dict(ev['I']['baselines'])
    metrics.update({'I(A=B)':ev['I']['arms']['A']['metrics'],'A.P':ev['P']['arms']['A']['metrics'],'B.P':ev['P']['arms']['B']['metrics']})
    comparisons={k:dict(metrics=m,**run.evaluate_metrics(m,metrics['2h'])) for k,m in metrics.items()}
    closed={n:v['metrics'] for n,v in worlds.items() if v['case']['part']=='closed_train'}
    a=worlds['closed_train.20261113.00.A'];b=worlds['closed_train.20261113.00.B']
    assert [r['trace_sha256'] for r in a['rows']]==[r['trace_sha256'] for r in b['rows']]
    paired=dict(reward_B_minus_A=b['metrics']['reward']-a['metrics']['reward'],
        e2e_B_minus_A=b['metrics']['task_e2e']-a['metrics']['task_e2e'],total_B_minus_A=b['metrics']['total']-a['metrics']['total'])
    all_metrics=[v['metrics'] for v in worlds.values()]
    reliability={k:sum(m[k] for m in all_metrics) for k in ('severe','censored','dropped','terminal')}
    launch=read(R/'resume_launch.20261129_133152.json');old_launch=read(R/'launch.json')
    old_stop=read(R/'recovery_20261129/before.status.json')['at']
    hours=lambda a,b:(datetime.fromisoformat(b)-datetime.fromisoformat(a)).total_seconds()/3600
    wall=dict(first_session_hours=hours(old_launch['started_beijing'],old_stop),
        resumed_session_hours=hours(launch['started_beijing'],stop['stopped_at']))
    audit=dict(status='stopped_by_user_incomplete',stop=stop,models_frozen_verified=models,worlds_complete=len(worlds),
        cases_complete=len({v['case']['id'] for v in worlds.values()}),world_counts={k:v['worlds'] for k,v in prof.items()},
        physical={k:v for k,v in physical.items() if k!='runs'},gradient=gradient,saved_agent_counts=counts,
        saved_logical_updates=sum(x['updates'] for x in counts.values()),controller=state_counts,
        partial=dict(world='closed_train.20261113.01.B',saved_through_period=partial['next_period']-1,
            physical_completed_period=max(physical['runs']['closed_train.20261113.01.B']['completed']),
            saved_rows=len(partial['rows']),snapshot_sha256=sha(partial_path),
            raw_rows_not_finite_world_rescored=True,terminal_not_available=True),
        reliability_completed_worlds=reliability,confirmation_opened=False,lambda_calibration_completed=False,
        wall=wall,profile=prof,shared_coverage=shared,development=comparisons,closed_worlds=closed,closed_case0_difference=paired,
        new_physical_gs_for_report=0,new_optimizer_steps_for_report=0)
    write(OUT/'stopped_summary.json',audit)
    # Persist incomplete raw prefix separately; do not manufacture finite-tail metrics.
    write(OUT/'partial_snapshot_rows.json',dict(warning='Unfinished world, no final cohort rescoring or finite tail; NOT comparable full-world metrics',
          next_period=partial['next_period'],rows=[run.physics.small_row(x) for x in partial['rows']]))
    # Only finalized complete-world raw curves are compared.
    figdir=R/'figures';figdir.mkdir(exist_ok=True)
    fig,axes=plt.subplots(3,1,figsize=(12,10),sharex=True)
    for name,v in worlds.items():
        if v['case']['part']!='development':continue
        for ax,key in zip(axes,('reward_raw','e2e_completed','p99')):
            ax.plot([r['period'] for r in v['rows']],[r[key] for r in v['rows']],label=v['label'],lw=.8)
            ax.set_ylabel(key)
    axes[0].legend(ncol=4);axes[-1].set_xlabel('GS; one development world; raw, unsmoothed');fig.tight_layout();fig.savefig(figdir/'stop_development_raw.png',dpi=130);plt.close(fig)
    fig,axes=plt.subplots(3,1,figsize=(12,9),sharex=True)
    for name,v in worlds.items():
        if v['case']['part']!='closed_train':continue
        for ax,key in zip(axes,('reward_raw','e2e_completed','p99')):
            ax.plot([r['period'] for r in v['rows']],[r[key] for r in v['rows']],label=name,lw=.8);ax.set_ylabel(key)
    axes[0].legend(fontsize=7);axes[-1].set_xlabel('GS within each separate completed training world');fig.tight_layout();fig.savefig(figdir/'stop_closed_raw.png',dpi=130);plt.close(fig)
    fig,axes=plt.subplots(2,1,figsize=(12,7),sharex=True)
    for name,a in agents.items():
        logs=a['meta']['logs']
        axes[0].plot([x['update'] for x in logs],[x['loss'] for x in logs],label=name,lw=.6)
        axes[1].plot([x['update'] for x in logs],[x['delta_q'] for x in logs],label=name,lw=.6)
    axes[0].set_ylabel('Huber loss');axes[1].set_ylabel('mean q(R)-q(K)');axes[0].legend();axes[1].set_xlabel('Saved optimizer update; not physical GS');fig.tight_layout();fig.savefig(figdir/'stop_saved_updates_raw.png',dpi=130);plt.close(fig)
    p=metrics['B.P'];i=metrics['I(A=B)'];fixed=metrics['2h']
    lines=['# EXP091 综合报告：用户因墙钟预算停止，实验未完成','',
      '北京时间2026-11-29 17:38:46已终止PID32112。没有继续训练、物理评价或confirmation；本报告仅分析现存数据。原协议不改判，未完成工作不记作算法失败。',
      '', '## 结论',
      'T确实完成了共享数据预训练并进入真实闭环；但没有证据证明B比初始化或强简单策略更好。仅Seed13一个开发世界完成I/P测量，不能代替两个配对的F结果或新确认评价。',
      f'B.P相对固定2h：任务平均E2E {pct(p["task_e2e"],fixed["task_e2e"]):+.4f}%，总费 {pct(p["total"],fixed["total"]):+.4f}%，实际变化167→23。该单世界符合1%开发基本口径。',
      f'但B.P相对随机初始化：E2E {pct(p["task_e2e"],i["task_e2e"]):+.4f}%，总费 {pct(p["total"],i["total"]):+.4f}%；相对固定24h也更慢且更贵。持续KEEP在该世界同时更快、更便宜。不能用“优于2h”掩盖学习后退化或强基线优势。',
      'B.P有3个完整≥24h保持段、最长42h，但完整段中位数12h、均值14.174h；有日尺度片段，不是稳定形成按天保持。A.P中位数也是12h。初始化已出现288h保持，因而长保持本身不能归功于学习。',
      'lambda尚未发生任何校准或更新，仍为1；不能声称任务时延约束控制器有效、无效、收敛或发生振荡。confirmation未开不是最终测试失败，而是两配对F前置结果尚不存在。',
      '', '## 已完成与未完成',
      '|项目|实际|原登记|','|---|---|---|',
      '|共享轨迹|12/12，含144分支GS|12|',
      '|共享预训练|四臂均2048更新，共8192|8192|',
      '|闭环完整轨迹|3条；第4条中断|32条|',
      '|开发评价|Seed13 I/P；7条物理轨迹，I的B为精确别名|两配对I/P/M/F及基线|',
      '|校准|0轮|每配对4轮，前3轮应用lambda|',
      '|confirmation|未生成请求、未运行|仅满足条件后开启|',
      f'|物理尝试/完成|{physical["attempted_gs"]}/{physical["completed_gs"]} GS；tail={physical["tail_seconds"]}秒|无确认上限17808，有确认19824|',
      f'|正式更新计数|{gradient["formal_attempts"]}；当前可恢复状态合计{audit["saved_logical_updates"]}|13536|',
      '|额外恢复/工程优化|30次恢复、7次丢弃副本工程更新|恢复另计，工程上限8|',
      '|D/S更新|0，文件和张量哈希核对不变|0|',
      f'完成22条物理世界轨迹，但仅{audit["cases_complete"]}个不同外生case；同一开发case的多策略不是独立场景。',
      '', '## 唯一已完成开发世界：Seed20261113 / development.00',
      '所有策略同71484个到达请求。以下完成均值与惩罚均值相同；截尾/drop/有限尾部后残留/严重槽均为0。总费是归一化资源代理，不是能耗或货币。',
      '|策略|原Reward均值|完成/惩罚E2E(s)|P95/P99(s)|holding|初始|后续switch|总费|变化/R/KEEP|',
      '|---|---:|---:|---|---:|---:|---:|---:|---|']
    for name,m in metrics.items():
        lines.append(f'|{name}|{m["reward"]:.8f}|{m["task_e2e"]:.9f}|{m["p95"]:.6f}/{m["p99"]:.6f}|{m["holding"]:.6f}|{m["initial"]:.6f}|{m["switch"]:.6f}|{m["total"]:.6f}|{m["changes"]}/{m["redeploy"]}/{m["keep"]}|')
    lines+=['','|策略|相对2h E2E%|总费%|0/0.5/1/2%时延可靠性可行|旧含P99完整1%|基本目标|', '|---|---:|---:|---|---|---|']
    for name,x in comparisons.items():lines.append(f'|{name}|{x["e2e_percent"]:+.5f}|{x["total_percent"]:+.5f}|{list(x["epsilon"].values())}|{x["historical_full_1pct"]}|{x["basic"]}|')
    lines+=['','1%为工程开发容忍度，不是统计非劣证明；2h自身不满足“严格减少变化/切换”故basic=False。p13的P99差异在旧门槛中单列，不混写两套验收。',
       '', '|策略|完整保持段/中位/最长(h)|≥24/48/72h完整段|末段右删失(h)|CPU/链路峰值|', '|---|---|---|---:|---|']
    for name,m in metrics.items():
        h=m['holding_intervals'];lines.append(f'|{name}|{h["complete_count"]}/{h["median"]}/{h["maximum"]}|{h["ge24"]}/{h["ge48"]}/{h["ge72"]}|{h["right_censored_hours"]}|{m["cpu_peak"]:.4f}/{m["link_peak"]:.4f}|')
    lines+=['','KEEP的336h是右删失，不是已完成周期。B.P长段发生在早中段，并非只靠临近终点保持；但只此一个开发世界，不能证明持续在线有效。',
      '', '## 已完成闭环轨迹与可靠性',
      '|世界/臂|Reward|完成E2E(s)|P99(s)|总费|变化|严重/截尾/drop/terminal|', '|---|---:|---:|---:|---:|---:|---|']
    for name,m in closed.items():lines.append(f'|{name}|{m["reward"]:.8f}|{m["task_e2e"]:.9f}|{m["p99"]:.6f}|{m["total"]:.6f}|{m["changes"]}|{m["severe"]}/{m["censored"]}/{m["dropped"]}/{m["terminal"]}|')
    lines += [f'同外生closed_train.13.00的B−A：Reward {paired["reward_B_minus_A"]:+.8f}，E2E {paired["e2e_B_minus_A"]:+.9f}s，总费 {paired["total_B_minus_A"]:+.6f}。这是一条带探索、边训练边变化的轨迹，不能代替冻结最终模型独立评价。',
      f'22条完整轨迹累计严重/截尾/drop/terminal={reliability}。仅限已完成部分；未完成世界的普通在途请求不冒充有限终点失败或零残留。',
      '', '## 断点及未落盘量',
      '最后B/Seed13快照只到GS120（next_period=121），物理计数已完成GS128。GS121–128的8个主窗口未形成完整可恢复世界状态；另8次已记录更新未进入最新快照。保留预算与原日志，不抹去这些实际计算，也不伪造完成轨迹。已保存的p121分支文件单独保留。',
      '|模型|最新可恢复更新|Replay条数|lambda/版本|','|---|---:|---:|---|']
    for name,c in counts.items():lines.append(f'|{name}|{c["updates"]}|{c["replay"]}|{c["lambda_value"]}/{c["lambda_version"]}|')
    lines+=['','没有F/last端点，不把P或中断快照重命名为正式last。将来若用户重新授权恢复，须先核对这8GS/8更新缺口及真实重复计算成本，不能直接当无损恢复。',
       '', '## 数据覆盖',
       '每配对共享事实1002条、分支72条，共1074；分支来自36个开口。A/B共享期同索引已由预训练收尾断言核对。下表只统计事实状态，不能把分支双臂当独立起点。',
       '|配对|最大实际年龄h|≥24h|≥48h|≥72h|≥240h|', '|---|---:|---:|---:|---:|---:|']
    for s,d in shared.items():
        f=d['factual'];lines.append(f'|{s}|{f["max_age"]}|'+ '|'.join(str(f['ge_hours'][str(h)]) for h in (24,48,72,240))+'|')
    lines+=['','覆盖确已延伸到长龄，但不能据此证明旧Replay覆盖是失败主因。53+1维状态是否充分仍未验证；本轮没有开展新特征或算法搜索。',
      '', '## 墙钟预算失控与责任复盘',
      f'原执行段约{wall["first_session_hours"]:.3f}小时，恢复后到用户停止约{wall["resumed_session_hours"]:.3f}小时，两个活动会话合计约{sum(wall.values()):.3f}小时（不含中间停机及报告整理）。',
      '|阶段|完成轨迹数|平均墙钟秒/GS|物理毫秒/事件|物理占墙钟|', '|---|---:|---:|---:|---:|']
    for k,v in prof.items():lines.append(f'|{k}|{v["worlds"]}|{v["wall_seconds_per_gs"]:.4f}|{v["physical_ms_per_event"]:.4f}|{100*v["physical_seconds"]/v["wall_seconds"]:.2f}%|')
    lines+=['','共享数据阶段速度不代表后续评价/闭环。物理单位事件耗时约增长8倍；开发评价无梯度仍慢，排除“主要由T训练更新造成”的解释。开发及闭环中物理部分S推理约57%、特征约25%。只是剖析位置，不是已定位的根因。',
      '四臂共享预训练累计约464秒；重算30次及恢复工程核验约4秒。少量有界文件替换重试不足以解释数小时增加。当前正常进程优先级、约3.2GiB可用内存等单次系统快照不能证明或排除降频、调度或换页；未实施系统改动，也未以猜测给根因定论。',
      '此前17:45–23:30完成估计不可靠，且滚动估时把早期快世界与后期慢世界混合，继续低估剩余量。校准36条、开发最多24条也有很大物理成本；优化器进度65%不能代表实验进度65%。这属于我的估时和预算管理失误。应在首个开发世界显著慢于测速时及时报告，不应让用户承担错误预期。',
      '上一轮预计完整剩余24–35小时亦为粗估，未形成承诺。现在所有预计结束时间撤销，因为实验已经停止。',
      '', '## 研究判断与下一步边界',
      '当前结果是不完整研究，不能晋级论文主方案、confirmation或联合训练。约束目标下的B在一个开发场景未超过初始化和强简单基线；λ控制器尚未真正执行，不能判定整个方案已失败。',
      '主要建议是先保留成熟D/S和固定24h/KEEP基线，停止扩大当前T实验。若今后重新授权，应先查明物理单位事件变慢的原因，并用实际可接受的总墙钟预算重新登记训练/校准/评价规模；不是继续按原规模等待，也不是事后缩短训练后宣布原协议通过。本轮不自动实施后继实验。',
      '', '## 原始图与文件',
      '下图不平滑、不裁剪负峰；只比较完整且已按原cohort截止重评分的轨迹。中断快照未统一重评分，不混入正式物理均值。']
    for name in ('stop_development_raw.png','stop_closed_raw.png','stop_saved_updates_raw.png'):lines.append(f'![{name}](../../runs/results/EXP091/figures/{name})')
    lines+=['','主要证据：stop_analysis/stopped_summary.json、原evaluation/*.I/P.json、worlds/与ledgers/、states/中断快照、physical_budget.json、gradient_budget.json、recovery_audit.json。原协议research_contract.json保持不变。',
      '原报告保存在runs/results/EXP091/review_before_user_stop.md；当前单报告由scripts/exp091_stop_report.py从现有文件重算。该入口没有训练、仿真、校准或确认执行调用。',
      f'执行基线：d7535ef383380360324e5e160ab433840b812063；原封存合同哈希：{run.fp(contract)}。新报告源码与轻量证据另行提交，模型/完整账本留本地并保存哈希。',
      '已停止，不自动重启；任何恢复都需用户重新授权。']
    report_commit=subprocess.check_output(['git','log','-1','--format=%H','--','scripts/exp091_stop_report.py'],text=True).strip()
    if report_commit:lines.append(f'本综合报告生成代码提交：`{report_commit}`；随后提交该报告和轻量证据。')
    text=''
    for n,line in enumerate(lines):
        text+=('' if n==0 else '\n' if line.startswith('|') and lines[n-1].startswith('|') else '\n\n')+line
    Path('research/EXP091/AI_RESEARCH_REVIEW.md').write_text(text+'\n',encoding='utf8')
    files=[p for p in R.rglob('*') if p.is_file() and (p.suffix in ('.pt','.pkl') or p.parent.name in ('worlds','ledgers'))]
    write(OUT/'local_artifact_manifest.json',[dict(path=p.as_posix(),bytes=p.stat().st_size,sha256=sha(p)) for p in files])
    print(json.dumps(dict(worlds=22,physical=audit['physical'],gradient=gradient,saved=counts,paired=paired,wall=wall),ensure_ascii=False))

if __name__=='__main__':main()
