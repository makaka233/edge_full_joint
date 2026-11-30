"""Summarize saved EXP099 data after a user stop; no simulation or updates."""
import sys
from pathlib import Path
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json
import hashlib
from datetime import datetime
import subprocess
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path('runs/results/EXP099')
DOC = Path('research/EXP099')
SEED = ROOT / 'seed20261113'

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def write(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf8')
    tmp.replace(path)

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()

def main():
    stop = read(ROOT / 'user_stop_request.json')
    p = read(ROOT / 'protocol.json')
    launch = read(ROOT / 'launch.json')
    files = sorted((SEED / 'compact').glob('*.json'))
    data = [read(f) for f in files]
    train = [x for x in data if x['train']]
    val = [x for x in data if x['run'].startswith('validation.')]
    budget = read(SEED / 'physical_budget.json')
    smoke = read(SEED / 'smoke.json')
    initial = read(SEED / 'initialization.json')
    attempts = [json.loads(s) for s in (SEED / 'attempts.jsonl').read_text().splitlines()]
    jobs = [json.loads(s) for s in (ROOT / 'jobs.jsonl').read_text().splitlines()]
    units = {}
    for x in attempts:
        a = units.setdefault(x['run'], dict(attempted=0, completed=0, events=0, recorded_physics_seconds=0.))
        a['attempted' if x['start'] else 'completed'] += 1
        if not x['start']:
            a['events'] += x['events']
            a['recorded_physics_seconds'] += x['seconds']
    assert sum(x['attempted'] for x in units.values()) == budget['attempted']
    assert sum(x['completed'] for x in units.values()) == budget['completed']
    assert sum(x['events'] for x in units.values()) == budget['events']
    audits, episodes, steps = [], [], []
    for x in data:
        rows, m = x['rows'], x['metrics']
        err = sum(z['reward_train'] for z in rows) + 10 * sum(z['penalized_delay_sum'] for z in rows) / p['N_ref'] + m['total']
        unique = sorted(i for z in rows for i in z['released_cohorts']) == list(range(1, 169))
        assert abs(err) < 1e-7 and unique
        assert sum(z['requests_arrived'] for z in rows) == m['requests']
        assert abs(sum(z['completed_delay_sum'] for z in rows) - m['task_completed_sum']) < 1e-7
        audits.append(dict(run=x['run'],reward_conservation_error=err,unique_credit=unique))
        if not x['train']:
            continue
        a = rows[1:]
        actions = dict(greedy_keep=sum(np.argmax(z['q_values']) == 0 for z in a),
                       greedy_redeploy=sum(np.argmax(z['q_values']) == 1 for z in a),
                       explored=sum(z['explored'] for z in a),
                       nonexploration_keep=sum(not z['explored'] and z['t_action'] == 0 for z in a),
                       nonexploration_redeploy=sum(not z['explored'] and z['t_action'] == 1 for z in a),
                       epsilon_start=a[0]['t_epsilon'], epsilon_end=a[-1]['t_epsilon'])
        actions = {k: int(v) if isinstance(v, np.integer) else v for k, v in actions.items()}
        episodes.append(dict(run=x['run'], episode=x['episode'], training_steps=x['training_steps'],
                             seconds=x['seconds'], updates=x['updates_after'], metrics=m, actions=actions))
        keys = ['period','training_step','requests_arrived','penalized_delay_sum','completed_delay_sum','completed_count',
                'holding_cost','switch_cost','reward_train','reward_raw_original','reward_cohort','reward_release_time',
                'released_cohorts','released_penalized_sum','released_requests','censored','drops','t_action','q_values',
                'explored','t_epsilon','changed_bits','added_replicas','removed_replicas','backlog_in','backlog_out',
                'candidate_decode_seconds','conservation_error','capacity_error']
        steps.extend([dict(run=x['run'], **{k:z[k] for k in keys}) for z in rows])
    total = {k:sum(x['metrics'][k] for x in train) for k in
             ['requests','completed','task_completed_sum','penalized_sum','reward_train_sum','reward_raw_original_sum',
              'censored','dropped','terminal','severe','initial','holding','switch','total','bootstrap','keep','redeploy',
              'changes','noop','candidate_calls','candidate_seconds']}
    total.update(completed_e2e=total['task_completed_sum']/total['completed'],
                 penalized_e2e=total['penalized_sum']/total['requests'])
    when = datetime.fromisoformat(stop['requested_at'])
    elapsed = dict(to_stop_request_from_protocol_seconds=(when-datetime.fromisoformat(p['started'])).total_seconds(),
                   to_stop_request_from_launch_seconds=(when-datetime.fromisoformat(launch['at'])).total_seconds(),
                   completed_job_seconds=sum(x['seconds'] for x in jobs),
                   completed_training_episode_seconds=sum(x['seconds'] for x in train))
    manifests = {str(f).replace('\\','/'):dict(bytes=f.stat().st_size,sha256=digest(f))
                 for f in [*files,*(SEED/'episodes').glob('*.json'),SEED/'last.pt',SEED/'best.pt',
                           SEED/'updates.jsonl',SEED/'reward_updates.jsonl',SEED/'attempts.jsonl']}
    report_at = datetime.now().astimezone().isoformat()
    summary = dict(status='stopped_by_user', research_verdict='failure_at_user_direction',
                   requested_stop_at=stop['requested_at'], generated_at=report_at,
                   source_commit=launch['source_commit'], report_base_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                   formal_episodes=len(train), formal_steps=len(train)*168, formal_updates=train[-1]['updates_after'],
                   smoke_updates=smoke['updates'], physical_budget=budget, attempts_by_run=units, timing=elapsed,
                   training_total=total, episodes=episodes,
                   completed_validation=[{k:v for k,v in x.items() if k!='rows'} for x in val],
                   incomplete_validation=dict(run='validation.05', completed_steps=units['validation.05']['completed'],
                                              attempted_steps=units['validation.05']['attempted'], final_metrics_available=False),
                   independent_test_episodes=0, second_seed_started=False, reward_audit=audits,
                   last_checkpoint_matches_completed_episode=True, best_checkpoint_training_episode=0,
                   note='Only existing files read. No new physical steps, model updates, or evaluations.')
    write(ROOT/'stopped_summary.json',summary)
    write(ROOT/'stopped_steps.json',steps)
    write(ROOT/'stopped_local_manifest.json',manifests)
    write(ROOT/'completion_audit.json',dict(status='stopped_by_user', experiment_complete=False,
          research_verdict='failure_at_user_direction', formal_steps=summary['formal_steps'],
          formal_updates=summary['formal_updates'], completed_tests=0, actual_physical=budget))
    write(ROOT/'progress.json',dict(at=report_at,status='stopped_by_user',pid=None,job=None,
          elapsed_seconds=elapsed['to_stop_request_from_protocol_seconds'], stopped_at=stop['requested_at'],
          formal_steps=summary['formal_steps'],automatic_resume_authorized=False))
    write(SEED/'progress.json',dict(at=report_at,status='stopped_by_user',last_complete_training_episode=5,
          last_complete_training_steps=840,incomplete_job='validation.05',last_completed_evaluation_step=64))
    write(ROOT/'outcome.json',dict(status='stopped_by_user',research_verdict='failure_at_user_direction',
          formal_steps=840,formal_updates=summary['formal_updates'],independent_evaluation_complete=False,
          latency_pass=None,reliability_pass=None,cost_pass=None,training_total=total))
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],'axes.unicode_minus':False})
    figs=ROOT/'figures';figs.mkdir(exist_ok=True)
    fig,axes=plt.subplots(4,1,figsize=(12,11),sharex=True)
    for i,x in enumerate(train):
        rr=x['rows'];xx=[z['training_step'] for z in rr]
        series=[[z['reward_train'] for z in rr],[z['reward_raw_original'] for z in rr],
                [1000*z['penalized_delay_sum']/z['requests_arrived'] if z['requests_arrived'] else np.nan for z in rr],
                [z['requests_arrived'] for z in rr]]
        for ax,yy in zip(axes,series):
            ax.plot(xx,yy,lw=.65)
            if i:ax.axvline(i*168+.5,color='gray',ls=':',alpha=.5)
    for ax,lab in zip(axes,['实际训练奖励\n因果释放口径','旧环境 Reward','到达请求惩罚均值 / ms','到达请求数']):
        ax.set_ylabel(lab);ax.grid(alpha=.2)
    axes[-1].set_xlabel('累计训练环境步；每168步一个回合；每步24秒代表2宏观小时')
    fig.suptitle('EXP099 停止时全部原始训练数据：5回合 / 840步\n不平滑、不删除负峰；不同回合使用不同外生请求流')
    fig.tight_layout();fig.savefig(figs/'stopped_raw_training.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(12,8));xx=list(range(1,len(train)+1))
    for k,label in [('reward_train_sum','实际训练回报'),('reward_raw_original_sum','旧环境回报')]:
        axes[0,0].plot(xx,[x['metrics'][k] for x in train],'o-',label=label)
    for k,label in [('task_e2e','真实完成'),('task_penalized','惩罚')]:
        axes[0,1].plot(xx,[1000*x['metrics'][k] for x in train],'o-',label=label)
    for k in ['keep','redeploy','changes']:
        axes[1,0].plot(xx,[x['metrics'][k] for x in train],'o-',label=k)
    for k,label in [('total','总费用'),('holding','持有'),('switch','后续切换')]:
        axes[1,1].plot(xx,[x['metrics'][k] for x in train],'o-',label=label)
    for ax,lab in zip(axes.flat,['回合回报','任务加权 E2E / ms','动作 / 实际变化数','资源成本代理']):
        ax.set_ylabel(lab);ax.set_xlabel('训练回合');ax.set_xticks(xx);ax.grid(alpha=.2);ax.legend()
    fig.suptitle('EXP099 全部已完成训练回合；原始值，无平滑')
    fig.tight_layout();fig.savefig(figs/'stopped_episode_summary.png',dpi=150);plt.close(fig)
    text=['# EXP099 停止训练后的数据汇总','',
          '**执行状态：用户要求停止，已停止。研究归档：失败。** 用户同时要求将此前数轮视为失败；本文件记录该决定，历史实验原始记录未改写。本报告只汇总数据，不分析原因、不提出后续实验。','',
          f"停止请求时间：{stop['requested_at']}。监督进程20384及其子进程已退出。停止发生在第5回合后固定验证第65步，已完成64步；本次汇总未新增仿真或梯度。",'',
          '## 实际完成量','',
          '|项目|实际|原计划|','|---|---:|---:|',
          '|主种子训练回合|5|30|','|正式训练环境步|840|5040|',
          '|D / 小型价值基线更新|105 / 105|630 / 630|','|S更新|6720|最多40320|',
          '|T更新|194|最多1260|','|T事实经验|835|5010|',
          '|完整固定验证|初始化1次|0/5/10/15/20/25/30回合检查点|',
          '|第5回合后固定验证|64步完成，第65步中断|168步|',
          '|独立测试|0条|15条|','|第二初始化种子|未启动|条件允许时执行|','',
          'D/S/T从随机参数开始；优化器初始为空。D的价值基线449参数。last.pt保存第5回合结束后的模型、目标网络、优化器、经验池及随机状态；best.pt仍为初始化固定验证检查点。停止时未丢失已完成的正式训练更新。','',
          '## 五个完整训练回合','',
          '|回合|累计步|到达请求|新训练回报累计|旧Reward累计|完成E2E ms|惩罚E2E ms|截尾|严重槽|',
          '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for x in episodes:
        m=x['metrics'];text.append(f"|{x['episode']}|{x['training_steps']}|{m['requests']}|{m['reward_train_sum']:.6f}|{m['reward_raw_original_sum']:.6f}|{m['task_e2e']*1000:.6f}|{m['task_penalized']*1000:.6f}|{m['censored']}|{m['severe']}|")
    text += ['',f"合计到达/真实完成：{total['requests']} / {total['completed']}；请求加权真实完成均值{1000*total['completed_e2e']:.6f}ms，惩罚均值{1000*total['penalized_e2e']:.6f}ms。截尾{total['censored']}，drop {total['dropped']}，真实终点残留{total['terminal']}，严重槽{total['severe']}。截尾与真实晚完成按原口径分别保留。",'',
             '## 部署、保持与费用','',
             '|回合|BOOT|KEEP|R/实际变化/no-op|初始费用|持有费用|后续切换|总费用|完整保持平均/最长 h|≥24h段|末段右删失 h|',
             '|---|---:|---:|---|---:|---:|---:|---:|---|---:|---:|']
    for x in episodes:
        m=x['metrics'];h=m['holding_intervals'];text.append(f"|{x['episode']}|{m['bootstrap']}|{m['keep']}|{m['redeploy']}/{m['changes']}/{m['noop']}|{m['initial']:.6f}|{m['holding']:.6f}|{m['switch']:.6f}|{m['total']:.6f}|{h['mean']:.3f}/{h['maximum']}|{h['ge24']}|{h['right_censored_hours']}|")
    text += ['',f"合计：KEEP {total['keep']}、R {total['redeploy']}、实际变化{total['changes']}、no-op {total['noop']}；总费用{total['total']:.6f}，后续切换{total['switch']:.6f}。候选调用{total['candidate_calls']}次，已记录解码耗时{total['candidate_seconds']:.3f}秒。费用为资源代理，不包含候选推理耗时。",'',
             '|回合|采集时贪心K/R|探索决策数|非探索K/R|ε起止|', '|---|---|---:|---|---|']
    for x in episodes:
        a=x['actions'];text.append(f"|{x['episode']}|{a['greedy_keep']}/{a['greedy_redeploy']}|{a['explored']}|{a['nonexploration_keep']}/{a['nonexploration_redeploy']}|{a['epsilon_start']:.6f}→{a['epsilon_end']:.6f}|")
    text += ['', '以上Q与动作来自采集时模型，不是对最终模型新增评价。','', '## 已有验证数据','',
             '|检查点|完整长度|训练回报|完成/惩罚 E2E ms|截尾/严重槽|K/R|总费用|','|---|---:|---:|---|---|---|---:|']
    for x in val:
        m=x['metrics'];text.append(f"|{x['run']}|168|{m['reward_train_sum']:.6f}|{m['task_e2e']*1000:.6f}/{m['task_penalized']*1000:.6f}|{m['censored']}/{m['severe']}|{m['keep']}/{m['redeploy']}|{m['total']:.6f}|")
    text += ['', '第5回合后的验证只有物理计时前缀，没有完整请求账本与终点评分。未把它列为完成评价，也未用不同训练回合替代固定验证。独立2h/24h/KEEP比较及1%验收均未完成。','',
             '## 计时与执行账本','',
             f"从登记起点至停止请求{elapsed['to_stop_request_from_protocol_seconds']:.3f}秒（{elapsed['to_stop_request_from_protocol_seconds']/60:.2f}分钟）；从监督进程启动至停止请求{elapsed['to_stop_request_from_launch_seconds']:.3f}秒（{elapsed['to_stop_request_from_launch_seconds']/60:.2f}分钟）。此处截止在请求时间，进程终止命令随后返回成功；汇总和备份另计。",'',
             '|任务|尝试步|完成步|已记录事件|完成窗口物理函数耗时 s|','|---|---:|---:|---:|---:|']
    for run,v in units.items():text.append(f"|{run}|{v['attempted']}|{v['completed']}|{v['events']}|{v['recorded_physics_seconds']:.3f}|")
    text += ['',f"全部物理尝试{budget['attempted']}步、完成{budget['completed']}步，已记录事件{budget['events']}，尾部48物理秒。第65步未完成部分没有完整事件统计。烟测72步，更新D/V/S/T为9/9/576/2，已丢弃；加上正式训练，全轮实际更新114/114/7296/196。完成窗口函数耗时不包含全部候选生成、优化、加载和保存开销，不能等同总运行耗时。",'',
             '## 数据口径与保存','',
             f"N_ref={p['N_ref']:.13f}请求/环境步。实际D/T训练回报为−10P/N_ref−C，在线按上一批请求真实结算时刻释放，终点补最后一批。已完成6条完整轨迹的回报守恒和信用唯一性核对结果见stopped_summary.json；最大绝对回报误差{max(abs(x['reward_conservation_error']) for x in audits):.3g}。旧环境Reward另列，全部汇总使用未筛除的原始数据。",'',
             '32节点、28阶段、3500用户、work060；每步24秒物理窗口代表2宏观小时；168步仅为14宏观天需求变化的代表窗口抽象。S继续使用原阶段奖励。','',
             '![全部原始训练记录](../../runs/results/EXP099/figures/stopped_raw_training.png)','',
             '![逐回合数据](../../runs/results/EXP099/figures/stopped_episode_summary.png)','',
             '先前隐藏Reward<−20的图只用于展示，不参与任何统计。本次表格与原始图包含所有负峰和失败。','',
             '## 归档','',
             '本实验按用户决定归档为失败；训练计划未完成。Reward变化、任务时延变化和部署数均按表记录；固定验证学习增益、长期KEEP目标与独立验收未完成。未自动恢复训练。','',
             f"运行源码提交：{launch['source_commit']}；当前分支exp099-continuous-joint-learning。最终备份SHA见runs/results/EXP099/stopped_backup_receipt.json。",'',
             '只汇总现有数据的命令：`C:\\tool\\python\\python.exe scripts/exp099_summarize_stopped.py`。该命令不运行环境、不更新模型。原all入口未执行；再次训练需用户重新明确指示。','',
             '本地权重：runs/results/EXP099/seed20261113/last.pt、best.pt；完整账本：同目录episodes/。文件大小与SHA256见stopped_local_manifest.json。GitHub保存停止汇总、逐步紧凑数值、更新/物理尝试日志、原始图和报告；不上传权重、不ZIP。','']
    (DOC/'AI_RESEARCH_REVIEW.md').write_text('\n'.join(text),encoding='utf8')
    print(json.dumps(dict(formal_steps=840,formal_updates=summary['formal_updates'],training_total=total,
                          timing=elapsed,report=str(DOC/'AI_RESEARCH_REVIEW.md')),ensure_ascii=False))

if __name__ == '__main__':
    main()
