"""Render EXP121 sealed evidence and plots without running physical simulation."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np

from edge_joint import runtime as core
from scripts.exp120_report import (case_name, checkpoint_step, completed_e2e, cpu_backlog,
    field_text, load_if_present, phase_of, replica_count, rows_and_axis, save_figure, scaled, table, total_cost)


ROOT = Path('runs/results/EXP121')
HANDOFF = Path('research/EXP121/AI_RESEARCH_REVIEW.md')
ARMS = ('MC', 'TD')
COLORS = {'MC': '#596980', 'TD': '#007d77'}
FIELDS = ('reward_sum', 'task_e2e', 'task_penalized', 'p95', 'p99', 'completed_p99', 'holding', 'initial', 'switch',
          'total', 'changes', 'redeploy', 'keep', 'censored', 'dropped', 'severe', 'terminal', 'cpu_peak', 'link_peak')


def update_rows(record):
    changes = record.get('changes') or {}
    entries = changes if isinstance(changes, list) else changes.get('updates', [changes])
    return [entry for entry in entries if entry.get('d_gradient') is not None]


def receipts(root):
    records, problems = [], []
    for path in sorted(root.glob('**/compact/*.json')):
        try:
            record = core.read(path)
            if phase_of(record) not in ('smoke', 'train', 'validation', 'holdout'):
                raise ValueError('Unregistered receipt phase')
            if record['arm'] not in (*ARMS, 'shared') or not record['rows']:
                raise ValueError('Receipt lacks a registered arm or physical rows')
            record['source_relative'] = path.relative_to(root).as_posix()
            records.append(record)
        except (KeyError, TypeError, ValueError) as exc:
            problems.append(dict(path=path.relative_to(root).as_posix(), error=str(exc)))
    for path in sorted(root.glob('**/stopped.json')):
        problems.append(dict(path=path.relative_to(root).as_posix(), failure=core.read(path)))
    return records, problems


def attempts(root):
    """Count failed/incomplete physical attempts as well as committed results."""
    totals = Counter(); bad = []
    for path in sorted(root.glob('**/attempts.jsonl')):
        with path.open(encoding='utf-8') as stream:
            for line_number, line in enumerate(stream, 1):
                try:
                    entry = json.loads(line)
                    totals['attempted' if entry['start'] else 'completed'] += 1
                    if not entry['start']:
                        totals['physical_wall_seconds'] += entry.get('seconds', 0)
                except (KeyError, TypeError, ValueError) as exc:
                    bad.append(dict(path=path.relative_to(root).as_posix(), line=line_number, error=str(exc)))
    return dict(totals), bad


def physical_chart(root, records, name, fields, training, title):
    if not records:
        return None
    groups = defaultdict(list)
    for record in records:
        key = (record['seed'],) if training else (record['seed'], case_name(record))
        groups[key].append(record)
    fig, axes = plt.subplots(len(groups), len(fields), squeeze=False,
                             figsize=(5.2 * len(fields), 2.9 * len(groups)), layout='constrained')
    for axis_row, (key, group) in zip(axes, sorted(groups.items()), strict=True):
        for ax, (label, getter, factor) in zip(axis_row, fields, strict=True):
            shown = set()
            # Every independent world is drawn in a separate call; no cross-world line.
            for record in sorted(group, key=lambda r: (r['arm'], checkpoint_step(r) or 0)):
                rows, gs = rows_and_axis(record, training)
                arm = record['arm']
                ax.plot(gs, scaled([getter(row) for row in rows], factor), '.-', lw=.8, ms=2,
                        color=COLORS[arm], label=arm if arm not in shown else None)
                shown.add(arm)
            ax.set(title=' / '.join(map(str, key)), xlabel='Training physical GS' if training else 'Test physical GS', ylabel=label)
            ax.grid(alpha=.2)
        axis_row[0].legend(ncol=2, frameon=False)
    fig.suptitle(title)
    return save_figure(root, name, fig)


def validation_chart(root, records):
    if not records:
        return None
    groups = defaultdict(list)
    for record in records:
        groups[record['seed'], case_name(record)].append(record)
    fig, axes = plt.subplots(len(groups), 3, squeeze=False, figsize=(14, 3.2 * len(groups)), layout='constrained')
    for axis_row, (key, group) in zip(axes, sorted(groups.items()), strict=True):
        for ax, (field, factor, label) in zip(axis_row, (
            ('reward_sum', 1, 'Original reward sum'), ('task_e2e', 1000, 'Completed E2E (ms)'),
            ('total', 1, 'Deployment cost')), strict=True):
            shared = [r for r in group if r['arm'] == 'shared']
            for arm in ARMS:
                points = sorted(shared + [r for r in group if r['arm'] == arm], key=checkpoint_step)
                if points:
                    ax.plot([checkpoint_step(r) for r in points], scaled([r['metrics'].get(field) for r in points], factor),
                            'o-', color=COLORS[arm], ms=4, lw=1, label=arm)
            ax.set(title=' / '.join(map(str, key)), xlabel='Checkpoint training GS', ylabel=label)
            ax.grid(alpha=.2)
        axis_row[0].legend(frameon=False)
    fig.suptitle('Fixed validation; independent of final test selection')
    return save_figure(root, '03_fixed_validation_checkpoints.png', fig)


def gradient_chart(root, records):
    if not records:
        return None
    groups = defaultdict(list)
    for record in records:
        for entry in update_rows(record):
            groups[record['seed'], record['arm']].append((record, entry))
    seeds = sorted({key[0] for key in groups})
    if not seeds:
        return None
    fig, axes = plt.subplots(len(seeds), 4, squeeze=False, figsize=(17.5, 3.2 * len(seeds)), layout='constrained')
    columns = (('d_gradient', 'D gradient before clipping'), ('d_gradient_after_clip', 'D gradient after clipping'),
               ('baseline_mae', 'Absolute target minus value'), ('d_change', 'D parameter change'))
    for axis_row, seed in zip(axes, seeds, strict=True):
        for ax, (field, label) in zip(axis_row, columns, strict=True):
            for arm in ARMS:
                entries = groups[seed, arm]
                x = [u.get('gs', checkpoint_step(r)) for r, u in entries]
                ax.plot(x, scaled([u.get(field) for _, u in entries]), '.-', color=COLORS[arm], label=arm, lw=.8, ms=4)
            ax.set(title=str(seed), xlabel='Training GS at actual update', ylabel=label)
            ax.grid(alpha=.2)
        axis_row[0].legend(frameon=False)
    fig.suptitle('Actual D gradients; MC and TD target errors have different horizons')
    return save_figure(root, '04_gradients_value_errors.png', fig)


def update_chart(root, records):
    groups = defaultdict(list)
    for record in records:
        groups[record['seed'], record['arm']].append(record)
    seeds = sorted({key[0] for key in groups})
    if not seeds:
        return None
    fig, axes = plt.subplots(len(seeds), 2, squeeze=False, figsize=(10.5, 3.2 * len(seeds)), layout='constrained')
    for axis_row, seed in zip(axes, seeds, strict=True):
        for arm in ARMS:
            count = 0; samples = 0; xs = [0]; ys = [0]; ss = [0]; sx = [0]
            for record in sorted(groups[seed, arm], key=checkpoint_step):
                offset = record['case'].get('training_start', 0)
                for update in update_rows(record):
                    count += 1; xs.append(update.get('gs', checkpoint_step(record))); ys.append(count)
                for row in record['rows']:
                    samples += int(row.get('d_sample', False)); sx.append(offset + row['period']); ss.append(samples)
            axis_row[0].step(xs, ys, where='post', color=COLORS[arm], label=f'{arm} D/value')
            axis_row[1].step(sx, ss, where='post', color=COLORS[arm], label=arm)
        axis_row[0].axhline(0, color='#777', ls=':', lw=1, label='S / T updates = 0')
        for ax, label in zip(axis_row, ('Actual optimizer updates', 'Real Gaussian samples'), strict=True):
            ax.set(title=str(seed), xlabel='Training physical GS', ylabel=label); ax.grid(alpha=.2); ax.legend(frameon=False)
    return save_figure(root, '08_updates_and_samples.png', fig)


def figures(root, records):
    train = [r for r in records if phase_of(r) == 'train']
    valid = [r for r in records if phase_of(r) == 'validation']
    test = [r for r in records if phase_of(r) == 'holdout']
    get = lambda key: lambda row: row.get(key)
    paths = [
        physical_chart(root, train, '01_training_reward_raw.png', [('Original reward', get('reward_raw'), 1)], True,
                       'Unsmoothed original training reward; separate worlds remain separate'),
        physical_chart(root, train, '02_training_E2E_raw.png', [('Completed E2E (ms)', completed_e2e, 1000),
                       ('Penalized E2E (ms)', get('e2e_penalized'), 1000)], True, 'Actual training latency'),
        validation_chart(root, valid), gradient_chart(root, train),
        physical_chart(root, train, '05_replicas_cost_changes_raw.png', [('Active replicas', replica_count, 1),
                       ('Holding cost', get('holding_cost'), 1), ('Deployment cost', total_cost, 1),
                       ('Actual layout change', lambda r: int(r['action'] != 'BOOTSTRAP' and r['active_matrix'] != r['old_matrix']), 1)],
                       True, 'Deployment quantities and costs by physical GS'),
        physical_chart(root, train, '06_training_risk_queue_raw.png', [('Penalized request P99 (ms)', get('p99'), 1000),
                       ('Censored requests', get('censored'), 1), ('Severe window (reward <= -20)', lambda r: int(r['reward_raw'] <= -20), 1),
                       ('CPU pending work', cpu_backlog, 1), ('Wired pending work', get('wired_pending'), 1)], True,
                       'Tail risk and shared-resource backlogs; no failures removed'),
        physical_chart(root, test, '07_independent_test_raw.png', [('Original reward', get('reward_raw'), 1),
                       ('Completed E2E (ms)', completed_e2e, 1000), ('Deployment cost', total_cost, 1),
                       ('Penalized request P99 (ms)', get('p99'), 1000), ('Censored requests', get('censored'), 1), ('CPU pending work', cpu_backlog, 1)],
                       False, 'Paired independent demand trajectories; frozen GS336 policies'),
        update_chart(root, train),
    ]
    return [path for path in paths if path is not None]


def pairs(records):
    groups = defaultdict(dict)
    for record in records:
        if phase_of(record) == 'holdout':
            key = (record['seed'], case_name(record), checkpoint_step(record))
            if record['arm'] in groups[key]:
                raise ValueError(f'Duplicate independent test receipt {key}')
            groups[key][record['arm']] = record
    result = []
    for (seed, case, checkpoint), arms in sorted(groups.items()):
        identities = [r.get('request_identity') for r in arms.values()]
        matched = set(arms) == set(ARMS) and None not in identities and len(set(identities)) == 1
        delta, checks = {}, {}
        if matched:
            candidate, baseline = (arms[a]['metrics'] for a in ('TD', 'MC'))
            delta = {k: candidate[k]-baseline[k] if candidate.get(k) is not None and baseline.get(k) is not None else None for k in FIELDS}
            check = lambda k, factor=1: candidate.get(k) is not None and baseline.get(k) is not None and candidate[k] <= factor*baseline[k]
            checks = dict(reward=delta['reward_sum'] is not None and delta['reward_sum'] > 0,
                          e2e=check('task_e2e'), censor=check('censored'), severe=check('severe'),
                          p99=check('p99', 1.05), total_cost=check('total', 1.10))
        result.append(dict(seed=seed, case=case, checkpoint_gs=checkpoint, matched=matched,
                           TD_minus_MC=delta, checks=checks, passed=matched and all(checks.values())))
    return result


def validation_improvement(records, seeds):
    results = []
    for seed in seeds:
        group = [r for r in records if phase_of(r) == 'validation' and r['seed'] == seed]
        initial = [r for r in group if r['arm'] == 'shared' and checkpoint_step(r) == 0]
        final = [r for r in group if r['arm'] == 'TD' and checkpoint_step(r) == 336]
        complete = len(initial) == len(final) == 1
        checks = {}
        if complete:
            a, b = final[0]['metrics'], initial[0]['metrics']
            checks = dict(reward=a['reward_sum'] > b['reward_sum'], e2e=a['task_e2e'] < b['task_e2e'])
        results.append(dict(seed=seed, complete=complete, checks=checks, passed=complete and all(checks.values())))
    return results


def training_checks(records):
    groups = defaultdict(dict)
    for record in records:
        if phase_of(record) == 'train':
            groups[record['seed'], case_name(record)][record['arm']] = record
    checks = []
    for (seed, case), arms in sorted(groups.items()):
        if set(arms) != set(ARMS):
            checks.append(dict(seed=seed, case=case, matched=False)); continue
        values = list(arms.values())
        initial = values[0]['case'].get('training_start', 0) == 0
        real_samples = {arm: sum(bool(row.get('d_sample')) for row in r['rows']) for arm, r in arms.items()}
        requests = [r.get('physical_request_identity') for r in values]
        checks.append(dict(seed=seed, case=case, matched=True,
            request_identity_match=None not in requests and len(set(requests)) == 1,
            matched_physical_gs=len({r['physical_gs'] for r in values}) == 1,
            common_initial_d=len({r['before']['D'] for r in values}) == 1 if initial else None,
            common_initial_critic=len({r['before'].get('critic') for r in values}) == 1 if initial else None,
            frozen_s_t=all(r['updates']['S'] == r['updates']['T'] == 0 for r in values),
            actual_samples=real_samples, matched_samples=len(set(real_samples.values())) == 1,
            samples_reconcile=all(real_samples[a] == r['changes']['d_samples'] for a, r in arms.items()),
            actual_updates={arm: r['updates']['D'] for arm, r in arms.items()}))
    return checks


def render(plan, evidence, records):
    promote = evidence['promotion']
    if not evidence['complete']:
        title, reason = '证据尚未完整，不能判断是否值得推进', '已发生的物理预算和错误均保留；尚未产出的结果没有被当作成功。'
    elif promote['passed']:
        title, reason = '通过本轮预登记筛选，值得另行验证', '两种子、四个独立需求条件和固定验证达到登记门槛；这不是长期收敛或完整 D/S/T 联合有效性的证明。'
    else:
        title, reason = '未达到预登记推进门槛，不扩大训练', '至少一项独立配对、风险或初始化学习检查未通过。保留正面与负面结果，先分析失败机制。'
    budget = evidence['physical_gs_in_receipts']; actual = evidence['physical_attempts']
    lines = ['# EXP121 Agent-D 持有段更新验证', '', f'**{title}。** {reason}', '',
        '## A. 研究结论', '',
        '本轮比较同样每 4 GS 持有布局时，等待完整轨迹后的 MC 更新与每个持有段结束后的 TD 更新。'
        '两组都从随机 D 出发，固定成熟 S，T 不参与。本轮仅检验“段末估值加及时更新”这个组合方向，不能单独归因于更新频率或 bootstrap。', '',
        f"- 完成回执计 {sum(budget.values())} GS；物理尝试 {actual.get('attempted', 0)} GS，完成窗口 {actual.get('completed', 0)} GS。",
        f"- 已封存预算 {plan.get('planned_gs', 2842)} GS。训练、验证、测试和烟测分别为 {dict(budget)}。",
        f"- 未见输出 {len(evidence['missing_outputs'])} 项；工程错误/异常回执 {len(evidence['problems'])} 项。",
        f"- 推进门槛判定：{promote['passed']}。逐条核对见 [轻量证据](../../runs/results/EXP121/lightweight_evidence.json)。", '',
        '## B. 源码审计', '',
        'EXP120 的 `HoldingLearner._update` 每条 168 GS 物理世界结束后执行一次更新；每条 336 GS 训练路线只有两次 D 更新。'
        '`HoldingLearner.__init__` 冻结原 `Gate.hidden`，只训练线性价值头。它们是已确认的源码机制，并不能单独证明性能不佳的因果来源。', '',
        '新实现位于 [placement_training.py](../../edge_joint/placement_training.py)，复用 '
        '[timing_physics.step](../../edge_joint/timing_physics.py) 的原事件队列推进。物理引擎、Reward、费用、合法解码、需求及期限保持冻结。', '',
        '## C. 算法与比较边界', '',
        '共同价值网络为 1048→64→64→1，两个 Tanh 隐层均可训练。输入是原 12 维宏观状态、32 节点 CPU 工作量/容量、'
        '104 有向链路工作量/容量、896 个当前部署位以及上批请求的总数、未完成数、已完成时延和、未完成年龄和。'
        '非负工作量与批次统计作 log1p。它只使用决策时已知信息，仍是近似状态表示。', '',
        '设原 Reward 为 $R_p=-C_p-Q_p$，$Q_p$ 是该期到达批次按原期限结算的惩罚时延费。可用时刻的学习序列为 '
        '$\\tilde R_p=-C_p-\\mathbf 1_{p>1}Q_{p-1}/\\gamma-\\mathbf 1_{p=T}Q_T$，$\\gamma=0.99$。'
        '逐世界核验其折扣和等于原 Reward 折扣和。未结算末批留给段末状态估值，正常段末无额外 tail，真世界终点才执行原 8 秒结算。', '',
        'TD 段目标为 $Y_t=\\sum_{j=0}^{H-1}\\gamma^j\\tilde R_{t+j}+\\gamma^H V_\\phi(s_{t+H})$；真终点的后项为零。'
        'MC 对照改用该采样点之后整条世界的实际释放回报。策略优势为 $Y_t-V_\\phi(s_t)$，'
        '乘原世界位置折扣并按该世界物理长度归一化；价值网络使用 smooth L1。'
        'TD 在下一张布局采样前提交更新，KEEP 不生成新的 D 样本。', '',
        '两组共用新价值网络，均移除旧按世界位置的 MC 校准减项。因此 MC 对照是受控的新对照，不能称为 EXP120 A1 原样复现。'
        'TD 同时改变回报估计与优化器提交频率，实际更新次数不强行做成相等。折扣重排的等价性可严格核验；'
        '近似 bootstrap 会引入估值偏差，不保证策略排序不变或收敛。'
        '方法依据见 [Sutton 与 Barto 的多步 Actor–Critic](https://web.stanford.edu/class/psych209/Readings/SuttonBartoRL.pdf)，该理论支持方法形式而非本系统的性能保证。', '',
        '## D. 实际实验', '',
        f"源码提交 `{plan.get('source_commit', '待封存')}`；分支 `research/exp121-segment-credit`。"
        f"成熟 S 文件 `{plan.get('source_checkpoint', '见协议')}`，SHA256 `{plan.get('source_sha256', '待核验')}`。",
        '训练种子 20261231、20270101；测试分别配对 20270111、20270112 的两条独立需求轨迹。'
        '零 GS 核验的区域变化次数依次为测试种子 20270111 的轨迹 0/1：2/0，20270112 的轨迹 0/1：2/4。'
        '两条轨迹均为冻结生成器的独立抽样；各测试种子至少一条具有区域变化，它们不构成有无热点的受控物理条件。'
        '共同测试使用固定 GS336 的确定性均值策略与登记持有日程，不由测试选 best。'
        '每条训练路线含两条独立 168 GS 世界，图上分段绘制；每条世界内部真实队列连续。', '']
    preparation = evidence.get('preparation_audit', {})
    if preparation.get('zero_gs_failure') or preparation.get('protocol_amendment'):
        lines += ['### 物理运行前的协议更正', '',
            '首次零 GS 核验错误地要求每个测试种子的编号 1（第二条）轨迹均有区域变化；'
            '20270111 的该轨迹实际变化为 0，因此断言失败。此时尚未执行物理 GS。'
            '随后按实际生成轨迹更正元数据断言与任务标签，改为各测试种子至少一条轨迹发生区域变化。'
            '种子、请求随机键、case 身份、需求参数与四条轨迹均未更换，未查看训练或物理评价表现。'
            '本项作为已解决的准备期审计记录保留，不计为算法性能失败，也不删除任何已发生物理预算。', '',
            '[原始零 GS 失败记录](../../runs/results/EXP121/zero_gs_failure.json) · '
            '[协议更正记录](../../runs/results/EXP121/protocol_amendment.json)', '']
    train = [r for r in records if phase_of(r) == 'train']
    group = defaultdict(list)
    for r in train: group[r['seed'], r['arm']].append(r)
    rows = []
    for (seed, arm), worlds in sorted(group.items()):
        updates = [u for r in worlds for u in update_rows(r)]
        rows.append([seed, arm, sum(r['physical_gs'] for r in worlds), sum(sum(bool(row.get('d_sample')) for row in r['rows']) for r in worlds),
            sum(r['updates']['D'] for r in worlds), field_text(sum(r.get('seconds', 0) for r in worlds), digits=1),
            field_text(max((u['d_gradient'] for u in updates), default=None)),
            field_text(max((u.get('baseline_mae', 0) for u in updates), default=None)),
            field_text(min((r['metrics']['worst_reward'] for r in worlds), default=None)),
            ' / '.join(field_text(r['metrics']['reward_sum']) for r in sorted(worlds, key=checkpoint_step))])
    lines += table(('种子', '组', '训练 GS', '真实 D 样本', 'D 更新', '实测秒数', '最大裁剪前梯度', '最大目标误差', '最差原始 Reward', '各世界 Reward 和'), rows)
    lines += ['', '目标误差在 MC 与 TD 中对应不同期限，不能因 TD 误差数值较小就声称估值更准。后验完整 MC 信用误差保存在逐段账本中。'
              'TD 的后验回报来自随后持续更新的策略，并非固定策略下价值函数的真实标签，只能作为已实现轨迹的诊断。']
    for phase, label in (('validation', '固定验证'), ('holdout', '独立测试')):
        rows = []
        for r in sorted((r for r in records if phase_of(r) == phase), key=lambda r: (r['seed'], case_name(r), checkpoint_step(r), r['arm'])):
            m = r['metrics']
            rows.append([r['seed'], r['arm'], case_name(r), checkpoint_step(r), *[field_text(m.get(k), f, d) for k, f, d in (
                ('reward_sum', 1, 3), ('task_e2e', 1000, 2), ('task_penalized', 1000, 2), ('p99', 1000, 2), ('completed_p99', 1000, 2),
                ('holding', 1, 6), ('initial', 1, 6), ('switch', 1, 6), ('total', 1, 6), ('changes', 1, 0),
                ('censored', 1, 0), ('severe', 1, 0), ('cpu_peak', 1, 3))]])
        lines += ['', f'### {label}', '', *table(('种子', '组', '需求轨迹', '训练 GS', 'Reward', '完成 E2E ms', '惩罚 E2E ms',
            '惩罚 P99 ms', '完成请求 P99 ms', '持有费', '初装费', '切换费', '总费用', '实变', '截尾', '严重负峰', 'CPU 峰值'), rows)]
    rows = []
    for pair in evidence['holdout_pairs']:
        delta = pair['TD_minus_MC']
        rows.append([pair['seed'], pair['case'], pair['matched'], *[field_text(delta.get(k), f, d) for k, f, d in (
            ('reward_sum', 1, 3), ('task_e2e', 1000, 2), ('task_penalized', 1000, 2), ('p99', 1000, 2),
            ('total', 1, 6), ('censored', 1, 0), ('severe', 1, 0))], pair['passed']])
    lines += ['', '### 配对差异：TD 减 MC', '', *table(('种子', '轨迹', '请求配对', 'Reward', '完成 E2E ms', '惩罚 E2E ms', 'P99 ms', '总费', '截尾', '严重负峰', '单项门槛'), rows), '',
        '门槛预先固定：四个配对均 Reward 更高、完成 E2E 不增；截尾及严重负峰不增；P99 不超过 MC 的 1.05 倍；总费用不超过 1.10 倍。'
        '这里的 P99 指原惩罚请求分布；完成请求真实 P99 另列，不混用两种定义。'
        'TD 在两种子的固定最终验证中还须同时优于共同初始化的 Reward 与完成 E2E。两种子只是探索性筛选，不能据此宣布统计显著或长期收敛。', '',
        '## E. 原始图表', '', *[f'- [{Path(name).stem}](../../runs/results/EXP121/{name})' for name in evidence['figures']], '',
        '原始 Reward 逐真实物理 GS 绘制，不平滑、不归一化、不截断负峰。独立世界分开连线。'
        '训练、固定验证和最终独立测试分别展示；没有因性能差而删除任何完整结果。', '',
        '## F. 工程交付与接续', '',
        f"保护后验核验：{evidence['protection_after'].get('verified', '待完成')}，文件数 {evidence['protection_after'].get('checked', '待完成')}。",
        '入口、暂停恢复、安全提交边界见 [REPRODUCE.md](REPRODUCE.md)，公式与预算见 [PROTOCOL.md](PROTOCOL.md)。'
        '原始账本与模型均在 `runs/results/EXP121/`；`lanes/<组>.<种子>/models` 保留 gs000/168/336、best 与 last。'
        'best 只用于固定验证记录，最终测试固定使用 last。', '',
        '[轻量证据与完整门槛](../../runs/results/EXP121/lightweight_evidence.json) · '
        '[机器协议](../../runs/results/EXP121/protocol.json) · [保护核验](../../runs/results/EXP121/protection_after.json) · '
        '[绘图脚本](../../scripts/exp121_report.py)', '',
        '本轮不自动扩容。通过时建议另行做更新频率/回报形式拆分及自主 T 协作验证；未通过时先检查 TD 后验回报误差、'
        '布局变化、CPU 积压及负峰，不能只增加轮数。S 的持续学习和自主 T 均未由本轮验证。']
    if evidence['problems']:
        lines += ['', '### 原样保留的工程失败', '', '```json', json.dumps(evidence['problems'], ensure_ascii=False, indent=2), '```']
    return '\n'.join(lines) + '\n'


def report(root=ROOT, handoff=HANDOFF):
    root, handoff = Path(root), Path(handoff)
    plan = core.read(root / 'protocol.json')
    records, problems = receipts(root)
    actual, failed_lines = attempts(root); problems.extend(failed_lines)
    batch = load_if_present(root / 'batch.json') or {}
    if batch.get('status') == 'failed': problems.append(dict(path='batch.json', failure=batch))
    protected = load_if_present(root / 'protection_after.json') or {}
    missing = [name for name in plan['expected_outputs'] if not (root / name).is_file()]
    physical = Counter()
    for record in records: physical[phase_of(record)] += record['physical_gs']
    paired = pairs(records)
    initialized = validation_improvement(records, plan['train_seeds'])
    training = training_checks(records)
    expected_pairs = 2 * len(plan['train_seeds'])
    complete = bool(plan['expected_outputs']) and not missing and not problems and protected.get('verified', False)
    integrity = dict(training_worlds=len(training) == 2*len(plan['train_seeds']),
        matched_worlds=all(p.get('matched') and p.get('request_identity_match') and p.get('matched_physical_gs')
                          and p.get('frozen_s_t') and p.get('matched_samples') and p.get('samples_reconcile') for p in training),
        common_initialization=all(p.get('common_initial_d') is not False and p.get('common_initial_critic') is not False for p in training),
        physical_budget=actual.get('attempted') == actual.get('completed') == plan.get('planned_gs') == sum(physical.values()))
    passed = (complete and all(integrity.values()) and len(paired) == expected_pairs and all(p['passed'] for p in paired)
              and len(initialized) == len(plan['train_seeds']) and all(p['passed'] for p in initialized))
    preparation = dict(zero_gs_failure=load_if_present(root/'zero_gs_failure.json'),
                       protocol_amendment=load_if_present(root/'protocol_amendment.json'))
    evidence = dict(experiment='EXP121', complete=complete, protocol_sha256=core.sha(root/'protocol.json'),
        preparation_audit=preparation,
        physical_gs_in_receipts=dict(physical), physical_attempts=actual, protection_after=protected, batch_status=batch,
        missing_outputs=missing, problems=problems, holdout_pairs=paired, training_pairs=training,
        promotion=dict(passed=bool(passed), expected_pairs=expected_pairs, independent_pairs=[p['checks'] for p in paired],
                       final_vs_initial=initialized, integrity=integrity,
                       interpretation='Exploratory go/no-go; no claim of statistical significance or convergence'),
        checkpoints=[core.read(path) for path in sorted(root.glob('lanes/*/completion.json'))],
        results=[{k: v for k, v in r.items() if k not in ('rows', 'ledger')} for r in records],
        figures=[p.relative_to(root).as_posix() for p in figures(root, records)])
    core.write(root/'lightweight_evidence.json', evidence)
    core.write(root/'paired_differences.json', paired)
    handoff.parent.mkdir(parents=True, exist_ok=True)
    handoff.write_text(render(plan, evidence, records), encoding='utf-8')
    core.write(root/'report_receipt.json', dict(complete=complete, promotion=bool(passed), figures=evidence['figures'],
                                               source_commit=plan.get('source_commit'), at=core.now().isoformat()))
    return evidence


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--handoff', type=Path, default=HANDOFF)
    args = parser.parse_args()
    result = report(args.root, args.handoff)
    print(json.dumps(dict(complete=result['complete'], promotion=result['promotion']['passed'],
                         figures=len(result['figures'])), ensure_ascii=False))
