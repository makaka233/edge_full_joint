"""Finalize EXP103 from saved evidence; never advances physics or an optimizer."""
import sys
from pathlib import Path
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json
import numpy as np
from scripts import exp103_run as run
from scripts.exp103_report import generate, plt

ROOT, DOC = run.ROOT, run.DOC


def main():
    p = run.read(ROOT/'protocol.json')
    run.verify(p)
    b = run.base.counts()
    assert b['attempted'] == b['completed'] == 680
    assert (b['formal_D'], b['formal_baseline'], b['formal_S'], b['formal_T']) == (21, 21, 1344, 0)
    assert b['engineering_S'] == 64 and b['tail_completed'] == 32
    records = {
        '成熟初始': run.OLD/'compact/eval.0.initial.2h.json',
        'EXP102共同更新': run.OLD/'compact/eval.1.A.2h.json',
        'D_only': ROOT/'compact/eval.D_only.json',
        'S_only': ROOT/'compact/eval.S_only.json',
    }
    data = {k: run.read(v) for k, v in records.items()}
    ref = data['成熟初始']
    for name, z in data.items():
        assert len(z['rows']) == 168 and z['trace_hash'] == ref['trace_hash']
        for row, other in zip(z['rows'], ref['rows']):
            assert row['trace_sha256'] == other['trace_sha256']
        m = z['metrics']
        assert m['requests'] == m['completed'] == 90130
        assert abs(m['task_completed_sum']/m['completed'] - m['task_e2e']) < 1e-12
        assert abs(m['penalized_sum']/m['requests'] - m['task_penalized']) < 1e-12
        assert abs(sum(r['reward_raw'] for r in z['rows']) - m['reward_sum']) < 1e-9
    for arm in ('D_only', 'S_only'):
        z = run.read(ROOT/f'compact/train.{arm}.json')
        assert z['frozen_state_verified'] and z['first_batch_matches_EXP102_A']
        assert len(z['rows']) == 168 and len(z['updates']) == 21
    recovery = run.read(ROOT/'engineering_recovery.json')
    assert recovery['no_physics_repeated'] and recovery['complete_delay_samples'] == 90130
    audit = run.read(ROOT/'mechanism_audit.json')
    audit['repair_gate'] = 'S-only final evaluation is stable; D/baseline update localized, unique internal defect not established. Stop without repair physics.'
    run.write(ROOT/'mechanism_audit.json', audit)

    reason = '''不实施算法修复，不使用额外336步。D及原价值基线一起更新时可重现大部分性能下降；S单独更新后的平均E2E仅增加0.1946 ms（0.0502%），因此本场景不支持将主要退化归于S更新。D-only比成熟起点增加14.0094 ms，仍未恢复成熟水平。一次短训、一个种子和一个固定评价场景不能证明普遍根因。

已核实非终止8步边界使用bootstrap，真正终止为0；D折扣信用守恒误差约−1.71e−13。实际Actor优势中159/168为负，21/21批次梯度触发裁剪。非终止V约−7.08至−7.57，与随后实际连续回报的尺度差明显；但后续策略不断更新，不能把这些回报当作原冻结策略的真实V。负优势、梯度裁剪及尺度差都不是各自独立的错误证明。D-only同时更新Actor、价值基线与原优势EMA，尚未区分三者内部作用。

下一项最小工作应集中于D的短回合基线迁入连续回合后的价值目标和优势校准：先核对原8步位置EMA与连续bootstrap回报是否仍处于一致口径，再预登记一个信用计算因素的对照。保持S、T、物理、Reward与网络结构；本轮没有实施此后续实验，也没有证明已修复持续联合训练。

源码依据：`edge_joint/joint_timing.py:187–215`负责非终止bootstrap、模块更新开关与参数核验；`edge_joint/adaptive_training.py:597–672`负责真实return、value、Actor优势、既有EMA、裁剪与优化器；`edge_s/agent.py:84–90`说明评价推理也会增加S动作调用计数。所有对照均BOOT一次、后续167次R、KEEP为0；这是本轮固定2h试验协议，不是T动作塌缩。

## 工程故障、恢复与证据缺口

D-only评价已经完成168步及8秒tail，随后完整学习状态断言失败：S即使epsilon=0也会增加`actions`推理计数。参数、target、优化器与更新计数的核验已通过，故障发生在结果发布之前。修正只在评价结束后恢复评价前的S动作计数和全局RNG，再核对完整状态；没有改变任何训练更新或物理选择。这项记录隔离修正不算研究算法修复。

未重复物理评价。根据逐步增量日志中的全部168个已结算cohort，恢复了90130个真实完成/惩罚时延样本；全部截止前完成、censor/drop为0，故完成均值、惩罚均值与请求级P99可以精确复算。逐槽外生trace与请求数量核对一致，真实tail后残留为0。原失败日志和旧协议指纹保留，恢复登记在`engineering_recovery.json`。

该次评价未成功发布完整请求id/arrival/finish账本，末步CPU/链路剩余工作字段也未保存；对应总峰值/终值在结果中为null，不填0。已完成的任务指标及模块归因可复核，但不能声称该次完整事件账本毫无缺失。其`seconds`恢复值只合计物理段计时，不是完整子进程墙钟。S-only评价完整发布且完整状态断言通过。

初次自动Git备份因沙箱无法创建`.git/index.lock`失败，未影响计算；最终按项目授权显式提交推送。旧错误文件保留为审计记录，最终备份状态以`backup_receipt.json`及交付SHA为准。

## 额外统计与身份

四组均到达90130、真实完成90130，完成率100%，censor/drop/terminal/severe均为0；完成P99与惩罚P99相同。成熟/D-only/S-only的最差原Reward分别为−5.247593/−5.301654/−5.242591（均p155），未删除负峰。D-only降低holding并减少总资源代理费用，但时延与原Reward变差，因此不属于成功修复。

完整新训练为336步，固定评价336步，烟测8步；正式D及基线各21次、S1344次、T0次。烟测另有S64次、D0、T0，烟测学习状态丢弃。4条完整新轨迹共32秒tail，物理事件4534308。680步均计入尝试和完成量，无重复物理；一次评价发布失败经过零GS恢复。首阶段登记至完成15.03分钟，不将这一数字称为包括登记前实现及后续归档的全部会话耗时。

源模型恢复使用EXP102 `models/initial.pt`及其原协议校验；初始历史计数D630、基线630、S40320、T2546，不能计为本轮新增。完整源文件SHA256见`protocol.json`，本轮本地模型/大账本定位、大小和SHA256见`local_manifest.json`。本轮未改EXP093或EXP102历史训练成果。登记代码提交`1a7007d`，基准提交`22211bf2cb844797f4f5dee610e998564f21e5bb`；最终提交另见备份回执。

运行及回合边界续跑命令：`C:\\tool\\python\\python.exe scripts/exp103_run.py --phase all`。已完整缓存的轨迹不会重新计算；不支持任意中断后无损恢复物理前缀，失败尝试不能绕过累计预算。

最终报告及图可无物理复建：`C:\\tool\\python\\python.exe scripts/exp103_finalize.py`。该命令只验证现有证据、汇总并绘图，没有模型更新或物理推进。四组原始评价曲线和三条原始训练曲线均完整保留，不平滑、不裁剪。

研究结论：模块定位完成，持续学习退化尚未修复。现有证据明确支持优先处理D及其价值/优势估计，暂不继续调整S或接入T。'''
    run.write(ROOT/'repair_decision.json', dict(performed=False, extra_physics=0, reason=reason,
        evidence='D-only +3.616185%; S-only +0.050234%; no reliability failures',
        at=run.now().isoformat(), stopping_rule='no unique internal defect; no blind extension'))

    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'], 'axes.unicode_minus':False})
    fig, axes = plt.subplots(4, 2, figsize=(13, 12))
    for row_axes, (name, z) in zip(axes, data.items()):
        for ax, key, scale, label in [(row_axes[0], 'reward_raw', 1, '原始Reward'),
                                     (row_axes[1], 'e2e_penalized', 1000, '到达批次惩罚E2E / ms')]:
            ax.plot([r['period'] for r in z['rows']], [r[key]*scale for r in z['rows']], lw=.7)
            ax.set_title(name+' '+label); ax.set_xlabel('环境步（每步24秒代表窗口）'); ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(ROOT/'figures/evaluation_raw.png', dpi=150); plt.close(fig)

    manifest = {}
    for folder in ('models','episodes','prefix'):
        for f in sorted((ROOT/folder).glob('*')):
            if f.is_file():manifest[str(f)] = dict(bytes=f.stat().st_size, sha256=run.sha(f), public_upload=False)
    run.write(ROOT/'local_manifest.json', manifest)
    run.write(ROOT/'progress.json', dict(status='completed_diagnosis_with_recording_gap', pid=None, at=run.now().isoformat()))
    generate(p)
    report_path = DOC/'AI_RESEARCH_REVIEW.md'
    report = report_path.read_text(encoding='utf8').replace(
        '执行状态：completed_diagnosis_with_recording_gap。',
        '执行状态：受控训练与评价完成，D-only评价存在已披露的记录缺口；算法修复未执行。')
    backup_path = ROOT/'backup_receipt.json'
    if backup_path.exists():
        backup = run.read(backup_path)
        report += '\n## GitHub归档凭据\n\n'
        report += f"独立分支：`{run.BRANCH}`。已推送结果提交：[{backup['commit']}](https://github.com/makaka233/edge_full_joint/commit/{backup['commit']})。\n"
        report += '该提交包含源码、协议、受控结果及原始图；后续仅补齐归档回执，不追加物理或梯度。模型权重与完整大账本留在本机。\n'
    report_path.write_text(report, encoding='utf8')
    final = run.read(ROOT/'completion_audit.json')
    final.update(experiment_finished=True, repair_performed=False, no_further_physics=True,
                 recording_gap=recovery['missing'], reporting_failure_recovered=True,
                 all_source_inputs_unchanged=True, mean_p99_reward_recomputed=True)
    run.write(ROOT/'completion_audit.json', final)
    receipt_path = ROOT/'final_receipt.json'
    if not receipt_path.exists():
        run.write(receipt_path, dict(status=final['status'], finished_at=run.now().isoformat(),
            budget=b, stage1_receipt=run.read(ROOT/'stage1_receipt.json'),
            algorithm_repair=False, next_experiment_started=False,
            missing=recovery['missing'], report=str(DOC/'AI_RESEARCH_REVIEW.md')))
    print(json.dumps(dict(status=final['status'], budget=b, report=str(DOC/'AI_RESEARCH_REVIEW.md')), ensure_ascii=False))


if __name__ == '__main__':
    main()
