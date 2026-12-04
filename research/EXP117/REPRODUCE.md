# EXP117 执行、暂停和恢复

从 `research/joint-learning-optimization` 的同一项目根运行。算法身份为 `8cb3032a7c451c7a75cb5eb4f26ac1521e19f37e`。只读历史材料包含 EXP114/115、正式比较原始目录及本地两份成熟 `last.pt`。正式比较目录有大型忽略文件，需要原机或项目快照。

```powershell
python -B -m scripts.exp117_report --seal
python -B -m scripts.exp117_audit
python -B -m pytest -q tests/test_exp117_timing.py tests/test_mainline.py tests/test_original_fidelity.py
python -B -m edge_joint --study EXP117 --output runs/results/EXP117 --phase check
python -B -m edge_joint --study EXP117 --output runs/results/EXP117 --phase smoke
python -B -m scripts.exp117_run
```

`exp117_run` 启动四个独立进程，分别记录 `control.20261205`、`aligned.20261205`、`control.20261206`、`aligned.20261206`。原机可直接复核原始回执。全新复跑需先保存旧运行结果并避免写入已有作业状态。`last.pt` 位于各臂 `models` 目录，含优化器、在线/目标网络、Replay 和随机状态，每个完整作业提交一次。`best.pt` 用固定验证前缀中的最高原始 Reward 选出，训练 GS 与选择指标写入该臂 `completion.json`。独立测试使用预登记的三个训练节点，选模仅用验证前缀。连续 T 每八个 GS 保存原物理队列、未释放信用、训练状态和时钟。

```powershell
# 有界短训与烟测共用暂停入口
python -B -m edge_joint --study EXP117 --output runs/results/EXP117 --phase pause

# 恢复短训四臂
python -B -m scripts.exp117_run --resume

# 恢复单臂或烟测
python -B -m edge_joint --study EXP117 --output runs/results/EXP117 --phase resume --lane aligned --study-seed 20261205
python -B -m edge_joint --study EXP117 --output runs/results/EXP117 --phase resume --lane smoke

# 历史两世界同状态诊断
python -B -m scripts.exp117_counterfactual 20261113
python -B -m scripts.exp117_counterfactual 20261117

# 保护校验和绘图
python -B -m scripts.exp117_report --protect
python -B -m scripts.exp117_report
```

暂停等待 D/S 完整回合、T 可保存的周期或冻结评价作业结束。`attempts.jsonl`、`worker_progress.json`、`physical_budget.json` 和 `*.console.log` 供定位问题。意外中断后若存在未提交的物理执行，程序要求核对完整账本和物理快照。EXP117 原始物理尝试日志顶部 `seed` 字段从通用 Engine 回退成旧默认值 20261113，实际种子保存在目录、`initialization.json` 与完整 case 中，复核时按三者关联。损失、梯度、模型与外生键使用实际运行身份。

正式长训尚无启动记录或预计完成时刻。
