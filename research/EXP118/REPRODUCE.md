# EXP118 运行、暂停与恢复

从仓库根运行，保留 EXP117 `/control.20261205` 的完整本地账本及 `models/last.pt`。固定发展世界的配对实验读取该权重和原始回执。EXP118 的所有写入在 `runs/results/EXP118/`。旧模型、物理账本和画图数据通过保护清单的 SHA256 核对。

```powershell
python -B -m scripts.exp118_audit --seal
python -B -m scripts.exp118_audit
python -B -m pytest -q tests/test_exp118_timing.py tests/test_exp117_timing.py tests/test_mainline.py tests/test_original_fidelity.py
python -B -m edge_joint --study EXP118 --output runs/results/EXP118 --phase check
python -B -m edge_joint --study EXP118 --output runs/results/EXP118 --phase smoke
python -B -m edge_joint --study EXP118 --output runs/results/EXP118 --phase evaluate
python -B -m edge_joint --study EXP118 --output runs/results/EXP118 --phase train --lane control --study-seed 20261205
python -B -m edge_joint --study EXP118 --output runs/results/EXP118 --phase train --lane aligned --study-seed 20261205
python -B -m edge_joint --study EXP118 --output runs/results/EXP118 --phase admission
python -B -m scripts.exp118_report
python -B -m scripts.exp118_audit --protect
```

`aligned` 在 EXP118 表示容量先验；两臂使用同一原 T 归一化信用。对开发世界改变的只是固定权重推理中的先验选项。短训 `last.pt` 保存每个完成作业的网络、目标网络、优化器、Replay 和 RNG；`best.pt` 由固定验证前缀的原始 Reward 选择。正式训练结果、日志和完整物理恢复快照都在同一 EXP118 根的 `formal` 目录。已登记门槛失败时，正式入口退出。

```powershell
# 单种子有条件正式启动
python -B -u -m edge_joint --study EXP118 --output runs/results/EXP118 --phase long

# 请求边界暂停
python -B -m edge_joint --study EXP118 --output runs/results/EXP118 --phase pause

# 已完成事务与物理快照通过核对后恢复
python -B -u -m edge_joint --study EXP118 --output runs/results/EXP118 --phase long-resume
python -B -m edge_joint --study EXP118 --output runs/results/EXP118 --phase resume --lane aligned --study-seed 20261205
```

Windows 后台运行可用 `Start-Process` 传入同一参数与主目录，使用 `-WindowStyle Hidden` 并各记标准输出和标准错误。正式启动状态由 `formal/multi/seed20261205/workers.jsonl` 的进程身份、`initialization.json`、`models/last.pt` 和匹配的真实物理尝试/完成日志核对。D/S 和冻结评价在完整作业后暂停，连续 T 在安全物理边界保存原队列。`stopped.json` 记录异常。若尝试与已提交快照之间有不一致，先核对事务及预算账本。
