# EXP120 运行与恢复

在已提交的独立研究分支、同一项目根执行。开始前确保 `runs/results/EXP120/protected_before.json` 已封存，并可读取 EXP115 的 `multi/seed20261113/models/last.pt`。

```powershell
python -B -m pytest -q tests/test_exp120_credit.py tests/test_mainline.py tests/test_original_fidelity.py
python -B -m edge_joint --study EXP120 --output runs/results/EXP120 --phase check
python -B -m edge_joint --study EXP120 --output runs/results/EXP120 --phase smoke
python -B -u -m edge_joint --study EXP120 --output runs/results/EXP120 --phase train
```

`train` 是有界批次入口，只有烟测通过才运行。自动运行注册的固定验证、留出评价和 B 实验，写原始图表、交接和保护复核。调用时附 `--publish` 可在成功后把名单内轻量证据推送到 `research/exp120-deployment-credit`，需要 GitHub 写权限和干净的 Git 暂存区。大检查点和完整任务账本留在本地。将同一命令作为隐藏进程启动时，应分别记录 stdout、stderr，并保留进程身份。

```powershell
python -B -m edge_joint --study EXP120 --output runs/results/EXP120 --phase pause
python -B -u -m edge_joint --study EXP120 --output runs/results/EXP120 --phase resume
python -B -m edge_joint --study EXP120 --output runs/results/EXP120 --phase report
```

暂停等待当前 168 GS 世界、短验证、烟测或整组 B 开口到达可提交边界。运行保持真实物理队列直到原定结尾。恢复读取各个隔离进程已经提交的检查点和收据；遇到未提交却已发生的物理尝试，会保留事务并等待核对。`workers.jsonl`、`batch.json`、`lanes/*/training_started.json` 记录启动及首个实际训练窗。`lanes/*/models` 保存各版本和 best/last。`lanes/*/episodes` 保留含请求账本和资源统计的完整结果。`compact`、`probes` 和顶层图表用于独立审计。
