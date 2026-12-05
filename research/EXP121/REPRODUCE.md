# EXP121 复现与暂停恢复

在项目根 `C:\Users\1\Desktop\edge_full_joint`、独立分支 `research/exp121-segment-credit` 执行。先封存 `runs/results/EXP121/protected_before.json`，核验只读 EXP115 成熟 S 的 SHA256，再将源码提交并登记机器协议。不要在实跑中改动源码。

```powershell
python -B -m pytest -q tests/test_exp121_credit.py tests/test_exp120_credit.py tests/test_mainline.py tests/test_original_fidelity.py
python -B -m edge_joint --study EXP121 --output runs/results/EXP121 --phase prepare
python -B -m edge_joint --study EXP121 --output runs/results/EXP121 --phase check
python -B -m edge_joint --study EXP121 --output runs/results/EXP121 --phase smoke
python -B -u -m edge_joint --study EXP121 --output runs/results/EXP121 --phase train
```

`train` 只允许通过烟测的封存协议，执行登记的训练、必要固定验证和最终独立测试。附 `--publish` 可在完成后提交并推送名单内轻量证据到本轮分支；大型模型和原始请求账本只保留本地并记录 SHA256。隐藏进程启动时须使用 `Start-Process -WindowStyle Hidden`，日志分别重定向到本轮目录。实际运行源码 SHA、进程身份和实测 ETA 写入协议及 `batch.json`。确认启动和真实更新正常后不需要持续轮询。

```powershell
python -B -m edge_joint --study EXP121 --output runs/results/EXP121 --phase pause
python -B -u -m edge_joint --study EXP121 --output runs/results/EXP121 --phase resume
python -B -m edge_joint --study EXP121 --output runs/results/EXP121 --phase report
```

暂停请求在当前完整物理世界或已登记验证任务的安全提交边界生效；不会清空中途队列以制造可恢复点。恢复读取已提交的模型、优化器与任务回执，不重新执行已完成任务。存在已经开始却未提交的物理步骤时，保留事务与预算并停止，需要审计后处理，不自动重复。

| 路径 | 内容 |
| --- | --- |
| `runs/results/EXP121/protocol.json` | 源码身份、需求轨迹、持有日程、预算与种子审计 |
| `protected_before.json` / `protection_after.json` | 历史成果与成熟 S 前后 SHA256 |
| `smoke/MC.<seed>` / `smoke/TD.<seed>` | 烟测日志、模型、16 GS 原始证据 |
| `lanes/<MC或TD>.<seed>/models/` | `gs000.pt`、`gs168.pt`、`gs336.pt`、`best.pt`、`last.pt` |
| `lanes/<组>.<seed>/episodes/` | 完整原始轨迹、真实请求账本与资源统计 |
| `lanes/<组>.<seed>/compact/` | 逐 GS 紧凑指标、真实学习更新与配对身份 |
| `lanes/<组>.<seed>/attempts.jsonl` | 包括失败和未提交步骤的物理尝试预算 |
| `workers.jsonl` / `batch.json` / `logs/` | 独立进程身份、运行状态、ETA 与错误日志 |
| `zero_gs_failure.json` / `protocol_amendment.json` | 物理运行前的轨迹标签断言失败及更正；保留原协议，种子与请求轨迹未变 |
| `lightweight_evidence.json` / `paired_differences.json` | 完整指标、逐种子配对差异和登记门槛判定 |
| 顶层 `01_*.png` 至 `08_*.png` | 未平滑原始曲线与学习证据 |

`best` 只由固定验证选出，测试固定使用 GS336 `last`。重新执行 `report` 只读取保存证据和绘图，不推进任何物理 GS。运行失败和未完成条件会在报告中明确列出。后续若要扩大预算、改变测试条件、接入自主 T 或恢复 S 学习，必须另行登记，不能静默改动本轮。
