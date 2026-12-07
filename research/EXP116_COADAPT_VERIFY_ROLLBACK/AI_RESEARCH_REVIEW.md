# EXP116 联合训练验证回退交接

研究负责人确认 `T → S → D` 间接反馈路线失败，并要求回退版本。正式工作基准为 EXP116 原始提交 `5dabc081f7ed7a7a67bce2bf984e6b87430451fc`。本回退分支继承已恢复正式源码的 `rollback/exp116-restored`（`acc4d0ed047b4644d50d41b51b009fe3dd4d4ce8`），并保留回退前工作区中已跟踪的两份校准文件。 [原始 EXP116](https://github.com/makaka233/edge_full_joint/commit/5dabc081f7ed7a7a67bce2bf984e6b87430451fc) · [原回退交接](../EXP116_RESTORE/AI_RESEARCH_REVIEW.md)

## 失败路线归档

- 验证分支 `research/exp116-coadapt-verify` 封存于 `d728ec2ab0c11d79b3b231d565d9f104e886e7e0`。同 S、固定 2 小时下，T 经验臂的 D 未达到等预算改善判据；两臂第二轮均在第 68 GS 触发可靠性停机，第二轮 T 优化次数均为零。 [失败验证报告](https://github.com/makaka233/edge_full_joint/blob/d728ec2ab0c11d79b3b231d565d9f104e886e7e0/research/EXP116_COADAPT_VERIFY/AI_RESEARCH_REVIEW.md)
- 原始结果、检查点和账本保留在本机 `runs/results/EXP116_COADAPT_VERIFY/`。研究分支、EXP115 历史模型和记录保持原身份。 [原始账本复核](../../runs/results/EXP116_COADAPT_VERIFY/verification.json)
- 原 EXP116 已知的 `agents.py` SHA256 快照失败继续保留在测试记录中。 [测试记录](../../runs/results/EXP116_COADAPT_VERIFY/pytest.log)

## 核对工作源码

在原项目根目录执行下列命令。返回码为 0 且无差异输出时，列出的 Git 跟踪内容与正式 EXP116 一致。`git status --short` 可查看保留在本机的额外文件。

```powershell
git diff --exit-code 5dabc081f7ed7a7a67bce2bf984e6b87430451fc -- configs edge_d edge_joint edge_s comparison scripts tests run.ps1 run.sh requirements.txt
```
