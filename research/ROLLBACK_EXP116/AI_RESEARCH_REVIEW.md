# 回退至 EXP116 源码

根据项目负责人要求，结束本轮改进方向，将当前源码恢复为 EXP116 原提交 `5dabc081f7ed7a7a67bce2bf984e6b87430451fc`。本次只恢复版本，没有训练、评价或新的物理 GS，也不改写 EXP117～EXP121 的既有实验结论。

## 版本与恢复范围

- 回退前版本：`82f1d84f82ce4dc6ae7c6d5bd6fed48a7c462dd5`，完整保留在 `research/exp121-segment-credit`。
- EXP116 原提交来自本地 Git reflog，原分支 `exp116-eight-scenario-framework` 已撤回；现已恢复并推送到 `backup/exp116-recovered`。原提交时间为北京时间 2026-12-04 13:58:28。
- 当前工作分支：`rollback/exp116`。本分支基于最新历史记录提交源码回退，避免抹除后续研究档案；其 HEAD 不冒充 EXP116 原提交。
- 恢复 D/S/T 源模块、比较代码、旧脚本、测试、原配置文件、参考文件、README、依赖及运行入口，并恢复 EXP116 的协议和任务示例。432 个目标文件以原 Git blob 逐字节核验。
- 保留全部 `runs/` 数据、已有历史研究报告和额外的 `configs/frozen/` 物理配置档案，未执行旧树的整树覆盖。旧树中已有 9,204 个本地忽略路径，直接切换可能覆盖历史结果，故不采用整树切换。
- EXP117～EXP121 的算法入口已从活动源码中撤回。它们的源码仍可通过原远程研究分支恢复，模型、优化器、账本和原始曲线继续保存在本地。

## 校验与物理预算

本次物理预算为 **0 GS**。

- 原 `scripts/exp115_train.py --help` 和 `scripts/exp116_compare.py --help` 能正常导入并展示入口。
- KKT 分配与 S 结构、Replay 年龄规则两项零 GS 检查通过。
- 四份成熟 EXP115 `last.pt`（两种服务组织 × 两种子）只读加载成功，恢复后的模型哈希与保存值一致；没有写回检查点。
- 原 `test_unchanged_original_sources` 使用更早的 `docs/ORIGINAL_PHYSICS_AND_S_SHA256.json`，其中 S 源文件清单与后来的历史实现不一致。本次不修改旧测试或清单，而以 EXP116 原提交的逐文件 Git blob 作为恢复版本依据。具体差异见 `checks.json`。
- 历史文件前后 SHA256、目标源码逐字节核验结果见 `verification.json`。只有两个核验标记都为 true，才能将本次回退视为完成。

## 入口与继续接手

EXP116 使用旧入口 `scripts/exp115_train.py` 与 `scripts/exp116_compare.py`；当时还没有 `python -m edge_joint` 主入口。旧根目录 `run.ps1` / `run.sh` 指向 `edge_d.cli`，也已按原版本恢复。

```powershell
python -B scripts/exp115_train.py --help
python -B scripts/exp116_compare.py --help
```

旧 EXP115 训练脚本默认指向已有 EXP115 结果目录，且存在原分支身份检查。本次没有调用其 prepare、train、resume 或任何比较扫描。后续若开展新实验，应先按项目约定登记独立身份和输出目录，不能把历史输出目录作为新的运行目录。

所有本次回退证据位于 `runs/results/ROLLBACK_EXP116/`：

- `before.json`：回退前工作区、明确恢复范围、历史 SHA256 清单。
- `checks.json`：零 GS 入口、资源与结构检查及旧清单说明。
- `model_compatibility.json`：四份成熟检查点的只读恢复核验。
- `verification.json`：源码版本与历史数据前后核验。
- `publication.json`：本次回退提交与远程分支身份。

本次恢复的是当时的原实现。EXP116 原提交仅包含工程协议和适配代码，没有已完成的正式比较或收敛验证，不能将版本恢复视为新增算法有效性证据。
