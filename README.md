# 协同边缘计算 D/S/T 研究工程

当前开发对象是 **7200 秒真实连续物理仿真的原生候选**，来源提交 `2a3575739256f94d1557ee74a075f6ef830e84bd`。
它仍为 **UNVERIFIED_BACKUP_BLOCKED**：七类原 Python P9 事件级配对、正式双种子 168/336 GS 完整验收均未完成。Windows 已完成有限构建、接口和4GS恢复配对，不能据此称为已验证正式基线或已收敛算法。

当前分支已完成入口整理、Windows 最小运行验证，以及训练编排中的检查点和账本职责分离。根目录中的历史 D/S/T 实现没有自动成为这个候选的等价替代。

## 从这里开始

在项目根目录的 PowerShell 中运行：

```powershell
python -B -m scripts.native_7200s --help
python -B -m scripts.native_7200s status
python -B -m scripts.native_7200s audit-config
python -B -m scripts.native_7200s --dry-run train --seeds 13 --steps 2 --output runs/results/MY_EXPERIMENT/trial01
```

这些命令只显示帮助、真实代码身份或命令预览，不安装软件、不编译、不加载仿真器、不创建实验目录。
`status` 中的库文件存在不表示已经通过运行验证；未提交改动必须与提交 SHA 一起审阅。

- [Windows 运行边界与待办](docs/WINDOWS.md)：哪些命令已验证、哪些会执行物理计算。
- [当前架构与模块边界](docs/CURRENT_ARCHITECTURE.md)：候选、Python 参考、历史算法之间的关系。
- [历史研究索引](docs/RESEARCH_INDEX.md)：固定版本和原始正负证据。
- [本轮整理交接](research/PROJECT_SIMPLIFY_20261212/AI_RESEARCH_REVIEW.md)：改动、核验和未完成内容。
- [Windows 最小运行交接](research/NATIVE_7200S_WINDOWS_VERIFY_20261212/AI_RESEARCH_REVIEW.md)：构建、标量推理缺陷修复和4GS恢复证据。
- [核心结构精简交接](research/CORE_STRUCTURE_SIMPLIFY_20261212/AI_RESEARCH_REVIEW.md)：编排、检查点、账本分工与重构前后等价验证。

## 唯一活动入口

`python -m scripts.native_7200s` 负责当前候选的发现与命令分派，实际计算仍委托原有程序：

| 命令 | 用途 | 当前边界 |
|---|---|---|
| `status`、`--help`、`--dry-run` | 身份、帮助和执行预览 | 零物理 GS；不要求 C++ 编译器 |
| `audit-config` | 核对实际配置来源、单位与精度 | 标准库只读检查；不加载原生库、不生成替代配置 |
| `prepare`、`preflight` | 构建与资源检查 | 不自动安装；已验证Windows有限范围，资源检查不等于物理验收 |
| `check` | 候选完整回归 | 包含物理推进，不能视作零 GS |
| `smoke` | 原入口的两期工程烟测 | 默认 2.5% 流量；不证明正式性能 |
| `train`、`resume`、`train-safe` | 训练及恢复 | 已完成单种子降载4GS配对，正式验收仍受阻 |
| `evaluate` | 原单 GS 的 D/S 冻结评价 | 不能替代完整 T 长轨迹评价 |

新运行显式指定 `--output runs/results/<实验编号>/...`。Windows 使用 `--build-dir` 选择已验证的 `runs/results/NATIVE_7200S_WINDOWS_VERIFY_20261212/build_002`，详见 Windows 说明。已有模型与原始日志原位保留。没有授权的长期训练不会由任何检查命令自动启动。

## 目录职责

| 路径 | 当前职责 |
|---|---|
| `scripts/native_7200s.py` | 当前候选的统一入口，不包含学习或物理算法 |
| `research/NATIVE_7200S_BACKUP_20261211/source/` | 当前候选源码；尚未迁移或合并 |
| `edge_d/`、`edge_s/`、`edge_joint/` | 原有模块及 Python 参考；保留用于历史复现和独立核验 |
| `configs/` | 历史/参考配置；候选自己的配置仍在其 source 中，不可混用 |
| `tests/` | 根工程测试；候选内部测试位于其 `source/tests/` |
| `docs/` | 上述三份当前说明；其他旧文档按版本索引阅读 |
| `research/<实验编号>/` | 每轮协议与 `AI_RESEARCH_REVIEW.md` |
| `runs/results/<实验编号>/` | 原始日志、模型、评价、测试证据及图表 |

后续才会在等价性保障下把活动模块收拢到既有包。不会通过删除参考实现、改奖励或重置检查点来使目录看起来简洁。

完整训练状态绑定创建它的源码与二进制。重构后的检查点由本版本恢复；旧检查点继续使用创建它的提交。行为配对通过不等于允许修改旧 manifest 跨版本续训。

## 版本与保护

- 原生候选的实现参考：`733dbbc77d8e392e33808456efd1ed0297ab64df`。
- EXP116 历史正式基准：`5dabc081f7ed7a7a67bce2bf984e6b87430451fc`，保持独立身份。
- 旧版 COLD_START/5040 命令见[历史索引](docs/RESEARCH_INDEX.md)，不作为本候选默认启动方式。
- Windows 适配与有限验证以本轮独立提交发布；生成二进制、便携编译器及模型仅在本机，不随源码提交。
- 使用同一主工作区和 Git 分支管理版本。归档前核对引用、远端恢复点和本地独有数据；模型、失败记录与原始 Reward 不删除。
