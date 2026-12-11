# 协同边缘计算 D/S/T 研究工程

当前开发对象是 **7200秒连续物理仿真的原生候选**。活动代码已收拢到 `edge_d`、`edge_s` 和 `edge_joint/native7200`；配置统一由 `configs/native7200/contract.json` 登记和核验。

工程重构已通过 Windows 构建、原候选回归、迁移配对和同版本恢复验证。**完整物理验收仍为 UNVERIFIED_BACKUP_BLOCKED**；本轮没有替代 EXP116 历史正式基准，没有新的收敛结论。

## 从这里开始

所有命令从项目根目录运行，无需将本项目安装为 Python 包：

```powershell
python -B -m scripts.native_7200s --help
python -B -m scripts.native_7200s status
python -B -m scripts.native_7200s audit-config
```

这些命令只用标准库，不编译、不加载模拟器、不推进物理时间。`audit-config` 默认向终端导出参数、来源和单位；加 `--output runs/results/<实验编号>/config.json` 保存新报告。

- [本轮交接](research/PROJECT_CORE_CONSOLIDATION_20261212/AI_RESEARCH_REVIEW.md)：六项工程验收、命令、证据和失败记录。
- [当前架构](docs/CURRENT_ARCHITECTURE.md)：模块职责与配置来源。
- [Windows说明](docs/WINDOWS.md)：构建、检查、运行与恢复。
- [维护约束](docs/MAINTENANCE.md)：后续改动、配置审查与归档。
- [历史索引](docs/RESEARCH_INDEX.md)：按固定提交查看旧正负证据。

## 一个活动入口

| 命令 | 用途与边界 |
|---|---|
| `status`、`--help`、`--dry-run` | 版本、路径或预览；零物理GS |
| `audit-config` | 核验权威配置；显式 `--build-dir` 时还核验实际DLL/EXE |
| `prepare` | 构建和零到达检查；不安装编译器，拒绝覆盖旧构建 |
| `preflight` | 资源门槛检查；READY不表示物理验收 |
| `check` | 当前候选回归，包含固定物理用例 |
| `train`、`resume`、`train-safe` | 当前训练、明确恢复、原GS边界分段重启 |
| `smoke` | 原两GS烟测，默认2.5%流量；本轮配对显式用0.1% |
| `evaluate` | 原固定布局、单GS的D/S评价；不是完整T评价 |

新运行显式指定新路径 `--output runs/results/<实验编号>/...`。本机本轮有效构建为：

`runs/results/PROJECT_CORE_CONSOLIDATION_20261212/build_001`

运行时通过 `--build-dir` 选择，不修改系统PATH。默认构建目录为 `runs/results/NATIVE7200_BUILD`。仅有DLL不足以启动：配置、成功构建回执、C++源和二进制身份都必须吻合。

## 代码与数据位置

| 位置 | 职责 |
|---|---|
| `edge_d/native7200.py` | D网络、合法解码 |
| `edge_s/native7200.py` | S网络、Replay、逐GS学习 |
| `edge_joint/native7200/` | T、连续编排、需求、观测、费用、恢复、原生接口与验证 |
| `edge_joint/native7200/native/` | 唯一活动C++源码与常量表 |
| `configs/native7200/` | 当前配置与来源注册表 |
| `tests/native7200/`、`tests/fixtures/native7200/` | 当前回归及固定独立参考 |
| `scripts/native_7200s.py` | 命令解析、安全检查与调用，不承载学习算法 |
| `research/<实验编号>/` | 协议和单文件交接；旧入口仅兼容转发 |
| `runs/results/<实验编号>/` | 日志、模型、检查点、评价和图表 |

原有其他 D/S/T 模块及 Python P0–P9 参考保留历史身份，不自动成为当前候选的替代。现有归档索引继续使用 `runs/archive/PATH_INDEX.csv`。

完整检查点绑定源码、配置、二进制和Python类路径。迁移前状态仍须原提交恢复；只读跨版本比较不是跨版本训练许可。模型和生成二进制留本机，源码提交不代表大型数据已备份。
