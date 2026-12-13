# 协同边缘计算 D/S/T 研究工程

**[当前城市 D/S/T 数学模型与算法设计](research/URBAN_DST_MODEL_20261213/AI_RESEARCH_REVIEW.md)**。D 提出适应当前和潜在未来需求的方案，S 在实际生效布局内调度，T 决定保持或采用。当前处于设计和契约核验阶段，尚未接通新的城市联合训练。下表的原生训练命令仍属于旧正式版本。

已移除固定冷启动部署训练、副本密度偏好、四维受限评分和 V6 独立排序网络。旧运行按[恢复索引](docs/RESEARCH_INDEX.md)查阅。[城市物理研究](research/NATIVE7200_CITY_20261212/AI_RESEARCH_REVIEW.md)保留历史边界。

| 要做的事 | 同一入口下的命令 | 使用范围 |
|---|---|---|
| 复核已验收的 7200 秒工程 | `audit-config`、`train`、`resume` | 原生训练配置由 [contract.json](configs/native7200/contract.json) 登记。原 D/S/T 训练仍走此路径 |
| 检查环境 B 的连续物理过程 | `env-b` | [固定环境 B](configs/native7200/environment_b.json)，指定布局与无模型调度。尚未接入联合训练 |

**2026-12-12 Windows 仿真底层工程验收通过。** 两个种子各完成独立 168 GS 和中断恢复的 336 GS，七类 Python P9 与 C++ 逐事件对照通过。见[正式交接和复现命令](research/NATIVE7200_FORMAL_20261212/AI_RESEARCH_REVIEW.md)及[严格验收回执](runs/results/NATIVE7200_FORMAL_20261212/acceptance/gate_1797050890387337000.json)。结论限定于回执对应的构建、配置与测试范围。EXP116 历史研究基准保持不变，训练收敛另行评价。

原训练入口与配置保留开跑时的静态标记 `UNVERIFIED_BACKUP_BLOCKED`，以保持源码身份和检查点兼容。对已交付版本请核对上述回执，重新构建后须重新验收。

## 从这里开始

**环境 B 的固定资源连续验证**使用独立的 `env-b` 子命令和 [固定配置](configs/native7200/environment_b.json)。两条需求共用一套硬件与网络，保留真实队列和动态资源分配。本入口用无模型参考调度与指定的合法布局，只做工程验证。原训练入口与原验收范围保持不变。详见[交接与配对诊断](research/NATIVE7200_ENV_B_CONTINUITY_20261212/AI_RESEARCH_REVIEW.md)。

```powershell
python -B -m scripts.native_7200s env-b --demand-key 20261113 --layout tests/fixtures/native7200/environment_b_layout.json --steps 1 --output runs/results/NATIVE7200_ENV_B_CONTINUITY_20261212/demo
python -B -m scripts.native_7200s env-b --resume runs/results/NATIVE7200_ENV_B_CONTINUITY_20261212/demo --steps 2 --output runs/results/NATIVE7200_ENV_B_CONTINUITY_20261212/demo_resume
```

输出目录必须不存在。可选需求为 20261113 和 20261117。恢复从尾部计分前的断点继续，`--steps` 为追加期数。每期 7200 秒，`periods.csv` 为已结算账本。

所有命令从项目根目录运行，无需将本项目安装为 Python 包：

```powershell
python -B -m scripts.native_7200s --help
python -B -m scripts.native_7200s status
python -B -m scripts.native_7200s audit-config
```

这些命令只用标准库，不编译、不加载模拟器、不推进物理时间。`audit-config` 默认向终端导出参数、来源和单位；加 `--output runs/results/<实验编号>/config.json` 保存新报告。

- [前期结构整理](research/PROJECT_CORE_CONSOLIDATION_20261212/AI_RESEARCH_REVIEW.md)记录六项重构工作和失败记录。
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

`runs/results/NATIVE7200_FINAL_PERF_20261212/tile_build`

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
