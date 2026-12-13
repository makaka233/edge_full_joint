# CORE_REFACTOR_20261213 · 工程交接

**开发入口为根目录 `main.py`。** [执行源码 8f0dc76a3c2a613735cb3522e6eb20380d8c91f7](https://github.com/makaka233/edge_full_joint/tree/8f0dc76a3c2a613735cb3522e6eb20380d8c91f7) 位于 `research/core-refactor-20261213`。交接提交只补充本文与证据。项目以 7200 秒 C++ 核心为基础，未引入城市环境候选或新学习算法。

## 从哪里开始

| 工作 | 位置 |
|---|---|
| 物理环境、服务分段、训练和费用 | [三份 YAML](../../configs)，采用 YAML 1.2 的 JSON 兼容写法，标准库即可审计。训练命令显式参数覆盖默认值 |
| 仿真 | [拓扑](../../simulation/topology.py)、[需求与用户计划](../../simulation/demand.py)、[环境](../../simulation/environment.py)、[费用及系统 Reward](../../simulation/reward.py) |
| 物理实现 | [native](../../simulation/native) 存放 C++、构建、路径、参数读取及完整性校验。清单记录源码和输入哈希，C++ 表由审计核对。修改 YAML 不会自动改写编译表或重签清单 |
| 策略与训练 | [D/S/T](../../agents) 分目录维护。[trainer](../../training/trainer.py) 负责交互与到达期结算，[checkpoint](../../training/checkpoint.py) 负责状态和分段恢复，[evaluation](../../training/evaluation.py) 负责冻结单窗 |
| 方案对比 | [comparison](../../comparison) 保留五方案、八类场景、整服务聚合、确定性调度和静态搜索。S5 分 RAM 与 SSD。原生单窗按用户计划、请求数和负载配对 D/S，不能据此验证逐请求身份或 T |
| 验证 | [测试](../../tests) 内保留物理对照、旧 Python 引擎夹具和验收工具。生产训练不依赖旧研究入口 |

## 已验证的边界

[运行清单、命令与哈希](../../runs/results/CORE_REFACTOR_20261213/layout/verification.json) · [训练原始账本](../../runs/results/CORE_REFACTOR_20261213/layout/train/seed13_raw.csv) · [跨版本对照](../../runs/results/CORE_REFACTOR_20261213/layout/migration.json) · [断点恢复](../../runs/results/CORE_REFACTOR_20261213/layout/resume.json) · [自动分段](../../runs/results/CORE_REFACTOR_20261213/layout/safe.json) · [冻结评价](../../runs/results/CORE_REFACTOR_20261213/layout/eval.json)

- Windows、Python 3.11.7、CPU PyTorch 2.11.0。原 216 项回归保留，加入对比、路径和配置漂移检查后 251 项通过。13 项配置及构建检查通过。三份 C++ 源文件与[已验收版本](https://github.com/makaka233/edge_full_joint/tree/7628556a6660a6668c0272f991610b5229bdc480) 逐字节一致。
- 种子 13，2 GS，2.5% 负载。连续、手动恢复、自动分段三次各处理 7,849 个请求，截尾 0。与[迁移前](https://github.com/makaka233/edge_full_joint/tree/1ed2beb91d80a5e24a059cc43e96106e430318a5) 的原始及工程 CSV 逐字节一致。第 1、2 GS 物理状态一致，模型、优化器、Replay、随机状态经只读类名映射核对。S 更新 2 次，D 和 T 均未到更新点。仅验证工程等价性。
- 计划 911 的四个 D/S 早晚组合各到达 4,038 个请求。迁移前后仅墙钟耗时不同。两套历史 EXP116 表各 36 个环境、两种子、五方案，共 72 组、360 条。按登记表、执行回执及请求指纹复核，配对输出与迁移前一致。没有在新环境执行完整五方案。
- 七类独立 Python/C++ 物理对照共 5,739 次到达、122,693 条比较记录。包括故意过载、截止边界、部署变化、已训练 S 和全状态恢复。过载及截止边界分别保留 1,016 和 827 次超时。两端各自与搬迁前比较，仅排除首行版本标识，事件内容逐字节一致。双种子 168/336 GS 仅重新核验原始存档，未重跑长程。
- 资源预检记录可用内存 3.16 GiB，低于全程预检默认 8 GiB。启动正式任务前用 `python -B main.py preflight --enforce` 复测。静态 `status` 保留旧保守标志，命令不会替代实际验收。

## 复核和恢复

从根目录执行。[README](../../README.md) 包含构建、最小运行和冻结对比。下面在全新目录中测试中断与恢复，保持总训练时域及构建目录不变。

```powershell
$r = 'runs/results/RESTORE_EXAMPLE_01'
python -B main.py train --seeds 13 --steps 2 --stop-after 1 --checkpoint-every 1 --traffic-scale 0.025 --output "$r/split"
python -B main.py resume --seeds 13 --steps 2 --checkpoint-every 1 --traffic-scale 0.025 --resume "$r/split/seed13_checkpoints/gs00001" --output "$r/split"
python -B main.py train-safe --seeds 13 --steps 2 --restart-every 1 --traffic-scale 0.025 --output "$r/safe"
```

本次实际输出目录 `runs/results/CORE_REFACTOR_20261213/layout`。使用便携 Zig，通过 `python -B main.py prepare --build-dir "$r/build"` 构建，后续命令指定该目录。只加载可信检查点。物理对照读取原机 `runs/results/NATIVE7200_FORMAL_20261212/13/formal168_seed13_14/seed13_evaluation.pt`，其 SHA256 见清单。历史输入、轨迹和模型未随源码上传。旧检查点仍需匹配其原提交、依赖和构建恢复，跨版本对照程序不会替换检查点身份。

## 历史恢复

[原目录索引](../../runs/archive/PATH_INDEX.csv) 记录去向。[原工程 6de30fef](https://github.com/makaka233/edge_full_joint/tree/6de30fefb9c07e5faaa3df673ef355b9bb457c7a) 保留跟踪过的历史文件，[EXP116 完整执行版](https://github.com/makaka233/edge_full_joint/tree/493770b9d46f59b79c4936014965fc7beec61e88/comparison) 保留历史物理入口。只读查阅可用 `git show <SHA>:<相对路径>`。

原机 `runs/archive/CORE_REFACTOR_20261213/` 按原路径归档 1,977 个文件，含 `comparison/runs` 下 569 个文件和其中 60 个模型。5,165 个历史运行文件留在原位，已退出本分支跟踪。48 个本地改动另存于归档的 `local-edits/`。切换旧提交前保护好本地同名结果。未跟踪的个人工作区与模型只在原机可用。
