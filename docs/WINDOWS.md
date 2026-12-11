# Windows 使用与验收边界

当前活动实现位于 `edge_d/native7200.py`、`edge_s/native7200.py` 和 `edge_joint/native7200/`。所有命令均从项目根目录执行，日常入口统一为 `python -B -m scripts.native_7200s`。

本轮结构重构已完成 Windows 构建、相关回归、迁移前后配对和同版本断点恢复验证；**完整物理验收仍为 UNVERIFIED_BACKUP_BLOCKED**。工程通过不代表正式负载、长期训练或三模块学习效果通过。详见[本轮交接](../research/PROJECT_CORE_CONSOLIDATION_20261212/AI_RESEARCH_REVIEW.md)。

## 先确认版本与配置

```powershell
python -B -m scripts.native_7200s --help
python -B -m scripts.native_7200s status
python -B -m scripts.native_7200s audit-config
python -B -m scripts.native_7200s --dry-run train --seeds 13 --steps 2 --output runs/results/MY_EXPERIMENT/trial01
```

以上使用标准库，不加载物理内核或推进时间；不安装软件、不修改系统设置。带 `--output` 的配置导出会写新报告。统一入口的子命令 `--help` 停留在入口层；具体委托模块和参数见下表、[当前架构](CURRENT_ARCHITECTURE.md)及模块源码。

`status` 列出 Git 身份、工作区差异和实际构建路径；“文件存在”不等于验证通过。`audit-config` 核验权威配置登记、实际 Python/C++ 参数与已知表示差异；显式提供 `--build-dir` 时，还核验构建回执和 DLL/EXE 哈希。

## 本机已验证的构建

本轮成功构建为 `runs/results/PROJECT_CORE_CONSOLIDATION_20261212/build_001/`，使用已有便携 Zig 0.13.0、C++17 和标量推理，生成 `fast_exact.dll` 与 `native_exact.exe`。未安装编译器或修改系统 PATH。目录名必须连同实验编号理解；其他轮次的 `build_001` 不代表本次成功产物。

```powershell
python -B -m scripts.native_7200s --build-dir runs/results/PROJECT_CORE_CONSOLIDATION_20261212/build_001 audit-config
```

新克隆不包含编译器、DLL/EXE 或模型。已有本机便携编译器路径为 `runs/results/NATIVE_7200S_WINDOWS/toolchain/ziglang/zig.exe`。需要重新构建时，使用新目录：

```powershell
python -B -m scripts.native_7200s --build-dir runs/results/MY_EXPERIMENT/build_001 prepare --cxx runs/results/NATIVE_7200S_WINDOWS/toolchain/ziglang/zig.exe
python -B -m scripts.native_7200s preflight --directory runs/results/MY_EXPERIMENT --output runs/results/MY_EXPERIMENT/preflight.json
```

未指定构建目录时，默认使用 `runs/results/NATIVE7200_BUILD/`；也可通过进程环境变量 `FAST_NATIVE_BUILD_DIR` 选择。优先使用显式 `--build-dir`，避免误用历史二进制。构建拒绝覆盖已有产物，完成编译和零到达守恒检查后才写成功回执。当前本机实测编译器为 Zig；MSVC/GCC/Clang 及 Linux 可选 BLAS 构建分支未在本轮实测。

资源预检读取实际内存和磁盘，不接受未知值；READY 仅表示资源阈值满足。旧报告中的可用内存读数是当时快照，正式运行前应重新执行预检。

## 命令与职责

| 命令 | 委托模块或目录 | 边界 |
|---|---|---|
| `prepare` | `edge_joint.native7200.build_native` | 构建及零到达检查；不下载依赖 |
| `preflight` | `edge_joint.native7200.preflight_official` | 资源检查，不是物理验收 |
| `audit-config` | `edge_joint.native7200.configuration` | 参数、来源、单位及可选二进制核验 |
| `check` | `tests/native7200/` | 包含真实物理回归，不是零 GS 检查 |
| `train`、`resume` | `edge_joint.native7200.run_formal` | 原训练流；新训练使用新输出目录 |
| `train-safe` | `edge_joint.native7200.restartable_train` | 原 GS 边界保存、退出和恢复 |
| `smoke` | `edge_joint.native7200.run_formal` | 默认 2 GS、2.5% 流量；不是本轮的 0.1% 配对设置 |
| `evaluate` | `edge_joint.native7200.evaluate_formal` | 原固定 D/S 单 GS 评价；不替代完整 T 长轨迹评价 |

运行、恢复和评价均需显式 `--output runs/results/<实验编号>/...`。入口拒绝将这些输出写到项目结果目录之外；新训练、烟测、评价和配置导出拒绝复用已有目标。构建参数和 pytest 自定义参数仍遵循对应工具语义，不能将入口保护解释为对任意第三方参数的全局沙箱。

## 复验已完成的最小运行

以下命令会实际执行物理仿真，必须使用尚不存在的输出目录：

```powershell
python -B -m scripts.native_7200s --build-dir runs/results/PROJECT_CORE_CONSOLIDATION_20261212/build_001 train --seeds 13 --steps 2 --traffic-scale 0.001 --arrival-mode source-thinning --advance-chunk-seconds 300 --checkpoint-every 1 --output runs/results/MY_EXPERIMENT/continuous
python -B -m scripts.native_7200s --build-dir runs/results/PROJECT_CORE_CONSOLIDATION_20261212/build_001 train-safe --seeds 13 --steps 2 --traffic-scale 0.001 --arrival-mode source-thinning --advance-chunk-seconds 300 --restart-every 1 --output runs/results/MY_EXPERIMENT/resumed
```

每条轨迹 2 GS、319 个请求；两条合计 4 个训练物理 GS、638 次请求执行。每 GS 推进 7200 秒，300 秒仅为内核调用分块，保留原队列；终末保留 1.50001 秒尾窗。两条轨迹各有 2 次 S 更新，D/T 均无更新。这是保存、恢复和行为一致性验证，不能据此证明 D/T 学习或正式负载承载能力。

仅对本机可信检查点执行只读配对：

```powershell
python -B -m edge_joint.native7200.validation.compare_resume runs/results/MY_EXPERIMENT/continuous runs/results/MY_EXPERIMENT/resumed --seed 13 --checkpoints --output runs/results/MY_EXPERIMENT/resume_comparison.json
```

本轮原始 CSV、布局、物理检查点逐字节一致；网络、优化器、Replay 和随机状态逐值一致。独立保存的 PyTorch ZIP 字节可不同，比较器核对其实际内容。前后迁移比较另由 `validation.compare_migration` 对明确旧类名进行只读映射；该映射不参与训练恢复。

单 GS 评价入口也已用独立 seed911 实测：

```powershell
python -B -m scripts.native_7200s --build-dir runs/results/PROJECT_CORE_CONSOLIDATION_20261212/build_001 evaluate --checkpoint runs/results/MY_EXPERIMENT/continuous/seed13_evaluation.pt --eval-seeds 911 --d late --s late --rate 0.001 --output runs/results/MY_EXPERIMENT/evaluation.json
```

本轮实际评价 163 个请求、零截尾，完成及惩罚 E2E 约 283.318 ms；仅证明原评价入口能执行，不是性能对比结论。

## 回归与恢复边界

本轮相关测试合计 **200 项通过**：原一次完整执行 196 项，新增迁移边界测试 4 项；未删除或跳过失败项。完整执行包含原候选物理回归，不是只做导入测试。原始日志和失败尝试保留在本轮结果目录。复验当前全部相关测试：

```powershell
python -B -m scripts.native_7200s --build-dir runs/results/PROJECT_CORE_CONSOLIDATION_20261212/build_001 check tests/test_native_entry.py tests/test_native_platform.py
```

测试中的短物理回归包括在途状态恢复；本轮学习检查点的 GS 边界队列为空，二者不能合并表述为“积压学习状态完整恢复已经通过”。

手工恢复中断运行时，使用 `resume --resume <原检查点目录> --output <原运行目录>`，并保持原 seed、总 steps、需求模式、流量、调用分块和其他运行身份。仅换成 `resume` 不会允许改变检查点的原计划总周期数。优先使用 `train-safe` 自动执行原定计划内的分段恢复。

检查点绑定源码、配置、二进制和 Python 类路径。**迁移前的完整训练检查点必须在其创建提交恢复，不能修改旧 manifest 或关闭身份检查强行加载。** Windows/Linux、跨编译器和跨源码版本直接续训均没有本轮等价保证。只读比较成功不等于旧状态可在新代码继续训练。

本轮环境沿用 Python 3.11.7、NumPy 2.4.6、Torch 2.11.0+cpu、SciPy 1.17.1。未执行正式 168/336 GS 验收、正式负载长训或完整七类 P9 事件验收；中文原生文件路径也未单独验收。后续维护规则见[维护约束](MAINTENANCE.md)。
