# Windows 使用与当前验收状态

本页说明当前 7200 秒原生候选。所有命令从仓库根目录执行。
当前状态仍为 **UNVERIFIED_BACKUP_BLOCKED**。Windows 已完成原生构建、有限接口测试及单种子降载4GS的连续/恢复配对；完整物理与正式负载验收仍未完成。
详情见[本轮交接](../research/NATIVE_7200S_WINDOWS_VERIFY_20261212/AI_RESEARCH_REVIEW.md)。目录或DLL存在本身不能代替验收。

## 本机已验证的构建

成功且用于物理验证的目录为 `runs/results/NATIVE_7200S_WINDOWS_VERIFY_20261212/build_002/`。
此前中断产物和本轮 build_001 负例均保留，不应误用。通过 `--build-dir` 明确选择构建，只影响子进程，不改变系统设置：

```powershell
python -B -m scripts.native_7200s --build-dir runs/results/NATIVE_7200S_WINDOWS_VERIFY_20261212/build_002 status
```

## 现在可用的零 GS 入口

```powershell
python -B -m scripts.native_7200s --help
python -B -m scripts.native_7200s status
python -B -m scripts.native_7200s audit-config
python -B -m scripts.native_7200s train --help
python -B -m scripts.native_7200s --dry-run train --seeds 13 --steps 2 --output runs/results/MY_EXPERIMENT/trial01
```

这几条命令只使用 Python 标准库，不加载 Torch、NumPy 或 C++ 内核，不安装软件、不编译、不创建实验输出目录。
`status` 显示实际 Git SHA、工作区差异、候选目录、解释器和库文件位置；`--dry-run` 显示准确命令但不执行。
为保证帮助页本身不依赖内核，`train --help` 等子命令帮助也停留在统一入口。具体训练参数见下表与原入口源码。

## 真实动作及用途

| 动作 | 实际委托 | 注意事项 |
|---|---|---|
| `prepare` | 已有构建脚本 | 编译及零到达检查；不自动下载安装依赖，使用新构建目录 |
| `preflight` | `source/scripts/preflight_official.py` | Windows 读取真实总内存和可用内存；未知值不通过；READY仅代表资源阈值 |
| `audit-config` | `source/scripts/audit_config.py` | 标准库静态来源核对；无 DLL、无物理推进，默认仅输出报告 |
| `check` | 候选 `source/tests/` | 含物理回归，**不是零 GS 检查**；不能与本轮入口测试混淆 |
| `smoke` | `source/accelerated/run_formal.py` | 默认 seed13、2 GS、2.5%流量，沿用归档 `run.sh`；仅工程诊断 |
| `train` | 同上 | 新输出路径；需显式 `--output` |
| `resume` | 同上 | 同时显式指定 `--resume` 检查点和 `--output` |
| `train-safe` | `source/scripts/restartable_train.py` | 原 GS 边界分段恢复；不改变训练机制 |
| `evaluate` | `source/accelerated/evaluate_formal.py` | 原单 GS D/S 冻结评价，不能替代 168 GS 的完整 T 评价 |

表中的 `source/` 指 `research/NATIVE_7200S_BACKUP_20261211/source/`。
训练、烟测、续训和评价的输出由入口限制在 `runs/results/<实验编号>/`，并将核验后的绝对路径传给子程序。新训练、烟测和评价拒绝复用已有输出路径；续训由原检查点校验负责。
Windows 编译和测试的默认中间产物位置为 `runs/results/NATIVE_7200S_WINDOWS/`；Linux 原构建脚本仍在候选源码目录生成原生库。编译器/pytest 自定义参数是原工具参数，不能据此声称所有第三方输出都被入口约束。所有环境变量只传给子进程，不更改系统 PATH。
本轮另执行了编译、零GS接口测试和已登记的降载4GS运行/恢复，没有执行候选完整物理测试集。

## 本机环境与已发布适配

2026-12-12 本机实际使用 Python 3.11.7、NumPy 2.4.6、Torch 2.11.0+cpu、SciPy 1.17.1、Zig 0.13.0/C++17完成上述有限验证。全套兼容性未验证。
不需要为阅读状态或命令预览升级 Python、安装 Visual Studio 或启用 WSL。

此前已在 `runs/results/NATIVE_7200S_WINDOWS/toolchain/ziglang/zig.exe` 放置便携编译器；它没有安装到系统 PATH。
Windows 适配曾中途停止，后经用户明确授权完成本轮最小验证并独立发布。主要涉及DLL导出、库路径、构建回执、二进制身份、资源预检和测试路径。
另发现原标量S24推理遗漏已有资源先验，已按BLAS/Python参考的相同公式补回，没有引入新先验或奖励。

本轮推送不包含便携编译器、生成二进制或模型。新克隆须自行准备编译器，再执行构建；不会静默安装。

```powershell
python -B -m scripts.native_7200s --build-dir runs/results/MY_EXPERIMENT/build_001 prepare --cxx runs/results/NATIVE_7200S_WINDOWS/toolchain/ziglang/zig.exe
python -B -m scripts.native_7200s preflight --directory runs/results/MY_EXPERIMENT --output runs/results/MY_EXPERIMENT/preflight.json
```

构建拒绝覆盖既有日志/产物，全部编译与零到达检查成功后才写成功manifest。本机只验证Zig编译器；MSVC/GCC/Clang分支没有实测。
正式负载资源预检实测为NOT_READY：可用内存7.76GiB，小于原8GiB阈值。读数随系统负载变化，资源READY也不等于完整物理/训练验收。

## 最小运行复验与剩余边界

下列命令会实际运行同一组319请求各两遍，共4GS。0.001为明确降载工程设置，使用新的实验目录复验：

```powershell
python -B -m scripts.native_7200s --build-dir runs/results/NATIVE_7200S_WINDOWS_VERIFY_20261212/build_002 train --seeds 13 --steps 2 --traffic-scale 0.001 --arrival-mode source-thinning --advance-chunk-seconds 300 --checkpoint-every 1 --output runs/results/MY_EXPERIMENT/continuous
python -B -m scripts.native_7200s --build-dir runs/results/NATIVE_7200S_WINDOWS_VERIFY_20261212/build_002 train-safe --seeds 13 --steps 2 --traffic-scale 0.001 --arrival-mode source-thinning --advance-chunk-seconds 300 --restart-every 1 --output runs/results/MY_EXPERIMENT/resumed
```

每GS完整推进7200秒，300秒是同一内核的分段调用，不重置队列；末尾按原程序保留1.50001秒尾窗。
每条轨迹S实际更新2次，D/T均0次；不证明D/T物理学习。检查点边界无在途请求，不证明积压状态恢复。
中文原生文件路径、跨编译器状态恢复、正式20req/s长时域表现、七类P9事件配对仍未验证。

检查点依赖源码 SHA、二进制 SHA、Python 类路径与原生序列化。Windows/Linux 之间没有已验证的直接续训承诺；不得关闭身份保护来加载历史检查点。

核心结构精简将检查点和账本提取为同目录模块，详情见[结构精简交接](../research/CORE_STRUCTURE_SIMPLIFY_20261212/AI_RESEARCH_REVIEW.md)。旧检查点在新代码下会被正确拒载；若需恢复上一轮已有训练，请使用其创建提交 `2917796c8a6f96a55c322791b6fc317a296611d1` 对应源码，不编辑旧 manifest。新代码继续使用上述已验证 DLL，但新 Python 运行状态具有新的源码身份。
