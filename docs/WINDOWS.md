# Windows 使用与当前验收状态

本页说明当前 7200 秒原生候选。所有命令从仓库根目录执行。
当前状态为 **UNVERIFIED_BACKUP_BLOCKED**，Windows 编译、加载、物理回归和恢复验收尚未完成。
目录存在、DLL 存在或 Python 语法通过，都不能代替这些验收。

## 现在可用的零 GS 入口

```powershell
python -B -m scripts.native_7200s --help
python -B -m scripts.native_7200s status
python -B -m scripts.native_7200s train --help
python -B -m scripts.native_7200s --dry-run train --seeds 13 --steps 2 --output runs/results/MY_EXPERIMENT/trial01
```

这几条命令只使用 Python 标准库，不加载 Torch、NumPy 或 C++ 内核，不安装软件、不编译、不创建实验输出目录。
`status` 显示实际 Git SHA、工作区差异、候选目录、解释器和库文件位置；`--dry-run` 显示准确命令但不执行。
为保证帮助页本身不依赖内核，`train --help` 等子命令帮助也停留在统一入口。具体训练参数见下表与原入口源码。

## 真实动作及用途

| 动作 | 实际委托 | 注意事项 |
|---|---|---|
| `prepare` | 已有构建脚本 | 编译，不自动下载安装依赖；Windows 适配仍待独立验证 |
| `preflight` | `source/scripts/preflight_official.py` | Windows 实际调用明确报未支持，防止旧 Linux 检查误报 READY；可用 `--dry-run` 查看委托 |
| `check` | 候选 `source/tests/` | 含物理回归，**不是零 GS 检查**；不能与本轮入口测试混淆 |
| `smoke` | `source/accelerated/run_formal.py` | 默认 seed13、2 GS、2.5%流量，沿用归档 `run.sh`；仅工程诊断 |
| `train` | 同上 | 新输出路径；需显式 `--output` |
| `resume` | 同上 | 同时显式指定 `--resume` 检查点和 `--output` |
| `train-safe` | `source/scripts/restartable_train.py` | 原 GS 边界分段恢复；不改变训练机制 |
| `evaluate` | `source/accelerated/evaluate_formal.py` | 原单 GS D/S 冻结评价，不能替代 168 GS 的完整 T 评价 |

表中的 `source/` 指 `research/NATIVE_7200S_BACKUP_20261211/source/`。
训练、烟测、续训和评价的输出由入口限制在 `runs/results/<实验编号>/`，并将核验后的绝对路径传给子程序。新训练、烟测和评价拒绝复用已有输出路径；续训由原检查点校验负责。
Windows 编译和测试的默认中间产物位置为 `runs/results/NATIVE_7200S_WINDOWS/`；Linux 原构建脚本仍在候选源码目录生成原生库。编译器/pytest 自定义参数是原工具参数，不能据此声称所有第三方输出都被入口约束。所有环境变量只传给子进程，不更改系统 PATH。
本轮只验证前三类零执行调用，没有执行表中的真实动作。

## 本机已有环境与未提交适配

2026-12-12 先前核查发现本机 Python 3.11.7 及主要研究依赖已存在。当前入口自身已在该解释器运行；不能据此宣称整个候选已支持此版本。
不需要为阅读状态或命令预览升级 Python、安装 Visual Studio 或启用 WSL。

此前已在 `runs/results/NATIVE_7200S_WINDOWS/toolchain/ziglang/zig.exe` 放置便携编译器；它没有安装到系统 PATH。
Windows 适配中途停止，修改仍保留于本机工作区，**本轮整理提交不包含这些未完成改动**。
主要涉及 DLL 导出、库路径、构建脚本、二进制身份、资源预检和测试程序路径。
因此，同一提交的新克隆与带有这些未提交改动的本机并不等价。`status` 会显示这种差异。

本轮推送不包含便携编译器、生成二进制或模型。新克隆在 Windows 执行 `prepare` 时，如无构建适配，会明确提示缺失；不会静默安装或假称成功。

## 后续运行验证顺序（尚未执行）

1. 单独审阅 Windows 适配，完成 C++ 构建和 DLL 加载；保留 Linux 入口。
2. 从原 ZIP 恢复并校验必要的回归输入，运行物理与学习接口测试；保留失败记录。
3. 预登记一次连续运行与同条件断点恢复的极小工程预算，再比较请求身份、动作、费用、Reward 和状态。
4. 完成这些检查后再讨论正式负载，不能把短烟测当作七类物理配对或双种子 168/336 GS 完整验收。

检查点依赖源码 SHA、二进制 SHA、Python 类路径与原生序列化。Windows/Linux 之间没有已验证的直接续训承诺；不得关闭身份保护来加载历史检查点。
