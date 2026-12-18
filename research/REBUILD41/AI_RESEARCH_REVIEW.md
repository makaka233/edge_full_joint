# REBUILD41 · Agent-D 远端 Windows 并行长训交接

2026-12-18 · [工程提交 b7d350681b6728c2097b2aada31176630f68ad94](https://github.com/makaka233/edge_full_joint/commit/b7d350681b6728c2097b2aada31176630f68ad94) · [服务器操作手册](REPRODUCTION.md) · [验收协议](PROTOCOL.md) · [配置](../../configs/rebuild41.json)

## 当前进度

已完成工程准备和本机非仿真核验。尚未启动真实训练。负责人在 Windows x64 服务器拉取分支 `rebuild/REBUILD41` 后，先运行 `python -B -m training.deployment remote check --jobs 3`。通过后在同一环境执行 `remote start --jobs 3`。完整命令见[操作手册](REPRODUCTION.md)。原 REBUILD39 历史模型和断点已清理，三条线均从零开始。服务器中断后使用本轮原地恢复流程。

## 运行边界

- 沿用 [REBUILD39](../REBUILD39/PROTOCOL.md) 的模型、短段 A2C、引擎、固定 S、分配器与唯一时延指标。新增的[控制器](../../training/remote.py)启动独立进程，[单线运行器](../../training/remote_line.py)调用原训练核心。每线 24 组共 1008 次更新。只限进程之间并发，单线内部仍为 8 路同步。首两次更新计入正式训练。
- [共享校验](../../training/paired.py)提取已有 R0 映射、断点、结清和配对检查，旧验收脚本仍可导入。每线独立核验训练和 7 个冻结版本及固定 R0。无峰值替换、调参或追加训练。每条线完成与否和每项学习判据分别报告。
- [回传器](../../training/remote_report.py)只写指定 JSON。模型、原始动作、训练状态均保留在服务器。唯一回传文件为 `runs/results/REBUILD41/REBUILD41-analysis.zip`。若发生异常，先用 `remote status` 核实工作进程，再执行 `remote pack` 生成部分结果。上次运行未完成时不要删除原始目录。

## 工程核验与限制

本机使用 Windows x64、Python 3.11.7、Torch 2.11.0+cpu、NumPy 2.4.6。原 5 项 [REBUILD39 合成检查](../../tests/test_rebuild39.py)和 7 项 [REBUILD41 检查](../../tests/test_rebuild41.py)全部通过。旧测试模块的引擎目录临时指向随分支提供的相同二进制。覆盖配置和种子、Windows 锁、零期真实训练器的序列化与版本拒载、模拟恢复流程、外生不配对拒绝、策略行为统计、三线各 1008 条合成更新的完整及部分回传。独立预检同时启动三个子进程，三者均通过 DLL、目录、路由和 R0 读取。工程证据只留在本地 [tests.log](../../runs/results/REBUILD41/engineering/tests.log) 和 [preflight.log](../../runs/results/REBUILD41/engineering/preflight.log)。

这些检查不推进仿真。服务器真实并发吞吐、峰值内存、长训稳定性、实际 ZIP 大小和学习效果均待观察。首次真实跨段恢复由各线前两次更新检验，严禁在服务器擅自清理模型文件。拿到 ZIP 后先核对版本、种子、完成性和配对，再分别判断训练是否有效、扩大预算是否有效、与 R0 是否有竞争力。不要用奖励单独代替实际时延。
