# REBUILD39 · 执行记录与复现边界

本轮使用[源提交 a8c7b0d5878e437e7b7f2bd42fd98941acc1c3b5](https://github.com/makaka233/edge_full_joint/commit/a8c7b0d5878e437e7b7f2bd42fd98941acc1c3b5)，原仓库根目录和 [configs/rebuild39.json](../../configs/rebuild39.json)。版本与种子在 [run.json](../../runs/results/REBUILD39/run.json) 及子目录 manifest.json。原始文件不提交 Git。仅在 Python 环境运行，PyTorch CPU 单线程计算网络，最多 8 路原生仿真。

## 复核输入

- 复制 REBUILD35/engine.dll 至本轮结果目录，SHA-256 为 5fa2ab1a040dea584fa0d4fd62f720f70aadc5bab8925ce842242aec8503898b。
- 读取 REBUILD29/paired-r1/R0.bin，SHA-256 为 7747a80889a48c5441e53e7cc7627d03139b015ba0dec7d4fa4d53d4bcb96bae。
- 回归测试发现 tests/test_rebuild*.py。为避免写旧目录，仅将 test_rebuild35 模块的 ROOT 指向同一引擎的本轮目录。日志在 tests.log。新增合成用例不推进仿真时间。

## 原执行顺序

以下命令说明已经安排的单次运行，禁止在有运行记录的目录重新启动同一训练。验收驱动调用原 training.deployment 对应的 run_prefix，训练、冻结和部署共用部署网络。

```powershell
$env:PYTHONPATH = "$PWD"
python -B -u tests/verify_rebuild39.py pilot
python -B -u tests/verify_rebuild39.py launch
```

pilot 调用两次同一训练入口，分别到累计第 4、8 期。launch 先核验更新 2 的共同断点，再按剩余固定规模继续。launch.txt 记录后台 PID 和启动时间。当前训练版本以 train-r1/checkpoint.pt 的 updates 为准，普通状态文件按两个槽交替保存。先提交采集断点，再做更新，随后提交新权重、优化器、统计窗口与更新编号。如确有意外中断，确认没有运行进程且已有有效试运行后，可在原授权范围内用同一脚本的 resume 入口恢复，禁止重复启动。用户主动停训须另行获准才可恢复。

按 updates 检查 update-NNN.json 及 policy-NNN.pt。若 tick = 4 × updates + 4，表示该段数据已保存、更新未提交。恢复时重用已存记录。每段报告包括参考、成本价值、后继价值、奖励、优势、梯度、权重差与重放误差。每 42 段核对一次自然结清和完整组记录。训练完成后脚本独立检查全部 168 段的版本、计数、窗口、面积和终点。

冻结评估在 eval-000、eval-084、eval-126、eval-168 和 fixed-r0 中分别保存。全部检查通过后写 acceptance.json。status.json 记录阶段，long.log 和 long.err 记录后台输出。未完成时不推断验收结果。
