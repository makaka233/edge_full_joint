# REBUILD181 环境首版交接 · 未完成

## 精简审阅版

新环境可以按种子复现时空迁移、竞争和拓扑变化。第一对从零训练因内存压力而中止。保留失败证据，不能据此比较两组模型。后续全部重新初始化，见 [181B 版协议](../REBUILD181B/PROTOCOL.md)。

## 实施及核对

规则与参考数据见[初始协议](PROTOCOL.md)。[开发分支](https://github.com/makaka233/edge_full_joint/tree/rebuild/REBUILD181) 的物理与训练实现为 f73fad1a，启动训练使用 19fe4ce6cc5c59cf757bfe357804de795e5be65e，物理下界工具在 e625f4f8。冻结新实验的模拟库 SHA256 为 51f22234bbf769e9a7fbf1b4fff7f09d84f83e494f98c88cdef0181845176f14。原版保持开放到达，结清时继续生成不计分的背景请求。

[回归结果](../../runs/results/REBUILD181/regression01/verified.json) 中两期共 1759766 条评分请求，首期积压 191953。从物理边界复制、存盘恢复和重复运行一致。8 个拓扑有至少 6 种非同构结构，8192 条路径通过最短路和流守恒检验，检查见[结构测试](../../tests/test_rebuild181.py)。回归在 181 首版源码上执行，后续同名模块已有独立版本。

## 物理条件对照

冻结原环境 G1 第 64 次更新，统一温度 0.2，在独立的三个场景各运行 12 周期。每个条件完整计分 31868103 条请求，发生严重积压的边界数均为零。[运行证据](../../runs/results/REBUILD181/probe01/summary.json)

| 物理条件 | 全请求时延 ms | 峰值积压 |
|---|---:|---:|
| 原环境 | 223.635 | 45 |
| 迁移和业务变化 | 225.263 | 52 |
| CPU 竞争 | 257.595 | 52 |
| 新拓扑 | 217.143 | 48 |
| 三者叠加 | 253.740 | 60 |

此组时延增加主要来自算力竞争。新拓扑在这三个短场景的均值更快。尚未证明高维学习的必要性。[单流下界核查](../../runs/results/REBUILD181/LB_probecheck/bound.json) 在 181701 上得到计入接入时间后的放松下界 128.004 ms，观察 256.883 ms，不能推断其余 128.880 ms 可以全部消除。

## 失败及版本边界

G1 完成 2 次更新，L1 完成 10 次更新。G1 第三批计算期间申请内存增长至 11056439296 字节，可用物理内存仅约 339 MiB，为保护本机停止 G1，结束不再可配对的同版本 L1。未保存第三批的具体原生事件位置，不能确证是哪条队列导致增长。严重失稳持续接收背景请求所造成的额外资源压力是需要控制的风险。未给未完成轨迹赋奖。验收未通过，未续训。证据包括 [G1 日志](../../runs/results/REBUILD181/G1/updates.jsonl)、[内存记录](../../runs/results/REBUILD181/G1/memory_guard.json)、[L1 日志](../../runs/results/REBUILD181/L1/updates.jsonl)。

## 复现

在上述原分支运行，另取空的输出名。下列命令不复现内存故障，不建议在有限内存上重复该版极端负载。探针要求具备 REBUILD180 的本地原始权重。模拟器从当前版本的 C++ 源码编译。

```powershell
python -B -m training.deployment verify181 --run regression_replay --seed 18100121
python -B -m unittest discover -s tests -p "test_rebuild18*.py"
python -B -m training.deployment evaluate181 --run probe_replay --source G1 --reference --step 64 --seeds 181701 181702 181703 --modes 0 1 2 4 7 --periods 12 --temp 0.2 --workers 3
```
