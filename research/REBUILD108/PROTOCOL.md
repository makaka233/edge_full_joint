# REBUILD108 · 参数清单的范围与复核

[起点 4b31acbb](https://github.com/makaka233/edge_full_joint/commit/4b31acbbb2bd16592985926c8f2ad1da1e821516) · [参数清单](AI_RESEARCH_REVIEW.md) · [只读核查](../../tests/report_rebuild108.py)

只整理当前部署研究所用的物理系统、外生请求、临时调度、决策接口和评价口径。不进入下一项算法设计，不改运行入口，不创建环境，不推进仿真，不运行模型。不采用历史部署算法或其产物。业务名称与图像规格仅沿用早期业务目录的语义说明，运行参数以当前源码、原版动态链接库及已保存的资源记录为准。

1. 在本机先验明 `tests/fixtures/rebuild62/engine.dll` 文件散列，只读 `rebuild04_catalog`、`rebuild32_routes` 和 `fast_paths`。对照当前启用的编译分支，逐项检查 CPU 标称能力、阶段需求和带宽。对每对起终点核对有序链路与路径成员、连接性、每 Mbit 无竞争传输时间。CSV 是固定参数表，换行统一成 LF 后逐字比对。
2. 从 `simulation/native/demand.hpp` 核对基准人口、偏好、设备、到达率。对照 `resource_profile.hpp` 检查首帧 CPU、内存、存储、数据倍率、计算强度倍率以及各阶段的实际输入和工作量。读取本机 94、97、103 的运行清单，旧四个场景重复项只算一次。对照源代码核对动态更新、调度、共享、计时、停止与观察接口。没有用静态核查声称所有随机过程已经重新实测。
3. Windows x64，原项目根目录，Python、NumPy 和 Git。保留断言及 `runs/results/REBUILD94/r1/manifest.json`、`runs/results/REBUILD97/r2/manifest.json`、`runs/results/REBUILD103/r1/manifest.json`。原始运行材料不上载。

```powershell
New-Item -ItemType Directory -Force runs/results/REBUILD108 | Out-Null
python -B tests/report_rebuild108.py | Set-Content -Encoding ascii runs/results/REBUILD108/recheck.json
```

正式输出为 `runs/results/REBUILD108/r1-offline.json`。`analysis_sha`、`source`、`manifests`、`engine_sha`、`csv_hashes` 分别记录执行提交、源码、旧清单、引擎和两张表的 SHA。更换执行版本后去掉顶层 `analysis_sha` 比较 JSON。源文件换行差异会改变对应文件散列。
