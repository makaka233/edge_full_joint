# REBUILD14 · 多业务交叉资源竞争配对验证

## 运行前约定

沿用 [REBUILD13](../REBUILD13/PROTOCOL.md) 和 [REBUILD12](../REBUILD12/PROTOCOL.md) 的 16 条日轨迹和两条自然周，既有 12 项物理定义、单并发需求、链路、路由、固定 S、资源分配器与平均请求完成时延目标不变。仅换资源参数及存档版本。未训练，不向策略提供布局。既有轨迹用于选定参数，属于情景复核，不能外推事件概率。

节点及阶段均从 1 起算。节点 19、25 的 CPU/RAM 分别变为 14/20、10/24，节点 17、9 的 RAM 变为 24、20。节点 13、20 的 SSD 变为 128，节点 17、26 的 SSD 变为 256。CPU、RAM、SSD 合计 384 Gcycles/s、704 GiB、4608 GiB。S5 阶段 14、S6 阶段 16、S7 阶段 19 的 RAM/SSD 分别为 23/160、23/2、14/160 GiB。仅为仿真设定。分别有 7、10、8 个节点容纳相应阶段，并集 11 个，不设额外限制。

## 冻结的六张矩阵

[验收脚本](../../tests/verify_rebuild14.py) 的 COMMON 固定其余 19 阶段。下表各行以 2/4/4 为基础，将末列节点分别分配给 S6、S7、S5，依此命名为 S6a、S7a、S5a、S6b、S7b、S5b。每张 92 份副本。同组选址任意两张仅在一个节点的两个二元位置不同。

| 选址 | S5 阶段 14 | S6 阶段 16 | S7 阶段 19 | 竞争节点 |
|---|---|---|---|---|
| a | 3、17 | 13、18、20、25 | 8、11、26、30 | 23 |
| b | 17、18 | 13、20、23、25 | 3、8、26、30 | 11 |

## 指标与上限

- 所有布局先固定。按 16 日前四小时总在途面积除以实际到达数选择共同起点，平手按上述命名顺序。日轨迹第 8 小时从同一断点分别换入另五张，保留跨界工作，保持分支沿用原固定记录。周轨迹仅固定。检查恢复、外生指纹、请求与在途面积守恒和自然结清。
- 全天及周按完整结清时延之和除以实际请求数之和。区间用在途面积差除以新增请求数，尾段归末段。比较前后首位、同组选址的相对优势、各业务时延与吞吐、在途与尾段。报告所有正收益。持续收益要求后 16 小时改善至少 5%，连续四个四小时段均改善，且完整全天平均时延也改善。另比较最强固定对照及逐段事后选优差距。仅局部反转不证明动态部署价值，需要可重复的实际收益、领先者变化、自然周也有调整空间，且无严重断崖。
- 8 路，1152 个日固定周期、1008 个周固定周期、640 个切换周期，合计 2800 个两小时计分周期，188 个终点各至多一个自然尾段。仿真 3900 秒在周期边界停止，保留未完成记录。只运行一次，不按结果更换布局或调整参数。原始文件仅放在 `runs/results/REBUILD14/`。

## 复现记录

上文在[运行提交 481fbe8c0c9a1a933b1b43dc5d611b9ea8080325](https://github.com/makaka233/edge_full_joint/commit/481fbe8c0c9a1a933b1b43dc5d611b9ea8080325)中冻结。Windows x64、Zig 0.13.0、Python 3.11.7、NumPy 2.4.6、PyTorch 2.11.0+cpu。保持断言开启。在同一项目根目录调用现有 native_api 引擎。依赖本地 REBUILD12 的 engine.dll、REBUILD13/paired-r1 下的 manifest.json、status.json、201520-CU.state 和对应 .demand。离线比对外生指纹还需要该目录中 18 份 CU 的 JSONL。原始文件不上传。

下列命令记录首次运行。验证程序拒绝覆盖已有的 paired-r1，当前轮次没有重跑额度。

```powershell
$res = "runs/results/REBUILD14"
$zig = ".\runs\results\NATIVE_7200S_WINDOWS\toolchain\ziglang\zig.exe"
New-Item -ItemType Directory -Path $res -ErrorAction Stop
$env:ZIG_LOCAL_CACHE_DIR = "$PWD/$res/zig-local"
$env:ZIG_GLOBAL_CACHE_DIR = "$PWD/$res/zig-global"
& $zig c++ -std=c++17 -O2 -shared simulation/native/native_api.cpp -o "$res/engine.dll" 2> "$res/build.log"
python -B -u tests/verify_rebuild14.py | Tee-Object -FilePath runs/results/REBUILD14/run.log
```

在已有完整记录的条件下，仅执行 `python -B tests/analyze_rebuild14.py` 即可离线复核并写入 `paired-r1/analysis.json`。脚本读取运行时 DLL 的目录数据，校验其 SHA-256 与矩阵内容，不推进环境。核对逐期外生指纹、前缀和恢复点后按原协议统计，切换分支的首行只用作核对，计数扣除共享前缀。
