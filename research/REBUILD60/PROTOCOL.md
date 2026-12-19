# REBUILD60　高效连续时间引擎与全网验收协议

2026-12-19 · [理论与规则](../REBUILD59/PROTOCOL.md) · [引擎与工程验收提交 cfcf593e](https://github.com/makaka233/edge_full_joint/commit/cfcf593e8baaaa94ab5d5233c614a71b42de05da)

## 范围

在 REBUILD58 开放环境上增加 REBUILD60 独立构建。初始阶段 CPU 工作量为 W Gcycles，初始单跳有线输入为 D Mbit，固定权重分别为 0.2654208/(W+0.2654208)、1/√D。每次实际分配按活跃权重归一化。无线按相同权重均分。保留 32 节点、104 条有向链路、原需求和资源帧、固定 S、真实在途、面积及持续高积压判据、背景竞争和自然尾段。无训练、调参、部署筛选或额外干预。

[队列](../../simulation/native/virtual_queue.hpp)保存稠密任务表、两个索引堆和补偿累计量。按虚拟标记预测物理时刻，按时间和绝对剩余量两容差的并集取出同批任务，按任务编号回调。全局到达堆与可替换的资源完成预测分离。固定 S、部署观测按守恒总量查询。保留低频历史分箱、独立逐项审计与断点读写。每个普通队列事件维护开销为对数级，批量完成另计。新队列、逐项版和旧版断点分别隔离。

## 工程门槛

1. C++ 独立逐项积分测试按每项原始需求计算速率和下一时刻，检查任务编号、权重、剩余量、总量和完成时间，容差 1e-8 × max(1, 参照绝对值)。覆盖容量变化、队列增长和排空、双容差、同刻顺序、预测替换及原风险时钟。
2. REBUILD60_REFERENCE 逐任务更新剩余量、速率并线性搜索完成项，检查直接预测与标记预测的差不超过 1e-6 × max(1, 直接预测秒数)。两版共享标记舍入时刻、守恒负载查询和事件日历，避免长链路浮点扰动。它测量队列实现开销，含逐项参照检查成本。独立数值参照另由第 1 项承担。
3. 固定种子 31000000 先扩容 R0 后 R1，两期及自然结清，新版恢复第 1 期断点后再算第 2 期。旧版和逐项版必须拒绝该断点。另从原 REBUILD58 的第 0、4、6 路分别取前 4、5、6 期已记录动作，环境窗口 168，首次风险停算即保留。每组两版交替先后，四组并发。逐期对比请求指纹、各类完成时延、计分面积、在途、资源帧、风险状态、资源审计和可读取的观测。时延不含读盘与统计检查。程序断言必须开启。
4. 35 个实际计分期含恢复，额外尾段不计。授权上限为 64 个计分期，未用额度不得转为训练或补选。计时以合成程序和工程回放墙钟为准。核实通过及 DLL 哈希后启动一次正式验收。

## 正式全网对照

- 先取 31000000 起步长 16 的前 4 个种子和扩容 R0～R3，各 4 个两小时计分期。顺序为 REBUILD58 原规则、新规则、仅 CPU 均分、仅有线均分、两者均分。16 组共最多 320 期，固定部署与外生流，调度按实际状态作出选择。分别用单项均分对新规则及两者均分对单项优化衡量边际贡献。
- 随后同一起点与步长共 8 种子，每条各跑 4 张固定布局 × 168 期。按每期在途面积增量最小选诊断标签，同分取较小编号。末期含自然结清。提前停算的残段和其后的缺失期没有可比成本，不能参与该期选择。若某期没有任何完整记录，不拼接虚构轨迹，保留缺失。能构成完整计划时从头连续执行一次，跨期保留在途。仅四条固定和动态都结清才报告相对最强固定收益。事后诊断不能作为智能体动作或全局优化上界。长窗最多 6720 期。
- 采用原 [Environment DLL 入口](../../training/environment.py) 与 [REBUILD51 布局构建和审计](../../tests/verify_rebuild51.py)。最多八路，共计最多 7104 个计分期，另计自然结清。仿真预算共 7200 秒，正式预算扣除合成与工程回放时间。到时不再派发新周期，在途原生调用可能超时。保留全部失败和未结束记录，不重抽、不补跑。只有自然结清才报告平均时延（总时延/总请求），风险停算、行政未完成及未启动分列。每个样本独立报告，百分比按基准时延计算。跨样本合并时以总计分请求数加权。
- [系统清单](../../runs/results/REBUILD60/system/manifest.json)记录源码提交、二进制与布局哈希、种子、截止时间和进程。原始轨迹按种子和标签写入 JSONL，每行保留时间、分业务、时延构成、在途、完成数、风险和审计。自然结束或截止后核对 end.json、summary.json 和标准错误。汇总文件存在不代表配对完整。

## 构建与复核

仅在新的空结果目录、重新获准后复现。现有结果不能覆盖或重复启动。依赖历史 REBUILD51、REBUILD58 的本地 DLL、REBUILD58 清单和上述已存动作。原始依赖不上传。Windows PowerShell 项目根目录，Python 3.11，Zig 0.13。各命令成功后再继续。

```powershell
$res="runs/results/REBUILD60"
$zig=".\runs\results\NATIVE_7200S_WINDOWS\toolchain\ziglang\zig.exe"
$env:ZIG_LOCAL_CACHE_DIR="$PWD/$res/zig-local"
$env:ZIG_GLOBAL_CACHE_DIR="$PWD/$res/zig-global"
$flags=@("-std=c++17","-O2","-DREBUILD25_ACCEPTANCE","-DREBUILD29_ACCEPTANCE","-DREBUILD30_ACCEPTANCE","-DREBUILD47_CAPACITY","-DREBUILD51_OPEN","-DREBUILD58","-DREBUILD60")
New-Item -ItemType Directory -Path $res
& $zig c++ @flags -shared simulation/native/native_api.cpp -o "$res/engine.dll"
& $zig c++ @flags -DREBUILD60_REFERENCE -shared simulation/native/native_api.cpp -o "$res/reference.dll"
& $zig c++ @flags tests/rebuild60_queue.cpp -o "$res/queue.exe"
& $zig c++ @flags tests/rebuild58_risk.cpp -o "$res/risk.exe"
$res="runs/results/REBUILD60"
$started=Get-Date
& "$res/queue.exe"
$q=$LASTEXITCODE
& "$res/risk.exe"
$r=$LASTEXITCODE
$seconds=((Get-Date)-$started).TotalSeconds
"$q $r $seconds" | Add-Content "$res/synthetic.txt" -Encoding ascii
Get-Content "$res/synthetic.txt"
if ($q -ne 0 -or $r -ne 0){exit 1}
$env:PYTHONPATH="$PWD"
python -B -u tests/verify_rebuild60.py
python -B -u tests/accept_rebuild60.py
```

本机正式执行使用隐藏进程，重定向至结果目录内 system.log 和 system.err。所有模型、二进制、断点、日志和运行记录仅留本地。
