# REBUILD138　关键位置研究范围

基线 `3e0703f4dfa260ffe3664a1be75c349ba0e707f5`。分开记录已经取得的证据和需要新增实验才能判定的假设。项目既有约定见 [79](../REBUILD79/AI_RESEARCH_REVIEW.md) 和 [84](../REBUILD84/PROTOCOL.md)。

## 现有证据复核

- 从项目根目录运行 `python -B tests/report_rebuild138_archive.py`，仅使用完整 137 存档。先核对 543 个 JSON、PT 的合并摘要。按同一场景起图与四次交换逐对复核请求、首帧、变化位置、严重类别、回报和五个时点已存的模型输出，生成 [ARCHIVE.md](ARCHIVE.md)。不加载权重、不调用环境、不训练。
- 检查四个交换的阶段图与节点图是否有环。只对固定场景的自由潜变量作表示能力证明，不把事后可构造的分数当成模型输出。核算第 15 行和跨严重状态样本是看到上一轮反例后的探索性分析。完整报告 22 行，不视为事前指定的独立显著性检验。
- 比较以场景为独立单位。A 与四个 B 共用一个 A 的测量。A 和 B 均走满时按到达数汇总分摊时延，按完成数汇总已完成时延。风险停算另报，不填补截断后时延。严重沿用风险停算或走满时分摊至少十秒。低时延子集限定两方均走满且分摊各低于一秒。全体和子集分别解释。

## 拟议实证判据

以下内容是事前设计，执行状态以本轮交接和实际记录为准。

1. **可观测性。** 复用 137 的 96 个检验起点，保留各自五张图、资源帧、路由、首装状态及调度。先重放原流，再为每处生成三条新需求流，需求流内部五图同源。输入给策略的可见信息必须逐项相同。若排序翻转，证明该观测下某些未来实现无法精确排序。按每个状态四次实测中多数方向所占比例估算样本内选快率上限，另报始终选同一动作与逐条事后选优的按请求差额。样本内上限对条件分布推断有乐观偏差，四条流相同也不证明确定性。
2. **物理过程。** 隔离库读取阶段实际派发、CPU 和有向链路的驻留时间、忙碌时间及并发共享时间，检查守恒与原流一致性。驻留减忙碌是因共享额外消耗的请求时间，不能解释为移除竞争的反事实收益。先查四对旧反例，再统一检查完整样本，避免只解释顺利的个例。派发和负载只供事后说明。
3. **可表达性。** 在同一 GATv2 编码器上对比 137 八维原回报读出与保留阶段节点表示的共享读出。后一种从每个位置的 16 维表示直接计算该位置分数。参考 A 和 B 分开检查。固定训练输入、动作、反馈、初始化编号、遍数和检验随机数，避免把新信息和网络结构混在一起。读出改变也会改变参数量、尺度与优化路径。
4. **可学习性。** 复用 137 的 384 个训练场景及 1536 个实测对，冻结的旧权重不再训练。新读出两次初始化各 384 批，原始两动作回报差，无人工标签。另取 96 个此前未用于研究的场景，每处 5 图，成对检查两种模型、两次初始化。不能用重放的四个反例作为独立检验。记录均衡判对率、选快概率、请求加权的完成均值和分摊均值、停算和严重，分开比较真实一次抽样和期望，逐次删除一个完整场景。只有两次初始化都改善、失败不增、场景胜多于负、收益不依赖单场景，才支持稳定改善。两小时研究不替代长期验收。

拟用原主入口和隔离编译，仅新增需求流配对与被动核查。不变更默认物理、调度、奖励、Agent-D 或部署时机。最多 2420 次两小时推进、768 次策略更新、40000 次前向、16 路、55 分钟、600 MB。风险停该支，复现、合法性、概率、配对或守恒失败停止扩样。

## 执行前补充

项目负责人要求继续完成第一阶段并允许较高预算。保留原主检验 96 个新场景，追加三组各 96 个连续新编号来检查罕见事件和结论复现。前 96 单列，追加 288 与合并 384 另列。四组固定在任何新测量之前。旧流 96×4×5，新流 384×5，共 3840 次，上限 3860 次推进，其余 768 次更新、40000 次前向、16 路、55 分钟运行、600 MB 上限不变。计时合并测量和训练程序，不计编译和文档工作。

复现 137791001–096 的所有五图，需求重复号 1 至 3 的种子为 138000000 加重复号乘 100000 加场景偏移乘 100，资源种子保持原编号。新检验 138791001–384。计数采用 95 的派发和驻留、25 的忙碌与共享，另记各阶段实际进入有向链路的次数和无线驻留，用三类驻留之和核对已发生时延。对比原流指纹与测量逐项一致。新增数据不训练。

直接读出沿用 137 同编号 GATv2 初值和优化，末层为共享的 16 到 1 线性映射、无偏置、零初始化，经 2 tanh(x/2) 有界化。只对 137 已存训练对求原回报期望梯度，初始和末批核验，旧八维复读存档。检验以两种输入各半和同随机数单次抽样分别对照。优先判全样本稳定改善，其次记录普通样本差异。预先固定两种读出和末批，不按旧反例或新检验结果修改模型。

## 复核及隔离构建说明

以下为实际运行补记，不改变上述判断条件。原入口在同一检出中，依赖 121 精确库、133 起图模型和 137 完整归档。Windows x64、Zig 0.13.0、CPU 双精度。已经存在数据时只运行离线复核。未上传 DLL、缓存、原始记录或权重。

```powershell
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:PYTHONIOENCODING='utf-8'
python -B tests/report_rebuild138_archive.py
python -B tests/report_rebuild138_physics.py
python -B tests/report_rebuild138.py
python -B tests/plot_rebuild138.py
python -B -m unittest discover -s tests -p "test_rebuild1[23]*.py"
```

全新执行需在本轮目录尚无实验结果时使用下列命令。保留同一组 Python 环境变量。实际执行中 fit 在原流全部核对通过后与替换流并行，15 个仿真线程和 1 个训练进程。也可依次运行。统计运行耗时按三段程序计时合计，重叠部分保守计两次。

```powershell
New-Item -ItemType Directory -Force -Path runs/results/REBUILD138 | Out-Null
$res="runs/results/REBUILD138"
$zig=".\runs\results\NATIVE_7200S_WINDOWS\toolchain\ziglang\zig.exe"
$env:ZIG_LOCAL_CACHE_DIR="$PWD/$res/zig-local"
$env:ZIG_GLOBAL_CACHE_DIR="$PWD/$res/zig-global"
$env:TEMP="$PWD\runs\results\REBUILD138"
$env:TMP=$env:TEMP
$flags=@("-std=c++17","-O2","-DREBUILD25_ACCEPTANCE","-DREBUILD29_ACCEPTANCE","-DREBUILD30_ACCEPTANCE","-DREBUILD47_CAPACITY","-DREBUILD51_OPEN","-DREBUILD58","-DREBUILD60","-DREBUILD61","-DREBUILD110","-DREBUILD111","-DREBUILD120_EXCEPTION","-DREBUILD121_AUDIT","-DREBUILD121_EXACT","-DREBUILD95_AUDIT","-DREBUILD138_AUDIT")
& $zig version
& $zig c++ @flags -shared simulation/native/native_api.cpp -o "$res/observed.dll" 2> "$res/build.log"
if ($LASTEXITCODE -ne 0) {Get-Content "$res/build.log" -Tail 16;exit 1}
Get-FileHash "$res/observed.dll" | Format-List Hash
python -B -u -m training.deployment rebuild138 measure
python -B -u -m training.deployment rebuild138 fit
python -B -u -m training.deployment rebuild138 evaluate
```

### 运行中断与接续

初次测量 `e6202264014edbdff2c1b68aa883cd463d84d69b`，读出训练 `265cdb5eba9877ca3560eb706e569a84d8192c95`。第 2055 次推进后，正式清单尚在第 2040 次，Windows 拒绝将临时清单替换到正式路径。此时所有 411 对 JSON 与 NPZ 文件已落盘。末批 15 个分支已通过核对。记录见[初次日志](../../runs/results/REBUILD138/measure-err.log)及[已恢复清单](../../runs/results/REBUILD138/prefix.json)。

在 `272e8cbaa724650be4f5fcf23aa88d3e5bf77267` 补充了批次完整性核验及短时重试。按路径核对 822 个文件的摘要 `e1e78cdb687614413dd76192b77bd518f6b8153b40c2c84f38e8eb8c4aaeb358`，核对 137 旧记录、每个交换的部署合法性、配对及请求时间守恒后，执行 `python -B -u -m training.deployment rebuild138 resume`。该命令限定在本次中断点，后续从场景 138791028 开始。它不用于常规复现。无重复推进、未改权重、未重抽场景。直接读出训练全过程只读旧训练记录，新场景仅在全部测量和训练完成后才调用冻结模型。
