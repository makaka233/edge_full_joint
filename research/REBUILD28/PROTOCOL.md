# REBUILD28　六变量联合需求模型的一次全网验收

运行前冻结。基于 [REBUILD27](../REBUILD27/AI_RESEARCH_REVIEW.md) 的提交 b343b810e3ce3a431b98d18a0be6916ce3fa5ab3。按 [REBUILD24 参数](../REBUILD24/SYSTEM_PARAMETERS.md) 保持网络、服务、固定 S、无线均分、CPU 和有线分配、单并发与自然结清。只在独立验收 DLL 启用新过程，正式版不改。无训练、调参或结果驱动的补选。

## 需求

以原区域人口、30% 活跃率、14 秒人类机会间隔、原偏好和原设备频率启动。由原 Dynamics 提供事件时刻与类型，不使用其需求目标。新目标用 seed + 7 的独立随机流。各次联合目标按以下分布抽取，条件共享分量以外均独立。

- 总人口目标为三角分布 (2500,3500,4500)。区域份额为基准份额的 45% 加上 Dirichlet(8 倍基准份额) 抽样的 55%。按区域连续人数进行插值和就近取整，总数相对连续目标最多有 2 人舍入差。接入点固定，用户通过加入和离开改变人数。
- 各区活跃率均匀分布在 24%–36%，人类机会率倍率均匀分布在 0.85–1.15。
- 五类业务偏好为 (0.9−α) 倍原区域偏好加 α 倍全网目标及 0.1 倍区域随机目标。α 在 0.45–0.65 均匀分布。全网分量为五维单位参数 Dirichlet，区域分量为原偏好 10 倍参数的 Dirichlet。
- 每类设备频率倍率为 1 加该类全网均匀扰动 ±0.25 及各区各类均匀扰动 ±0.15。设备数和类别不变。
- 长短事件平均间隔 96 和 2.4 小时。长事件持续至新长期目标覆盖，20% 瞬变，其余平均 3 小时指数过渡。短事件在原长期基线上临时偏向同分布新目标，幅度 20%、55%、100% 概率各为 80%、15%、5%。时长以小时计为 exp(0.65 Z)，Z 为标准正态变量。上升与回落沿用原脉冲规则，同次联合更新共享时钟，叠加按时间先后插值。
- 这些幅度是研究假设。现实依据见 [NetMob23](https://arxiv.org/abs/2305.06933)、[法国城市区域流量研究](https://link.springer.com/article/10.1140/epjds/s13688-024-00507-9)、[动态部署研究](https://dl.ifip.org/db/conf/cnsm/cnsm2020/1570662876.pdf)。不把通信字节数直接换成感知任务数。

## 配对与判据

1. 复用 REBUILD27 的 R0–R3，种子从 31000000 起步长 16 共八条，前四条按原事件时钟配对，后四条单列。所有布局使用同一外生流。外生机会发生在单并发筛选之前，实际接纳量可随布局变化。前四周与旧组只直接比较可比的固定记录，不把切换协议变化归因于需求。
2. 每周每份布局固定 84 个两小时周期。第 24 至 144 小时含端点，每两小时计算距离。设 R 为最近 4 小时的区域×业务机会数，P 为再之前 12 小时的同口径计数。首次 sum(abs(3R−P))/sum(P) ≥ 0.20 时保存断点。只用截止该点的累计在途面积除以接纳量选择最小者，平局按编号。由同一断点执行保持、切换到另外三份并保持到结束。保持重放必须与原记录一致。未触发周保留全部固定记录，不补切换。
3. 全周用自然结清后的总完成时延除以计分请求数。窗口用在途面积增量除以新增接纳量，末窗含结清。相对同断点保持报告切换后 24 小时及四个连续 6 小时分段、剩余全段和全周。持续改善要求首 24 小时至少改善 5%、四段逐段改善、全周改善。比较每周实际执行的四条路径中事后最快与当周最强固定，保留负值。未触发周以该周最强固定同时计入两侧，记零切换贡献，另列仅触发周。按路径累计时延和请求总数合并，保持重放不重复加权。诊断只衡量这组有限布局和一次触发的空间，不供智能体使用。
4. 复核外生机会与接纳、事件时钟、时延守恒、吞吐、在途和资源竞争。相对首日的需求变化按之后 72 个窗口统计，全网总量用绝对相对差，份额用总变差。独立单位是自然周。八路并行，32 份固定周加最多 32 份续跑。上限 4992 计分期、64 个自然尾段。仿真限 3900 秒，在原生调用边界停止，保留未完记录，不追加。

## 从项目根目录复现

需要已有 REBUILD25、27 的原始文件和 REBUILD14 旧断点。原始文件只存本地，脚本拒绝覆盖 paired-r1。运行版本由 manifest.json 和交接文档记录。

```powershell
New-Item -ItemType Directory -Path runs/results/REBUILD28 -ErrorAction Stop
$res = "runs/results/REBUILD28"
$zig = ".\runs\results\NATIVE_7200S_WINDOWS\toolchain\ziglang\zig.exe"
$env:ZIG_LOCAL_CACHE_DIR = "$PWD/$res/zig-local"
$env:ZIG_GLOBAL_CACHE_DIR = "$PWD/$res/zig-global"
& $zig c++ -std=c++17 -O2 -shared -DREBUILD25_ACCEPTANCE -DREBUILD28_ACCEPTANCE simulation/native/native_api.cpp -o "$res/audit.dll" 2> "$res/build-audit.log"
if ($LASTEXITCODE -ne 0) { Get-Content "$res/build-audit.log" -First 24; exit 1 }
& $zig c++ -std=c++17 -O2 -shared simulation/native/native_api.cpp -o "$res/engine.dll" 2> "$res/build.log"
if ($LASTEXITCODE -ne 0) { Get-Content "$res/build.log" -First 24; exit 1 }
Get-ChildItem $res -Filter *.dll
python -B -u tests/verify_rebuild28.py 2>&1 | Tee-Object -FilePath runs/results/REBUILD28/run.log
python -B tests/analyze_rebuild28.py
```
