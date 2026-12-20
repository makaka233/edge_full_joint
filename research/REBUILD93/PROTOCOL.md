# REBUILD93 · 1.9 统计平稳性与部署评价可靠性

[起点 85c2e492d56614e4a869678ab38ced832cddc66f](https://github.com/makaka233/edge_full_joint/commit/85c2e492d56614e4a869678ab38ced832cddc66f) · [原始对照](../REBUILD90/PROTOCOL.md) · [排队模型](../REBUILD92/PROTOCOL.md)

## 执行前范围

用户批准上限为 136 次推进、4 个并发进程、20 分钟、1 GB。原主入口增加隔离的 `rebuild93` 模式。默认编译不含诊断逻辑，不改调度、资源分配、目标与风险规则，无训练或推理。只用 REBUILD90 自行构造的合法图，已知其结果。四个场景 90000001–90000004，B 与增加一个 S4 核验位置的 P，均从空系统按 168 期初始化，只观察首个 7200 秒。每场景两图各原序一次与重排 16 次。调用保存在唯一目录，不覆盖、不补跑，原序逐字段复核失败即停止扩大，风险立即停该支并终止后续分析。首场景先串行核对，四个原序配对都通过后再核对首个重排配对，然后并行完成计划。单进程至多四工作线程，1100 秒推进保护。

**可证伪问题。** 固定每个自然秒内的请求清单及到达时刻集合，只随机重配二者，单图与两图差值对次序有多敏感？增加统计时长能否压低条件离散程度？两小时有无观察到排序翻转？同一场景后续两小时和两周动态环境是否仍有变化？只把秒内重排视作一种条件扰动，不宣称它复现需求模型的完整条件分布。重排无法识别秒与秒之间的流量随机性、业务组合变化、跨期初态与外生环境的全部作用。

## 核对和分析口径

- [环境](../../simulation/native/environment.hpp)的 `feed_second` 仅在 `REBUILD93_AUDIT` 下缓冲当前秒。独立 `std::mt19937_64` 对用户、接入点、业务三元组整体做均匀洗牌，原始时刻及时间槽编号保持不变。生成器的随机流和下一秒不受影响。键为原序 0 或 `1000*场景种子+重复号`，重复号为 1 至 16。两图使用相同键。用户活动在秒内变化时仍保留整秒清单，该对照检验敏感性，不作为新生产需求模型。
- [原生接口](../../simulation/native/native_api.cpp)每分钟只读累计到达、风险时钟面积、在途数、年龄和。核对四组原序 B/P 与原 DLL 所存首期逐字段结果、每对输入指纹、原序与重排的业务计数、资源帧、每 900 秒分接入点及业务到达，以及分钟增量汇总与原观测的一致性。每次都校验原始地图和空系统，调用前先写入文件。
- 对 1、5、15、30、60、120 分钟相同前缀和不重叠整窗，单位成本为该段新增计分面积除以到达数，差值为 P 减 B。原序单列。按场景计算 16 次配对差的均值、样本标准差、范围、反向次数，比较共用输入和独立抽取两图的波动。检查重排平均后的时间变化。不同窗口与同一场景内的重排不能当作独立外生环境。只有四个场景且原序增配均有益，本研究不估计一般部署分类准确率。
- 离线补查 REBUILD90 同条件原序三期，及 REBUILD63 的全部既有固定物理对照。关注相邻窗口、跨时域排序和风险截断，长窗数据不作盲测。样本内波动缩小无法证明严格平稳、遍历或任意图都能在两小时收敛。没有接受阈值或事后选种。

## 根目录复现

使用 REBUILD61 同工具链和额外编译标志。以下命令只供全新输出目录复现，当前预算只允许本次运行。

```powershell
$res="runs/results/REBUILD93"
$zig=".\runs\results\NATIVE_7200S_WINDOWS\toolchain\ziglang\zig.exe"
$env:ZIG_LOCAL_CACHE_DIR="$PWD/$res/zig-local"
$env:ZIG_GLOBAL_CACHE_DIR="$PWD/$res/zig-global"
$flags=@("-std=c++17","-O2","-DREBUILD25_ACCEPTANCE","-DREBUILD29_ACCEPTANCE","-DREBUILD30_ACCEPTANCE","-DREBUILD47_CAPACITY","-DREBUILD51_OPEN","-DREBUILD58","-DREBUILD60","-DREBUILD61","-DREBUILD93_AUDIT")
New-Item -ItemType Directory -Force -Path $res | Out-Null
& $zig c++ @flags -shared simulation/native/native_api.cpp -o "$res/engine.dll" 2> "$res/build.log"
if ($LASTEXITCODE -ne 0) { throw "build failed" }
python -B -m training.deployment rebuild93
```

[验证入口](../../tests/verify_rebuild93.py)记录 DLL、Git SHA 和输入散列。原始计量与日志在 `runs/results/REBUILD93/r1/` 及上级目录，仅存本地。
