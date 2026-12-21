# REBUILD121　记账证据及复核

[交接与方案](AI_RESEARCH_REVIEW.md) · [协议](PROTOCOL.md) · [原主入口](../../training/deployment.py) · [逐笔核查与对照](../../tests/verify_rebuild121.py)

## 1　实际记账的不变量

在 CPU 目的节点选定、传输开始前，[ready](../../simulation/native/native_exact.cpp) 把本阶段工作量计入该目的节点。最后一跳到达目标时，[transmit](../../simulation/native/native_exact.cpp) 将其扣除，再将工作加入 CPU 资源。无有线传输时两笔紧邻发生。无线上行尚未决定 CPU 去向时没有这笔工作。旧请求应始终使用其到达时的工作量帧。

按当前到达帧 $f$ 和阶段索引 $k$，原生计算的单项工作量为 $w=\mathrm{WORK}_k\alpha_s\beta_s$，单位为十亿个 CPU 周期（Gcycles）。[目录基值](../../simulation/native/scenario.hpp) 从 0.2654208 至 1.224，[资源变化](../../simulation/native/resource_profile.hpp) 的两个系数分别在 0.85 至 1.15、0.90 至 1.10 之间。因此当前所有正工作量都大于 $1/8$、小于 2。对区间内已生成的 binary64 数，$u=2^{-55}$ Gcycles 是可精确表示每项的共同单位。核查程序对每项做范围和整数往返检查，不对原始目录的实数计算另作假设。

用带符号 128 位整数逐项累加 $w/u$，通过计数与明细双重核查。即使按 64 位请求数上界、单笔小于 $2^{56}$ 个单位，总量也在有符号 128 位内。此隔离实现另对转整数前的中间浮点量设置了绝对值不超过 $2^{32}$ 的守卫。更换工作量范围、引擎平台或非紧凑请求存储时需重新确认适用性。

1. 派发按请求编号登记当前阶段、目的节点、到达帧和工作量。到达须逐项一致并删除条目。重复登记、无登记扣减、同一请求帧和到达时刻不匹配、精确余额为负均报错。一个请求可顺序进入多个阶段。
2. 每次更新并行计算原双精度余额。设前值为 $b$，符号工作量为 $x$，双精度加减原始输出为 $r$，近零清理后的余额为 $b'$。分别以整数单位累计 $r-b-x$ 与 $b'-r$，每次验证「原余额 = 精确余额 + 累计舍入 + 累计清理」。纯核查版还要求影子计算与引擎原变量逐笔相等。
3. 在第一期末、异常处或第二期终点，扫描活跃有线资源中的请求（资源下标 32 至 135），逐笔与尚未到达的登记比对，独立按节点重算精确和。故障请求已完成最后一跳，处于扣减后加入 CPU 前。断点恢复时按活动请求重建登记与精确余额，再与保存的双精度读数核对。
4. [隔离修正](../../simulation/native/native_exact.cpp)使用整数余额作为下一笔的输入，双精度读数仅用于接口和观测。允许输出一次舍入，绝不把舍入后的读数带回下一笔更新。原负阈值检查保留。诊断哈希表和逐笔双算会增加开销，未测量生产吞吐。

## 2　故障重放

首图键 `116790001-11504-1-column-3`，第四批该边界抽样序号 0。第二图解包后 SHA-256 为 `d9c9749c90992c3272fdde3e3073433f935889720909c2c0a9f457609a43e76a`。原版与核查版都在绝对时刻 10041.956338204156 秒失败。原生请求编号 1223949、阶段索引 6、帧索引 1、节点索引 26，最后一笔扣减 1.0025408142020711 Gcycles。

| 节点 26 | 第一期末 | 异常瞬间 |
|---|---:|---:|
| 累计派发 | 254,434 | 298,635 |
| 累计到达 | 182,181 | 298,635 |
| 登记中尚未到达 | 72,253 | 0 |
| 精确余额的双精度显示（Gcycles） | 72600.70523306861 | 0 |
| 原记录（Gcycles） | 72600.70523305629 | −1.2834453899657206×10⁻⁷ |
| 累计舍入（整数单位） | −443,838,200 | −4,624,099,344 |
| 累计近零清理（整数单位） | 0 | 0 |

全网共核对 3,330,625 笔派发和 3,330,594 笔到达，另外 31 笔仍在有线传输。节点 26 的在途峰值为 72,255 笔，最大工作量约 72,602.802 Gcycles。全程该节点最大绝对差约 $1.294\times10^{-7}$ Gcycles。异常时 $-4624099344\times2^{-55}$ 精确等于原负余额，已经超过 $-10^{-7}$ 的负值保护线。接近零的清理条件为绝对值小于 $10^{-10}$，本节点没有非零值被清理。

## 3　隔离修正验证

| 情形 | 首期末在途 | 终点时刻（秒） | 终点在途 | 结果 | 首期在途折算秒最大差 | 第二期最大差 |
|---|---:|---:|---:|---|---:|---:|
| 原故障图 | 72,309 | 10842.744269 | 131,495 | 正常触发风险 2 | 4.002×10⁻¹⁰ | 无旧终点 |
| 低时延对照 | 68 | 14400 | 41 | 走满 | 5.551×10⁻¹⁷ | 0 |
| 高在途后走满 | 80,698 | 14400 | 76 | 走满 | 1.293×10⁻⁹ | 1.110×10⁻¹⁶ |
| 高在途后停算 | 105,291 | 11630.076396 | 73,768 | 原风险 2 | 2.865×10⁻¹⁰ | 停算无下一观测 |

- [接口](../../simulation/native/environment.hpp)第 [6880,6912) 项为 32 个节点在传输中的计算工作量除以各自 CPU 速率。仅将这些值还原成旧值后重算完整观测哈希，并逐项核对其他快照字段。三组对照的请求指纹、总时延、在途、时间、风险和其他物理记录与旧记录一致。风险停算时没有下一决策观测。所有场景均为同一外生种子，不能外推至所有调度策略。
- 原故障图经过原出错时刻后继续了 800.787931 秒，达到滚动 7,200 秒窗口内高在途时长 3,600 秒的停止条件。原控制量的影子计算此时仍保留同一个负余额，修正余额为零。此新结局仅属于隔离验证，不能补回 REBUILD120 的旧批。
- 首期断点恢复后核对了 72,284 笔跨节点在途记录，节点 26 其中 72,253 笔。恢复首帧、恢复后终点快照及各节点余额与连续运行一致。修正版采用 `R121EXACT` 断点标记，原版拒绝加载该断点。没有执行旧断点迁移。

## 4　版本与复核

两个阶段均执行[提交 4a802ad26dd79325ede7590bfc05d2f5f9c83100](https://github.com/makaka233/edge_full_joint/commit/4a802ad26dd79325ede7590bfc05d2f5f9c83100)，使用本地 116、118、120 原始输入。遵循 [111 的 Zig 0.13.0 构建参数](../REBUILD111/PROTOCOL.md)，路径如下。本轮已完成，复现需使用独立输出位置，核查通过后才能运行隔离修正。不要覆盖 r1 记录或更换默认 DLL。

```powershell
$res="runs/results/REBUILD121"
$zig=".\runs\results\NATIVE_7200S_WINDOWS\toolchain\ziglang\zig.exe"
$env:ZIG_LOCAL_CACHE_DIR="$PWD/$res/zig-local"
$env:ZIG_GLOBAL_CACHE_DIR="$PWD/$res/zig-global"
$flags=@("-std=c++17","-O2","-DREBUILD25_ACCEPTANCE","-DREBUILD29_ACCEPTANCE","-DREBUILD30_ACCEPTANCE","-DREBUILD47_CAPACITY","-DREBUILD51_OPEN","-DREBUILD58","-DREBUILD60","-DREBUILD61","-DREBUILD110","-DREBUILD111","-DREBUILD120_EXCEPTION","-DREBUILD121_AUDIT")
New-Item -ItemType Directory -Force -Path $res | Out-Null
& $zig version
& $zig c++ @flags -shared simulation/native/native_api.cpp -o "$res/audit.dll" 2> "$res/build.log"
if($LASTEXITCODE -ne 0){Get-Content "$res/build.log" -Tail 24;exit 1}
Get-FileHash "$res/audit.dll" | Format-List Hash
python -B -m training.deployment rebuild121 audit
```

审查通过后增加修正条件编译标记。

```powershell
& $zig c++ @flags -DREBUILD121_EXACT -shared simulation/native/native_api.cpp -o "$res/exact.dll" 2> "$res/exact-build.log"
if ($LASTEXITCODE -ne 0) { exit 1 }
python -B -m training.deployment rebuild121 exact
```

| 本地记录 | SHA-256 |
|---|---|
| [原版 111](../../tests/fixtures/rebuild111/engine.dll) | `3b6c3633dd11c191914e28bfaea718643b6d1845c8042b4791f82059b57e072d` |
| [只读核查库](../../runs/results/REBUILD121/audit.dll) | `236d03dc3fd5c06faae0ebfd9365ba34cdd438cbb11770efc036e1c7619bb5dc` |
| [核查结果](../../runs/results/REBUILD121/audit.json) | `4d8d9f4f4e491feef51be128d49987242c343c2d6c8f0ad0aa6d7c569ee4939d` |
| [隔离修正库](../../runs/results/REBUILD121/exact.dll) | `21a3d0924df34234f5c147efacd2aed5795c61ac2ffa0a792c8b1e977591af2f` |
| [隔离复核结果](../../runs/results/REBUILD121/exact.json) | `f557f3bef6f519b4d8f1cda977dd253e750d3c7330d6d8d8a87abc1aab1d54ff` |

原始输入、断点和编译产物保留在共享工作区。两个模式分别为 4 和 9 次推进，单进程，程序记录分别约 8.7 秒和 25.9 秒，不含编译。含编译缓存的本地记录约 129 MB。
