# REBUILD58　首次学习验收协议与复现

2026-12-19 · [源码 916993a9dcec2ecf018f6e5bd205f7602d5ce634](https://github.com/makaka233/edge_full_joint/commit/916993a9dcec2ecf018f6e5bd205f7602d5ce634) · [REBUILD56 动作分布](../REBUILD56/AI_RESEARCH_REVIEW.md) · [REBUILD57 学习与判读标准](../REBUILD57/PROTOCOL.md)

## 版本、额度与随机流

从项目根目录运行。单线程 PyTorch，八个独立环境并发仿真，推理和反向传播使用同一 CPU 模型。Python 3.11.7、PyTorch 2.11.0+cpu、NumPy 2.4.6。训练起点由 [配置](../../configs/rebuild58.json) 和运行清单锁定。模型种子 580000，每路外生种子为 58000000 + 16 × (路号 + 8 × 已结束轨迹数)，路号从零开始。评估每个版本均从 59000000 + 16 × 路号开始，按期号寻址动作随机流。训练和评估互不复用外生种子。

首两批计入 168 次更新，8 × 4 × 168 = 5376 张训练图；冻结保存 0、84、168 三个版本，训练后依次对相同 8 路各执行最多 168 期，最多 4032 张评估图。共不超过 9408 张图，结清不生成新图。另批准最多 8 个工程计分期，实际对照共 5 期。时限从首次运行清单时间起 21600 秒。到时不派发新的部署，已在执行的原生调用可能超时，保留最后提交与未完记录。任何人工中断、异常或超时均不补选轨迹。没有额外训练授权。

## 清洁构建与工程验证

在新的空结果目录执行一次。已有运行时不要覆盖 DLL、模型或日志。对照需要 [旧版引擎](../../runs/results/REBUILD51/engine.dll)，其构建方法见 [REBUILD51](../REBUILD51/PROTOCOL.md)。实际使用的 REBUILD58 DLL SHA256 为 71dc0d0bb44212605fe631c992f2291a13ead61e24b8a1739565444fadfc40c8。

```powershell
$res="runs/results/REBUILD58"
$zig=".\runs\results\NATIVE_7200S_WINDOWS\toolchain\ziglang\zig.exe"
$env:ZIG_LOCAL_CACHE_DIR="$PWD/$res/zig-local"
$env:ZIG_GLOBAL_CACHE_DIR="$PWD/$res/zig-global"
$flags=@("-std=c++17","-O2","-DREBUILD25_ACCEPTANCE","-DREBUILD29_ACCEPTANCE","-DREBUILD30_ACCEPTANCE","-DREBUILD47_CAPACITY","-DREBUILD51_OPEN","-DREBUILD58")
New-Item -ItemType Directory -Path $res -ErrorAction Stop
& $zig c++ @flags -shared simulation/native/native_api.cpp -o "$res/engine.dll"
if ($LASTEXITCODE -ne 0) { throw "DLL build failed" }
& $zig c++ @flags tests/rebuild58_risk.cpp -o "$res/risk.exe"
if ($LASTEXITCODE -ne 0) { throw "clock test build failed" }
& "$res/risk.exe"
if ($LASTEXITCODE -ne 0) { throw "clock test failed" }
$env:PYTHONPATH="$PWD"
python -B tests/test_rebuild58.py -v
if ($LASTEXITCODE -ne 0) { throw "offline checks failed" }
python -B tests/rebuild58_compare.py
if ($LASTEXITCODE -ne 0) { throw "native comparison failed" }
```

工程对照锁定 31000000、原 R0 和 R1 两期，旧 DLL 2 期，新 DLL 2 期，恢复后复核第 2 期一次。对比请求、面积、逐业务与时延分解、指纹、观测、自然尾段和风险时钟，以及旧版本拒绝新断点。对照矩阵仅用于这项工程测试。

## 启动与恢复

正式启动只执行一次。以下为原入口，复现前需要独立的运行授权。状态查询不会启动训练。

```powershell
$env:OMP_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
python -B -u -m training.deployment rebuild58 start
python -B -m training.deployment rebuild58 status
```

首次启动在 Windows 隐藏进程中重定向标准输出和错误至 [first.log](../../runs/results/REBUILD58/first.log) 和 [first.err](../../runs/results/REBUILD58/first.err)。中断后仅在原时限内、确认旧进程已退出且有恢复授权时，用同一入口的 resume。Windows 文件锁禁止重复启动。清单锁定源码、预置参数和二进制。断点只读取本地可信文件。每批交替保存两个物理快照组，最后原子替换 latest.pt。中断时按原种子从上次已提交批次重做未提交部分；未提交的同号槽记录可被覆盖，不作为新增训练样本。冻结评估每四期提交一次，已终止的路不重置。首批训练提交后主动重新载入模型、优化器、随机流及环境并核对观测签名。

## 结果位置与判读

本地 [first](../../runs/results/REBUILD58/first/) 下保存 manifest.json、status.json、pilot.json、train/update-*.json、各路 slot 记录、冻结权重与 eval-*/frozen.json。全程完成后写 assessment.json。各项为预定路径，文件是否已经生成以本机实际进度为准。原始数据及 DLL、模型、断点均不提交。

按 REBUILD57 的承载、初始至终点、84 至 168 继续改善及亚秒标准独立判定。只有完整配对才能计算全体改善率。失败轨迹保留停算前物理成本和风险原因。mean_reward 是每批真实观测面积的负缩放值，含提前停算的部分时段；不能把它当成冻结策略的负平均时延。查看停止头、选边头、初次覆盖步数、强制停止比例及梯度诊断，避免把新增副本数量单独归因于选址改进。
