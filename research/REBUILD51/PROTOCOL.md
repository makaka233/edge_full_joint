# REBUILD51 · 开放式负载全系统验收协议

2026-12-19，分支 `rebuild/REBUILD51`。依据 [REBUILD50](../REBUILD50/AI_RESEARCH_REVIEW.md) 和本轮授权。只验证环境，不训练，不更改策略、调度器、分配器或时延目标。不从验收结果选择参数。

## 模型与口径

- 由 REBUILD29 的外生过程逐个生成实际请求，时间、来源、接入点与业务不受在途状态影响。保留原四区、32 节点、104 条有向链路、8 类业务、22 阶段及逐请求资源帧。CPU 基准 20×27 + 12×18 Gcycles/s，带宽 64×2.5 + 32×5 + 8×10 Gbps。路径不变，重算传输时间。沿用 REBUILD30 的资源变化和 REBUILD47 的 864 GiB RAM、13504 GiB SSD 配额。无线均分、固定 S 与原连续分配器保持不变。
- 每条 168 个 7200 秒计分期。以请求到达时刻归入计分窗口，到达时刻达到窗口终点的请求只作背景竞争。末帧资源与最后布局不变，直到所有计分请求完成。计分在途面积为已完成时延加在途年龄。最后一期包含完整尾段。合并时延用总完成时延除以总计分请求数。
- 旧版保留，开放式构建必须使用独立版本及断点。工程检查最多 24 个计分期。首次试验在第一期统计字典字段重名处中止，修正后连续两期并从第一期恢复复核第二期，实际合计 4 期。独立单元检查同源并发、编号相差 2^24 的活动记录和全部路由。所有仿真合计 9000 秒，扣除工程记录中的耗时，正式运行由独立父进程到时保留已落盘边界。未完成的尾段不当作成功。
- [验收脚本](../../tests/verify_rebuild51.py) 从既有规则重建原 R0～R3 和 R5 并核对 REBUILD29 哈希。前四份按 [fixed47](../../training/paired.py) 对应旧组身份映射后执行既有 extend=True 扩容，每节点至多多放一个可容纳的末阶段。R5 只映射，不扩容。全部仅用于环境验收，禁止作为部署策略候选或先验。
- 8 路，种子 31000000 起步长 16，逐环境顺序运行扩容 R0～R3，然后连续重放动态计划。计划对每个周期比较四份固定轨迹的计分面积增量（末期包含结清），同分按编号。外生计分数一致。切换保留真实历史与在途，测量重放后的实际时延。各环境允许不同首张，使用未来信息。最强固定指每个环境四张中全期实际最快的一张。比较配对结果、收益分布、超过 5% 的条数、是否低于 1 秒、吞吐、积压、结清、时延构成及计算耗时。四者全结清才定义该环境的最强固定，五者全结清才计配对。不能据此证明所有静态策略的上界或在线可学习性。
- 主组全部完成后才运行 R5 压力对照。正式最多 48 条、8064 计分期，尾段单列。逐期核对机会与接纳、逐请求滚动指纹、资源帧、请求守恒、在途面积和资源收支。超时、未开始和失败记录分列，未完成不估填最终时延，不换种子，不补跑。严重积压不作为动态收益。保留原始记录于 `runs/results/REBUILD51/`。

## Windows 复现

从本轮运行提交的项目根目录执行，需新的空结果目录，使用已有 Windows Zig C++、Python、NumPy、PyTorch。DLL 与单元检查使用同样的五个宏。旧训练入口不接受该 DLL。无需旧实验二进制矩阵。

```powershell
$res = "runs/results/REBUILD51"
New-Item -ItemType Directory -Path $res
$zig = ".\runs\results\NATIVE_7200S_WINDOWS\toolchain\ziglang\zig.exe"
$env:ZIG_LOCAL_CACHE_DIR = "$PWD/$res/zig-local"
$env:ZIG_GLOBAL_CACHE_DIR = "$PWD/$res/zig-global"
$flags = @("-std=c++17","-O2","-DREBUILD25_ACCEPTANCE","-DREBUILD29_ACCEPTANCE","-DREBUILD30_ACCEPTANCE","-DREBUILD47_CAPACITY","-DREBUILD51_OPEN")
& $zig c++ @flags -shared simulation/native/native_api.cpp -o "$res/engine.dll"
& $zig c++ @flags tests/rebuild51_slots.cpp -o "$res/slots.exe"
$env:PYTHONPATH = "$PWD"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
python -B -u tests/verify_rebuild51.py smoke
if ($LASTEXITCODE -ne 0) { throw "engineering check failed" }
python -B -u tests/verify_rebuild51.py run
```

主进程写入 launch.json 和 status.json，子进程写入 progress.log、paired-r1/manifest.json、布局、计划及逐期 JSONL。清洁复现只需执行一次修正后的工程检查。

## 运行后离线复核

以下脚本随结果提交，不启动仿真。工作目录仍为项目根目录，保持上方 PYTHONPATH。分析脚本仅使用已经完整写入的边界。60 秒以上的单期耗时占比和四环境共用模板的比较是补充描述，不改变预定配对及 5% 判断。

```powershell
python -B -m unittest discover -s tests -p test_rebuild51.py -v
python -B tests/analyze_rebuild51.py --final
```
