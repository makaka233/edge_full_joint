# Windows 7200 秒仿真性能复核

2026-12-12 · NATIVE7200_PERF_20261212 · 分支 `research/native7200-performance-20261212`

**种子 13 的首个完整窗口耗时从 41.048 秒降至 5.891 秒，提速 6.97 倍。** 调度前向占原耗时的 85.33%，优化后仍占 34.27%。下一项值得分解的是其余派发工作，占优化后耗时的 31.57%。尚无理由为提速修改资源竞争、KKT、物理时钟或请求强度。

![实测分项](../../runs/results/NATIVE7200_PERF_20261212/runtime.png)

## 范围与版本

- 原始参考 `bb0900e6d403de4f1eea6d1ee3dabc8d3c578e64`。原 DLL 无内部计时，两个种子各测一次 300 秒，仅核对短段身份。
- 计时基线 `6f2ea6f8eb8d7b5dbc3a2566661dff6842ba7c83`，优化版 `3a5291f5b68e2eacb68c0c06e9932bf625ffee42`。两版相同计时脚本，先测基线。每版两种子各三次独立 300 秒短段，另测一次种子 13 的完整首 GS。短段未拼接。程序预热、进程启动与编译不计入完整窗口。
- 核验工具 `619e14c17c41cb2291efa3ef22ac2822743b7c37`。包含上轮未提交、本轮实际使用的 P9 短对照和 Windows 检查入口创建 pytest 临时父目录的修正。其余历史工作区文件原样保留。
- Windows x64，i7-14650HX，Python 3.11.7，NumPy 2.4.6，PyTorch 2.11.0+cpu，便携 Zig 0.13.0，C++17 -O3，单线程，无 BLAS。未安装系统组件。[预登记](PROTOCOL.md)及[逐项核验数据](../../runs/results/NATIVE7200_PERF_20261212/comparison.log)。
- 训练入口沿用 run_formal.training，variable、source-thinning、倍率 1。主窗按 300 秒分段推进同一队列，另有 1.50001 秒真实尾部。第一次部署为 BOOTSTRAP，S 更新一次，D 和 T 均无更新。未重启 168/336 GS 验收。这里不能判断持续吞吐、后续 GS 耗时尖峰、持续学习或收敛，也未验证其他编译器和 BLAS 路径。

## 耗时归属

| 单位为墙钟秒 | 基线 | 优化 | 优化后占比 |
|---|---:|---:|---:|
| 请求生成及主窗行构造 | 2.655 | 0.587 | 9.96% |
| Python 至 C++ 请求注入 | 0.100 | 0.094 | 1.60% |
| 调度网络前向及动作评分 | 35.025 | 2.019 | 34.27% |
| 其余派发 | 1.892 | 1.860 | 31.57% |
| 其余物理事件推进 | 0.302 | 0.284 | 4.82% |
| S 学习 | 0.074 | 0.041 | 0.70% |
| 检查点写入 | 0.297 | 0.309 | 5.25% |
| 初始化、哈希、其他记录和收尾等余量 | 0.703 | 0.697 | 11.83% |
| **训练函数总耗时** | **41.048** | **5.891** | **100%** |

原始读数见[基线](../../runs/results/NATIVE7200_PERF_20261212/baseline/timing.jsonl)及[优化版](../../runs/results/NATIVE7200_PERF_20261212/optimized/timing.jsonl)。C++ steady_clock 仅在诊断开启，计时与派发摘要不进检查点。共 448,122 次派发，336,211 次实际网络调用，包含尾部。探索分支未调用网络。前向计时包住 native_action24，包含资源先验、合法节点评分和最大值选择。单次约 104.18 → 6.01 微秒，提速 17.35 倍。其余派发为 pick 扣除前向，含竞争特征、掩码、启发式、探索与记录。事件项为 advance 减 pick，涵盖队列、资源分配、完成、超时、桥接与部分测量开销，不能单列成 KKT 耗时。

请求生成含尾部采样，尾部列表转换归入余量。生成提速 4.53 倍。生成、注入和推进小计 39.974 → 4.844 秒，提速 8.25 倍。单次小项差异可能来自计时与系统波动，未对事件内核、学习和存盘主张加速。300 秒小计中位数分别为种子 13 的 1.714 → 0.207 秒和种子 14 的 2.084 → 0.249 秒。

## 修改及等价性

1. native_exact.cpp 的无 BLAS 路径在安装和恢复权重时转置三层矩阵，内部遍历相互独立的 64 个输出，便于编译器向量化。每个神经元保留从偏置开始的输入累加顺序。未启用 fast-math。派生缓存不序列化。未跨请求批处理。
2. formal_demand.py 在每次恒定速率区间内缓存 AP 和服务的累积分布，右侧二分抽样。用户使用均匀整数索引，保留指数间隔和接受判断的抽样顺序。未改为批量泊松生成。仅按实际源码差异更新 contract.json 文件哈希。新旧版本的正式检查点身份隔离仍然生效。
3. 七对性能记录的请求指纹、派发滚动摘要、计数和物理状态哈希一致。原版无计时短段也与计时基线逐种子核对。首窗 159,338 条到达，159,337 完成，**1 超时**。含尾部事件 2,140,466 个。[原始账本](../../runs/results/NATIVE7200_PERF_20261212/optimized/full/seed13_raw.csv)的 Reward 为 −3.6238560272248987，惩罚 E2E 为 353.61647923008553 ms，393 副本。7200 秒仍有 10 条活动请求，尾窗按实际所属期结算。尾部统计含下一期到达，不应用来替换主窗分母。
4. 两版主窗结束、尾部开始前的 physical.bin 与 learner.pt 分别逐字节相同，原始与工程 CSV 逐字节相同。独立读取可信本机检查点，递归比较 5 个网络、3 个优化器、Replay、随机状态等，只排除机器内存读数。尾窗后守恒及容量误差约 1.81e−12 和 1.14e−13。首窗以哈希和账本核对，未导出每个事件的全量明细。
5. [原始需求源](../../runs/results/NATIVE7200_PERF_20261212/demand.json)与优化实现逐条核对种子 13、14 各 7200 秒，共 343,751 条到达时间、用户、接入点和服务一致。[201 项回归通过](../../runs/results/NATIVE7200_PERF_20261212/check.log)，包括逐期前缀随机状态和 S24 重新装载、在途恢复测试。
6. [P9 七类短对照](../../runs/results/NATIVE7200_PERF_20261212/p9.log)覆盖低负载、高负载、过载、保持与切换、截止同刻、更新后的 S 和断点恢复。每类只在 7180 至 7220 秒注入并推进至 7222 秒，含人工构造的边界碰撞。Python 和 C++ 共配对 5,739 条请求、122,877 条有序记录，绝对容差 1e−7、相对容差 1e−8。过载和截止案例各保留 1,016 和 827 次超时。仅为边界回归。

## 复现

从项目根目录使用 PowerShell。构建产物分开保存。默认构建目录可能仍指向上一版 DLL，使用显式路径。以下使用全新目录，已有输出不可覆盖。复算基线时在干净研究检出中先切换到上列计时基线提交，执行第一组，再切回本分支执行第二组。仅复测优化版可直接执行第二组。运行比较器需要两版完整本地产物。

```powershell
$r = 'runs/results/NATIVE7200_PERF_20261212/repeat01'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:FAST_NATIVE_BUILD_DIR = "$r/baseline_build"
python -B -m scripts.native_7200s --build-dir "$r/baseline_build" prepare
python -B -m edge_joint.native7200.validation.profile_runtime --output "$r/baseline"
```

```powershell
$r = 'runs/results/NATIVE7200_PERF_20261212/repeat01'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:FAST_NATIVE_BUILD_DIR = "$r/optimized_build"
python -B -m scripts.native_7200s --build-dir "$r/optimized_build" prepare
python -B -m edge_joint.native7200.validation.profile_runtime --output "$r/optimized"
python -B -m scripts.native_7200s --build-dir "$r/optimized_build" check tests/test_native_entry.py tests/test_native_platform.py
python -B -m edge_joint.native7200.validation.audit_full_period_arrivals --seeds 13 14 --periods 1 --output "$r/demand.json"
python -B -m edge_joint.native7200.validation.pair_p9 --output "$r/p9" --weights "$r/optimized/full/seed13_evaluation.pt"
python -B -m edge_joint.native7200.validation.compare_runtime $r
```

本机原件位于 `runs/results/NATIVE7200_PERF_20261212/{baseline,optimized}/full/seed13_checkpoints/gs00001/`，哈希见 comparison.log。P9 使用本次优化版 full/seed13_evaluation.pt 的 late_S，SHA256 为 `a1ed4f5c540a72d5f29986a680a5620836773034abe15dea0bfd68c68a642339`。模型、DLL、完整事件带仅留本地。Git 保留两版小型账本、身份、日志、配对回执与计时图。绘图脚本直接读取已提交的 timing.jsonl。不得绕开版本校验跨源码恢复训练。
