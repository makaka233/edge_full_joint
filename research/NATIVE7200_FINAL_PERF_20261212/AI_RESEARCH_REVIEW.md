# 7200 秒 C++ 仿真底层 · 最后一轮工程性能交接

2026-12-12，分支 `research/native7200-final-perf-20261212`。对照源码 `297a45e676179aa85f88923019b501eea57896d3`，实际构建及运行源码 `a00a526205f67f4e10f8dab00031e3239a5b1bd6`。后续提交只补测试、核对脚本、图和交接证据。见[预登记](PROTOCOL.md)、[运行目录](../../runs/results/NATIVE7200_FINAL_PERF_20261212/)、[配对核验](../../runs/results/NATIVE7200_FINAL_PERF_20261212/verification.log)和[构建身份](../../runs/results/NATIVE7200_FINAL_PERF_20261212/tile_build/build_manifest.json)。

**建议在此冻结性能改动。** 单进程峰值工作集降约 55%，同请求下调度前向用时降约 10%。五进程可并行推进并在回放满载时保存。总耗时改善较小，写盘仍有波动。此前停止的双种子 168/336 GS 长时序验收保持停止，不能据此签发长期验收或收敛结论。

![Windows 实测结果](../../runs/results/NATIVE7200_FINAL_PERF_20261212/performance.png)

## 保留的两项改动

1. `edge_joint/native7200/native/native_exact.cpp` 的无 BLAS 编码路径让同一观测中的两个节点共享分块权重读取，每块 32 个输出。特征累加和全局聚合顺序保留。没有把多个请求合并推理，后一个请求仍能观察前一个派单造成的状态变化。
2. `training_checkpoint.py` 和 `training_records.py` 对非空、一维、可写且连续的原结构化样本数组使用 PyTorch 字节存储，加载时验证大小并恢复 NumPy 视图。减少 pickle 中间副本。保留 32,768 条样本、回放顺序、写指针、原子提交和清单校验。原生 torch.load 依赖对应项目模块，只加载受信本地文件。旧身份检查点用于只读比对，正式恢复的源码身份限制仍生效。

`configs/native7200/contract.json` 更新相应源码摘要。稳定性探针提取共享实测函数，调用既有训练入口。未改 D/S/T 学习、网络参数、需求、时间、拓扑、物理事件、资源分配、费用、Reward 和更新时序。没有安装软件或更改系统设置。

## 配对性能

Windows x64，i7-14650HX，24 个逻辑处理器，便携 Zig 0.13.0、C++17、-O3，Python 3.11.7、Torch 2.11.0+cpu、NumPy 2.4.6。工作进程各用一个计算线程。种子 13，source-thinning，负载倍率 1，每期 24 段各 300 秒，12 期后另结算 1.50001 秒。旧版两次为上一轮保存的 13a、13b，新版一次。训练探针从训练函数开始计时，含保存和收尾，未计解释器启动。温度、系统调度与磁盘均可能影响墙钟。

| 指标 | 旧 13a | 旧 13b | 新 13 | 对旧均值 |
|---|---:|---:|---:|---:|
| 训练探针总秒 | 58.213 | 57.265 | 56.112 | −2.82% |
| 主窗 C++ 推进秒 | 44.340 | 44.023 | 41.817 | −5.35% |
| 主窗 S 前向秒 | 27.918 | 27.933 | 25.242 | −9.61% |
| 进程峰值工作集 MiB | 1951.3 | 1953.0 | 872.2 | −55.32% |
| 第 8 期保存秒 | 1.504 | 1.199 | 0.647 | 降低 |
| 第 12 期保存秒 | 1.408 | 1.294 | 2.237 | 升高 |

新版每 GS 约 4.68 秒。主窗推进处理 29,610,221 个事件，41.817 秒包含派单 37.788 秒，其中网络前向 4,574,350 次共 25.242 秒。派单其他工作约 12.546 秒，推进中派单外部分约 4.029 秒，含其余物理事件和调用开销。外部生成 7.092 秒、注入 1.284 秒、请求指纹 0.452 秒。嵌套计时不可相加。逐段见 [metrics.jsonl](../../runs/results/NATIVE7200_FINAL_PERF_20261212/serial/13/metrics.jsonl)。

- [离线推理](../../runs/results/NATIVE7200_FINAL_PERF_20261212/inference.log)使用两版 DLL、旧种子 13/14 的第 8 期全回放，预热后 AB、BA、AB、BA 交错。含 ctypes 的耗时中位数分别降低 12.20%、10.37%，超过预登记 3% 门槛，65,536 个输入的动作全相同。
- 单独序列化同一份旧 13a 检查点至计数字节流，各测一次，0.945 → 0.276 秒，250,586,903 → 214,122,581 字节，不含写盘。实际两次保存合计从旧均值约 2.702 秒升到 2.884 秒。第 12 期慢保存的具体原因未定位。完整检查点从约 239.6 MiB 降到约 204–205 MiB。正常运行工作集仍约 658 MiB，收益集中在保存峰值。

## 五进程及断点

全新种子 13–17，目标各 12 期，在第 8 期保存并暂停。五进程合计 40 GS、6,408,006 个到达，含启动、保存和退出共 43.165 秒，合计 0.927 GS/s。每约 0.1 秒采样，工作集之和最高 3,107.1 MiB，系统可用物理内存最低 4,003.1 MiB。共享页可能重复计入，瞬时峰值可能漏采。没有据此换算长期加速比。

| 种子 | 到达 | 训练秒 | 峰值 MiB | 保存秒 | 暂停在途 | 前 7 期已结算超时 |
|---|---:|---:|---:|---:|---:|---:|
| 13 | 1402833 | 41.528 | 871 | 0.721 | 18 | 37 |
| 14 | 1386825 | 40.975 | 833 | 0.723 | 13 | 11 |
| 15 | 1161507 | 34.768 | 836 | 0.758 | 13 | 2 |
| 16 | 1377320 | 40.924 | 838 | 0.723 | 7 | 26 |
| 17 | 1079521 | 33.531 | 822 | 0.824 | 6 | 16 |

五份检查点全部读回并检查优化器绑定、回放、计数及物理校验。第 8 期仍为开放期，保留在途请求。并行 13 与新版单进程、并行 14 与旧 14a 对应前八期请求、调度、样本及状态一致。15–17 未做独立连续配对。

只有并行种子 13 实际恢复，额外 4 GS、763,663 个到达、20.126 秒。和独立 12 GS 比较，物理文件、[工程账本](../../runs/results/NATIVE7200_FINAL_PERF_20261212/serial/13/seed13_engineering.csv)和[未平滑原始账本](../../runs/results/NATIVE7200_FINAL_PERF_20261212/serial/13/seed13_raw.csv)逐字节相同。网络、目标、优化器、回放、随机状态等递归比较一致，排除运行资源统计。恢复后累计派单散列从头计，后四期对照使用计数、流量及样本指纹、账本和最终状态，未宣称恢复段累计派单散列可直接比较。[学习文件归档](../../runs/results/NATIVE7200_FINAL_PERF_20261212/archive_comparison.json)内 133 个成员有 131 个 SHA256 相同，data.pkl 和 serialization_id 不同，不能声称 learner.pt 二进制一致。

新版单跑种子 13 共 2,166,496 个到达，保留 111 个超时，S 更新 12 次，D 更新 1 次，T 仍在预热，更新 0 次。与旧版同种子请求、派单、学习样本、物理状态和结算核对通过。本轮共 56 个新增主窗，9,338,165 个到达，含配对重复。短回归另计。[216 项测试](../../runs/results/NATIVE7200_FINAL_PERF_20261212/check.log)通过。[七类 Python/C++ 配对](../../runs/results/NATIVE7200_FINAL_PERF_20261212/p9.log)覆盖低负荷、高负荷、合法过载、KEEP/REDEPLOY、截止边界、学习调度与全状态恢复，共 5,739 个到达和 124,789 条有序记录，浮点绝对容差 1e-7、相对容差 1e-8。没有验证长期 T 更新后的耗时与策略质量。

## Windows 复现

在项目根目录运行。目录必须未使用。新机器需准备同版依赖与便携编译器。原机已构建时可直接将 FAST_NATIVE_BUILD_DIR 指向本轮 tile_build 并略过 prepare。正式程序仍通过 scripts.native_7200s 启动，下面的 validate 只用于复核本轮预算。

```powershell
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$r = 'runs/results/NATIVE7200_FINAL_PERF_20261212/repeat01'
$env:FAST_NATIVE_BUILD_DIR = "$r/build"
python -B -m scripts.native_7200s --build-dir $env:FAST_NATIVE_BUILD_DIR prepare
python -B -m scripts.native_7200s --build-dir $env:FAST_NATIVE_BUILD_DIR check tests/test_native_entry.py tests/test_native_platform.py
python -B -m research.NATIVE7200_FINAL_PERF_20261212.validate serial --root $r
python -B -m research.NATIVE7200_FINAL_PERF_20261212.validate parallel --root $r
python -B -m research.NATIVE7200_FINAL_PERF_20261212.validate resume --root $r
python -B -m edge_joint.native7200.validation.pair_p9 --output "$r/p9" --weights "$r/serial/13/seed13_evaluation.pt"
```

并行前自动检查可用内存与提交余量。以下旧版配对需要原机受信数据 `runs/results/NATIVE7200_STABILITY_20261212/paired/{13a,13b,14a}` 与 `runs/results/NATIVE7200_DISPATCH_20261212/optimized_build/fast_exact.dll`。缺少时仅能复跑新版、查看已提交的配对回执。plot.py 从本轮原始回执重绘。

```powershell
python -B -m research.NATIVE7200_FINAL_PERF_20261212.inference
python -B -m research.NATIVE7200_FINAL_PERF_20261212.storage_probe baseline
python -B -m research.NATIVE7200_FINAL_PERF_20261212.storage_probe candidate
python -B -m research.NATIVE7200_FINAL_PERF_20261212.verify $r
python -B research/NATIVE7200_FINAL_PERF_20261212/plot.py
```

本轮原件在运行目录的 `{serial,parallel,resume}/<seed>/seed<seed>_checkpoints/gsXXXXX/`，每份 manifest.json 记录 learner.pt 和 physical.bin 的 SHA256。七类配对用 `serial/13/seed13_evaluation.pt`，SHA256 为 `27e1b086885a7a0e69496b83cb00a485f290d8dbfdcbcb140d1886282fc4952b`。DLL、权重、完整检查点、编译缓存与大轨迹只在本机，Git 保留轻量证据。旧版检查点不覆盖、不绕过身份检查续训。
