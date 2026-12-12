# 第二轮 Windows 调度计算优化

2026-12-12 · NATIVE7200_DISPATCH_20261212 · `research/native7200-dispatch-20261212`

**最可靠的收益来自减少派发前重复构造观测的计算。** 种子 13 和 14 的 300 秒短段各独立重测三次，去除网络前向后的派发耗时中位数降低 46.62% 和 48.23%。请求生成至推进结束降低 19.22% 和 18.66%。种子 13 连续 3 GS 完整训练调用从 18.407 秒降至 12.859 秒。基线第二期有额外波动，不能把实测的 30.14% 全部归因于这次代码变更。

![派发分项和三期实测](../../runs/results/NATIVE7200_DISPATCH_20261212/dispatch.png)

## 版本及测量

- 第一轮交付 `dfb03f391c27880b0657356a32a28e76920d35eb`。
- 增加相同计时与验证入口的基线 `eeb3729a37ec50d38b17ec6e96d5c435c7b59e36`。
- 优化版本 `13376d5f49fef15a34d75ab201ae46fef542780d`。两个计时版本的运行身份差异只有 native_exact.cpp、对应合同哈希及 DLL。入口仍为 run_formal.training。
- [预登记](PROTOCOL.md)，Windows x64，i7-14650HX，便携 Zig 0.13.0，C++17 -O3，无 BLAS，Python 3.11.7，NumPy 2.4.6，PyTorch 2.11.0+cpu，单线程。两版依次执行，同一外部生成路径与倍率。连续主窗合计每版 21600 秒，另有 1.50001 秒尾窗。300 秒短段每次独立启动，未拼入连续结果。

## 分项实测

下表为连续三期合计墙钟秒。C++ steady_clock 只在诊断开启，启发式一栏含分支判断和计时开销。物理事件按 advance 扣除 pick 估算。完整流程还包括计算指纹、初始化、训练、存盘和收尾，不含编译与 Python 导入。

| 项目 | 第一轮版本 | 第二轮版本 |
|---|---:|---:|
| 非末阶段节点特征 | 4.535 | 1.338 |
| 末阶段节点特征 | 0.631 | 0.347 |
| 启发式评分分支 | 0.356 | 0.029 |
| CPU 与链路任务计数快照 | 0.180 | 0.156 |
| 链路剩余工作量 | 0.190 | 0.171 |
| 经验记录、探索与派发其他余量 | 0.632 | 0.525 |
| **以上派发开销合计** | **6.524** | **2.566** |
| S 网络前向及评分 | 7.559 | 6.065 |
| 其余物理事件 | 0.980 | 0.825 |
| 请求生成 | 1.536 | 1.610 |
| 请求注入 | 0.268 | 0.271 |
| **完整流程** | **18.407** | **12.859** |

| 主窗 | 主窗请求 | C++ 推进秒，基线 → 优化 | 其中前向秒，基线 → 优化 | 动作 | 原始 Reward | 惩罚 E2E / ms | 超时 |
|---|---:|---:|---:|---|---:|---:|---:|
| 1 | 159338 | 4.223 → 3.261 | 2.037 → 2.072 | BOOTSTRAP | −3.623840 | 353.615 | 1 |
| 2 | 151874 | 6.737 → 3.059 | 3.520 → 1.965 | REDEPLOY | −3.580124 | 347.610 | 4 |
| 3 | 151694 | 4.102 → 3.136 | 2.002 → 2.027 | REDEPLOY | −3.568638 | 346.073 | 0 |

各期推进由 timing.jsonl 的 boundaries 累计值差分，不含尾窗。第二期同为 319519 次网络调用，前向源码未改，不能证明额外差异的成因。所有读数均保留。两种子短段的前向中位数反而分别增加 1.02% 和 1.87%。非末阶段特征中位数则下降 64.21% 和 65.46%。短段生成、注入及推进小计中位数分别为 0.21071 → 0.17020 秒、0.25351 → 0.20621 秒。不可将短段小计与完整训练总耗时混用。

## 等价依据

1. [native_exact.cpp](../../edge_joint/native7200/native/native_exact.cpp) 的 rebuild_next 在布局安装、更换和检查点恢复时，重建下一阶段最小通信时间及按空载计算时延升序的合法节点表。rebuild_pressure 在布局或需求工作率改变时刷新压力特征。缓存不进入检查点。请求年龄仅在本次派发计算一次。
2. pick 的特征 22 仍取下一阶段最小总成本。对源节点 i 和合法目的 m，成本为路径传输时间、实时路由等待、以及 (剩余 CPU 工作 + 在途工作 + 阶段工作量) / CPU 三者之和。目的端计算项在每次派发开始重新计算，复用于 32 个源节点。若计算项已不低于当前最小值，非负通信项不可能改善结果。所有排队量非负时，剩余节点的空载时间下界一旦达到当前最小值即可停止搜索。检测到负残差时关闭该提前结束条件。只加速观测中最小标量的计算，未删除任何 S 合法动作或更改策略顺序。
3. 回调、神经网络及探索必定自行确定动作，跳过原本会被覆盖的启发式评分。纯启发式和仅记录经验时仍执行原评分。未改调度先验、网络、物理资源、请求生成、Reward 与更新时序。

## 核验与限制

- [两版配对](../../runs/results/NATIVE7200_DISPATCH_20261212/comparison.log)覆盖六个短段及一条三期轨迹。连续主窗共 462906 条请求，462901 条完成，5 条超时。含尾窗 6175184 个事件、1300493 次派发，975284 次前向。请求指纹、各 GS 边界派发摘要和计数一致。原始、工程 CSV 以及末期尾窗前的 physical.bin 和 learner.pt 逐字节相同。递归核对网络、优化器、Replay、随机状态等，仅排除机器内存统计。未跨版本恢复训练。
- [观测回归](../../tests/native7200/test_dispatch_features.py)使用 288 条诊断请求，覆盖压力刷新、带在途请求的布局更换。16 和 24 维各 709 次派发，两个版本全部节点观测与掩码的 SHA256 分别一致。高负载诊断每种维度均有 127 次超时，保留全部记录。三期训练只比较派发摘要和检查点，未存储所有中间观测。
- [203 项回归](../../runs/results/NATIVE7200_DISPATCH_20261212/check.log)与 [P9 七类短对照](../../runs/results/NATIVE7200_DISPATCH_20261212/p9.log)均通过。后者为边界两侧短流量，共 5739 条请求和 123375 条有序记录，绝对容差 1e−7、相对容差 1e−8，包含过载及截止碰撞。
- 三期内 S 更新 3 次，D 和 T 未到更新边界，T 两次重部署，未覆盖真实训练中的 KEEP。每个版本只有一条连续三期轨迹。未执行 168/336 GS 或长期训练。优化后前向占总时间 47.16%。如继续研究，宜先做交错重复计时，查明偶发慢窗对吞吐的影响。

## 证据与复现

[基线读数](../../runs/results/NATIVE7200_DISPATCH_20261212/baseline/timing.jsonl) · [优化读数](../../runs/results/NATIVE7200_DISPATCH_20261212/optimized/timing.jsonl) · [原始账本](../../runs/results/NATIVE7200_DISPATCH_20261212/optimized/full/seed13_raw.csv) · [全部小型证据](../../runs/results/NATIVE7200_DISPATCH_20261212/)

模型、DLL 和事件带留在本机同一结果根目录。两版检查点分别在 baseline 和 optimized 下的 full/seed13_checkpoints/gs00003，哈希见 comparison.log。P9 使用 optimized/full/seed13_evaluation.pt 的 late_S，SHA256 为 `a1f1678debb28f3ff4eb48ff94329b8d134f301e388e0126627c0083a16475ab`。

在已有工具链的干净检出根目录运行。计时基线和优化版依次使用相同命令，先在上列基线提交用 baseline，再在优化提交用 optimized。使用新的 repeat01 输出目录，显式选择本轮 DLL。请勿在仍有未提交工作的目录切换提交。

```powershell
$r = 'runs/results/NATIVE7200_DISPATCH_20261212/repeat01'
$arm = 'baseline'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:FAST_NATIVE_BUILD_DIR = "$r/${arm}_build"
python -B -m scripts.native_7200s --build-dir $env:FAST_NATIVE_BUILD_DIR prepare
python -B -m edge_joint.native7200.validation.profile_runtime --steps 3 --output "$r/$arm"
```

两版计时完成后使用优化版代码运行下列核验。只对本机可信生成的检查点运行比较器。

```powershell
python -B -m edge_joint.native7200.validation.compare_runtime --steps 3 $r
foreach ($arm in 'baseline','optimized') {
    $env:FAST_NATIVE_BUILD_DIR = "$r/${arm}_build"
    python -B -m pytest -p no:cacheprovider -qs tests/native7200/test_dispatch_features.py
}
python -B -m scripts.native_7200s --build-dir "$r/optimized_build" check tests/test_native_entry.py tests/test_native_platform.py
python -B -m edge_joint.native7200.validation.pair_p9 --output "$r/p9" --weights "$r/optimized/full/seed13_evaluation.pt"
```

plot_dispatch.py 直接读取本轮随 Git 保存的原始计时文件。原始观测摘要见 features_baseline.log 和 features_optimized.log。
