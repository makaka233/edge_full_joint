# 复算与恢复范围

在仓库根目录使用同一源码检出。分支 `research/urban-dst-loop-20261213`。实跑版 7d2709f2，后续 e9277adc 仅扩充离线审核和测试。Windows、Python 3.11.7、NumPy 2.4.6、PyTorch CPU 2.11.0、SciPy 1.17.1、Matplotlib 3.11.1 和 pytest。原生构建使用已在本机的 Zig 0.13.0 便携工具链，位置 `runs/results/NATIVE_7200S_WINDOWS/toolchain/ziglang/zig.exe`。工具链及编译缓存不在 Git 中。需要保留源文件字节和原始换行，以便原生契约检查通过。

## 已执行

```powershell
$r='runs/results/URBAN_DST_LOOP_20261213'
python -B -m scripts.native_7200s env-d --urban-dst --preflight --output "$r/preflight"
python -B -m scripts.native_7200s env-d --urban-dst --run --output "$r/live"
python -B -m scripts.native_7200s env-d --urban-dst --review "$r/live" --output "$r/checked"
python -B -m scripts.native_7200s audit-config --output "$r/static.json"
```

首次预检运行在实现提交之前，live 内又以提交 7d2709f2 自动执行同样的预检。先运行 241 项回归，后加入一个截止分类测试，最终通过 242 项。早期仅单独运行复核单测时，临时目录的父目录尚不存在，建好目录后通过，未消耗物理窗口。review 目录为初次离线分析，checked 另含日历检查。命令退出码均为 0。Windows PowerShell 将原生 NATIVE_EVENTS 进度从 stderr 显示为 NativeCommandError，已依据退出码、主线回执和重放逐项复算确认正常结束。Zig 的 libunwind 产生重声明警告，未改变构建选项。

## 新目录复跑

Git 中只含小型证据。新机器完整复算需要重新生成原始请求与阶段数组。如在已有本机目录只做只读复核，把第三条命令输入改成 `"$r/live"` 并选全新输出即可。不要使用 pytest 的 --basetemp 指向已有目录。

```powershell
$r='runs/results/URBAN_DST_LOOP_20261213'
$trial="$r/repeat"
if (Test-Path -LiteralPath $trial) { throw 'Choose a fresh path' }
New-Item -ItemType Directory -Path $trial | Out-Null
python -B -m scripts.native_7200s env-d --urban-dst --preflight --output "$trial/preflight"
if ($LASTEXITCODE -ne 0) { throw 'Preflight failed' }
python -B -m scripts.native_7200s env-d --urban-dst --run --output "$trial/live"
if ($LASTEXITCODE -ne 0) { throw 'Stop and inspect failure.json' }
python -B -m scripts.native_7200s env-d --urban-dst --review "$trial/live" --output "$trial/checked"
if ($LASTEXITCODE -ne 0) { throw 'Audit failed' }
python -B -m pytest -q -p no:cacheprovider tests/native7200/test_urban_value_physics.py tests/native7200/test_urban_credit.py tests/native7200/test_urban_credit_archive.py tests/native7200/test_urban_credit_blocks.py tests/native7200/test_urban_position.py tests/native7200/test_urban_position_evidence.py tests/native7200/test_urban_position_moves.py tests/native7200/test_urban_position_clocks.py tests/native7200/test_urban_density_evidence.py tests/native7200/test_urban_density_physics.py tests/native7200/test_graph_action.py tests/native7200/test_urban_graph.py tests/native7200/test_urban_graph_history.py tests/native7200/test_urban_graph_math.py tests/native7200/test_urban_profile.py tests/native7200/test_urban_review.py tests/native7200/test_urban_demand.py tests/native7200/test_urban_score_metrics.py tests/native7200/test_urban_score_physics.py tests/native7200/test_urban_score_audit.py tests/native7200/test_urban_dst_contract.py tests/native7200/test_prototype_city.py tests/native7200/test_parameter_study.py tests/native7200/test_environment_b_fork.py tests/native7200/test_environment_b_pair.py tests/native7200/test_config_audit.py tests/native7200/test_migration_boundaries.py tests/native7200/test_urban_temporal.py tests/native7200/test_urban_dst_ledger.py tests/native7200/test_urban_dst_loop.py tests/native7200/test_urban_dst_update.py tests/native7200/test_urban_dst_timing.py tests/native7200/test_urban_dst_review.py --basetemp "$trial/tests"
```

当只需两个边界探针时，可单独改用 `--probe` 和全新输出目录，无需同时运行 --run。完整执行自动在首条轨迹完成后，用进程内保留的摘要校验 GS8 检查点及原始 S 样本，再重放 GS9–10。没有提供外部 pickle 导入或任意续训入口。

本机原始数据位于 `runs/results/URBAN_DST_LOOP_20261213/live/`。切点为 cut8/native.bin、cut8/training.pkl、cut8/active.npz，加原始 samples_0.npy 至 samples_7.npy 和同一请求带。缺失任一项都不能单凭网络权重宣称恢复。原始主轨迹与重放目录合计约 602 MB。逐请求数组、S 样本和训练快照只保留本地。查看 [record.json](../../runs/results/URBAN_DST_LOOP_20261213/record.json) 可见路径、字节数和哈希，published 为提交证据列表。progress.txt 仅抽取原始 PowerShell 日志中全部窗口和关键状态行。两份测试日志为 Windows PowerShell 的 UTF-16 文本。

复算时先比较 input.json 两类请求指纹，再比较 primary.json 的终态、派单和矩阵哈希、scheduler.json 的样本与参数版本、update.json 的目标和梯度及 replay.json。原始工作量和时延容差见 [PROTOCOL.md](PROTOCOL.md)。同进程重放要求数组一致，未承诺跨 CPU 或其他求解器版本逐位相同。checked 的均值解和时间干预仅用于诊断，均未安装到主轨迹。
