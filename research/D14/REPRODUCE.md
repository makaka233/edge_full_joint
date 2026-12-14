# D14 复现

从现有项目根目录和 main.py 执行。原生事件内核和调度未变；comparison 接口的只读守恒报告在本轮修正。新运行使用 D14 build01 和 D12 basebuild01；Python 配置注册表更新为 D14。

```powershell
$env:PYTHONUTF8 = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:FAST_NATIVE_BUILD_DIR = "$PWD/runs/results/D12/basebuild01"
python -B main.py --build-dir runs/results/D12/basebuild01 physical --d14 relational --d12-library runs/results/D14/build01/physical.dll --d12-seed 20261217 --d12-traffic 127401 --d12-periods 32 --d12-seconds 30 --output runs/results/D14/repro-pilot-relational
```

`--d12-*` 是复用的连续训练参数名。baseline 分支将 `--d14 relational` 改成 `--d14 baseline`，使用另一新目录。接续加 `--d12-resume <本分支/paused.pt>`，预算依协议剩余秒数；输出目录必须新建。variant 记入检查点并核对，不能把不同模型检查点互换。

评估使用 `--d14 <对应分支> --d12-eval --d12-checkpoint <终点.pt> --d12-seed 20261217 --d12-traffic 127411 --d12-periods 4 --d12-seconds 300`。共同初始对照用 baseline 初始检查点。

原生检查点 `.chk`、`.chk.monitor` 与 `.pt` 必须成套保存，只加载可信本地文件。正式原始产物都在 runs/results/D14；重跑改目录名，不覆盖证据。若缺少本机二进制，按 D12 REPRODUCE 构建相同 C++ 源码再执行：基础库用 `main.py prepare`，comparison 库可在新运行中省略 `--d12-library` 自动构建。原始 pilot 和失败训练执行于 839f86f9988d4319ec25bd3ed7e429a267c56c01，使用 D12 build03；本页首条命令使用修复后的报告，不能把它称为原始故障过程的完全复现。

本轮发生守恒报告数值误差后的实际恢复命令为：

```powershell
python -B main.py --build-dir runs/results/D12/basebuild01 physical --d14-recover runs/results/D14/train-baseline runs/results/D14/train-relational --d14-until 14100 --d12-library runs/results/D14/build01/physical.dll --output runs/results/D14/recovery-repro
```

恢复仅允许两份尚未更新、同周期、同物理状态的检查点，并核对原动作、原最后进度和新旧报告。build01 使用当前 comparison/env_acceptance.cpp，只修正报告中的守恒核算，C++ 事件内核和调度规则未改。原 DLL 保留在 D12/build03，恢复命令从原运行清单读取。成功后可从 recovery-repro/{baseline,relational}/paused.pt 分别接续；实际本轮结果在 resume-baseline、resume-relational，剩余预算见 recovery_budget.json。状态复制只复制已核对一致的物理前缀，各自模型/优化器/随机流仍独立保留。

结果复核：

```powershell
python -B main.py --build-dir runs/results/D12/basebuild01 physical --d14-audit runs/results/D14/resume-baseline runs/results/D14/resume-relational --d12-library runs/results/D14/build01/physical.dll --output runs/results/D14/audit-repro
python -B -m research.D14.summarize
```

独立算术回归源为 tests/native7200/conservation_report.cpp，编译运行应同时满足：旧报告误差超过 1e-6，稳定核算小于 1e-6，注入 0.01 的真实差额大于 0.009。报告修复不放宽误差阈值。
