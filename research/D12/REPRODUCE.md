# D12 复现

从唯一项目根目录执行，使用现有 `main.py physical` 入口。先读 [PROTOCOL.md](PROTOCOL.md) 的观察假设、固定预算和不完整结果口径。每次运行使用新输出目录，禁止覆盖本轮证据。

```powershell
$env:PYTHONUTF8 = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
python -B main.py --build-dir runs/results/D12/basebuild-repro prepare
$env:FAST_NATIVE_BUILD_DIR = "$PWD/runs/results/D12/basebuild-repro"
python -B main.py --build-dir runs/results/D12/basebuild-repro physical --d12 --d12-seed 20261215 --d12-traffic 127201 --d12-periods 8 --d12-seconds 600 --output runs/results/D12/repro-train-20261215
```

首次省略 `--d12-library` 会在输出目录构建 comparison 库；后续用该目录的 `physical.dll`。基础库和 comparison 库须分别与当前源码一致，不能混用旧版本构建。第二个模型种子为 20261216，对应训练需求 127202。

```powershell
python -B main.py --build-dir runs/results/D12/basebuild-repro physical --d12 --d12-library runs/results/D12/repro-train-20261215/physical.dll --d12-resume runs/results/D12/repro-train-20261215/paused.pt --d12-seconds 600 --output runs/results/D12/repro-resume-20261215
```

检查点的 `.pt`、`.chk`、`.chk.monitor` 必须一起保留。只加载可信本地产物，`.pt` 含 Python 序列化对象。恢复保留当前动作、源状态、随机流、优化器和未更新经验。最多一次 600 秒续算。墙钟和机器负载影响暂停的模拟时刻，逐动作、逐边界证据用于复核。

独立评估对需求 127211、127212 分别执行下列命令。训练前使用该模型的 `initial.pt`，训练后使用 `summary.json` 指向的最终检查点。保持同一模型种子，评估四期、每条 300 秒，不追加评估续算。

```powershell
python -B main.py --build-dir runs/results/D12/basebuild-repro physical --d12 --d12-library runs/results/D12/repro-train-20261215/physical.dll --d12-eval --d12-seed 20261215 --d12-traffic 127211 --d12-periods 4 --d12-seconds 300 --d12-checkpoint runs/results/D12/repro-train-20261215/initial.pt --output runs/results/D12/repro-before-20261215-127211
```

本轮原始训练和六条早期评估执行于 `7df827e01fb37617d02cb6304ad5c2a6eb857855`，使用 `build02/physical.dll`。恢复时发现原生读取器的每资源 100000 作业上限，修复提交为 `2f1dc5f61da3d100870c387a64cc911f2599bd05`。续算及后两条评估使用 `build03/physical.dll` 和 `basebuild01`。迁移严格核对源码，只允许该读取上限修改；文件格式、物理过程与策略未变。`resume-seed20261215` 是读取失败的记录，成功续算是 `resume02-seed20261215`，未重启训练。

检查已有本地证据：

```powershell
$env:FAST_NATIVE_BUILD_DIR = "$PWD/runs/results/D12/basebuild01"
$env:D12_LIBRARY = "$PWD/runs/results/D12/build03/physical.dll"
$env:D12_LARGE_CHECKPOINT = "$PWD/runs/results/D12/train-seed20261215/paused.chk"
New-Item -ItemType Directory -Force runs/results/D12/repro-tests | Out-Null
python -B -m pytest tests/native7200/test_d12.py tests/native7200/test_physical_state_metamorphic.py -q --basetemp runs/results/D12/repro-tests/tmp -o cache_dir=runs/results/D12/repro-tests/cache --junitxml=runs/results/D12/repro-tests/junit.xml
python -B -m research.D12.verify runs/results/D12/train-seed20261216 --library runs/results/D12/build03/physical.dll --output runs/results/D12/repro-audit.json
```

原始检查点、动作、二进制、日志留在 `runs/results/D12/`，没有上传大体积原始文件。Git 中收录摘要、清单、审计与测试回执；缺少本地检查点时可重新执行实验，不能仅凭摘要重放。已完成轨迹才有完整 Reward 和时延，暂停轨迹的这两项为 `null`。

本轮 `eval-after-20261215-127212` 因 Windows 进度文件占用退出。实际接续是 `--d12-eval --d12-resume runs/results/D12/eval-after-20261215-127212/boundary-2.pt --d12-seconds 205.516 --output runs/results/D12/eval-after-20261215-127212-resume`，其余参数同 build03/basebuild01。这是剩余预算内的故障恢复；计入四组前后比较中的同一条评估。汇总命令为 `python -B -m research.D12.summarize`。
