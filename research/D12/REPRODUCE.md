# D12 复现

从唯一项目根目录执行。旧 D09 路径保持不变。先读取 PROTOCOL.md 的观测假设、固定预算与不完整结果口径。

```powershell
$env:FAST_NATIVE_BUILD_DIR = "$PWD/runs/results/D08_IMPL01/build02"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
python -B main.py physical --d12 --d12-seed 20261215 --d12-traffic 127201 --d12-periods 8 --d12-seconds 600 --output runs/results/D12/train-seed20261215
```

首次调用构建本轮 comparison 库；后续用 `--d12-library` 指定该 physical.dll，不能使用没有本轮接口的旧 comparison 库。FAST_NATIVE_BUILD_DIR 是共用基础 Python 接口所需的既有原生库，D12 实际物理轨迹使用本轮 comparison 库，两个指纹应分别记录。

```powershell
python -B main.py physical --d12 --d12-library runs/results/D12/build01/physical.dll --d12-resume runs/results/D12/train-seed20261215/paused.pt --d12-seconds 600 --output runs/results/D12/resume-seed20261215
```

checkpoint 的 `.pt`、`.chk`、`.chk.monitor` 必须一起保留。默认读取可信的本地产物，不能加载不可信 pickle。恢复不重抽当前动作。输出目录必须新建，历史记录继承到新目录。

评估使用 `--d12-eval --d12-checkpoint <boundary-N.pt> --d12-periods 4 --d12-traffic 127211`，训练前用对应 `initial.pt`。训练前后相同 `--d12-seed`。本轮没有用 greedy 替换随机策略。

检查：

```powershell
$env:D12_LIBRARY = "$PWD/runs/results/D12/build01/physical.dll"
python -B -m pytest tests/native7200/test_d12.py tests/native7200/test_agent_migration.py -q --basetemp runs/results/D12/tests/tmp -o cache_dir=runs/results/D12/tests/cache --junitxml=runs/results/D12/tests/junit.xml
```
