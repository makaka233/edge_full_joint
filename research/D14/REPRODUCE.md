# D14 复现

从现有项目根目录和 main.py 执行。原生 C++ 没有改变，可使用已登记的 D12 build03 和 basebuild01；Python 配置注册表更新为 D14。

```powershell
$env:PYTHONUTF8 = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:FAST_NATIVE_BUILD_DIR = "$PWD/runs/results/D12/basebuild01"
python -B main.py --build-dir runs/results/D12/basebuild01 physical --d14 relational --d12-library runs/results/D12/build03/physical.dll --d12-seed 20261217 --d12-traffic 127401 --d12-periods 32 --d12-seconds 30 --output runs/results/D14/repro-pilot-relational
```

`--d12-*` 是复用的连续训练参数名。baseline 分支将 `--d14 relational` 改成 `--d14 baseline`，使用另一新目录。接续加 `--d12-resume <本分支/paused.pt>`，预算依协议剩余秒数；输出目录必须新建。variant 记入检查点并核对，不能把不同模型检查点互换。

评估使用 `--d14 <对应分支> --d12-eval --d12-checkpoint <终点.pt> --d12-seed 20261217 --d12-traffic 127411 --d12-periods 4 --d12-seconds 300`。共同初始对照用 baseline 初始检查点。

原生检查点 `.chk`、`.chk.monitor` 与 `.pt` 必须成套保存，只加载可信本地文件。正式原始产物都在 runs/results/D14；重跑改目录名，不覆盖证据。若缺少本机二进制，按 D12 REPRODUCE 构建相同 C++ 源码再执行。
