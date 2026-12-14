# D13 诊断复现

从同一项目根目录运行现有 main.py。此命令仅恢复 D12 的可信本地检查点并前向计算，不推进物理事件，不调用优化器。

```powershell
$env:PYTHONUTF8 = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:FAST_NATIVE_BUILD_DIR = "$PWD/runs/results/D12/basebuild01"
python -B main.py --build-dir runs/results/D12/basebuild01 physical --d13-audit runs/results/D12 --d13-library runs/results/D12/build03/physical.dll --output runs/results/D13/audit-repro
```

输出目录须不存在。再次核验使用新名称。D12 的原始检查点、成套原生状态及二进制位于本地结果目录，大文件未上传；缺少它们不能仅靠 GitHub 摘要重放本诊断。输入 SHA256、分析执行提交、源文件指纹和库指纹写入 diagnosis.json。

分析代码在既有 comparison/d09.py 和 comparison/physical.py；没有另建源代码副本。agent 与 training 模块保持 D12 版本。
