# D16 复现

在同一项目根目录执行。机制主运行源码 SHA：`1a6ebf0aeee246bb10d25550d4b9574e8f4d4cc1`；补充测试版本：`9d8a372b5340e38abb4c69976fb3fbca94b8a44a`。两者算法代码一致，后者增加独立更新、非空优化器恢复和子集先验测试。

## 机制主程序

```powershell
$env:PYTHONUTF8 = '1'
$env:FAST_NATIVE_BUILD_DIR = "$PWD/runs/results/D12/basebuild01"
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
python -B main.py --build-dir runs/results/D12/basebuild01 physical --d16-check --d12-library runs/results/D15/validation01/physical.dll --output runs/results/D16/repro01
```

`--d16-check` 与训练入口互斥，不触发正式策略训练。新输出目录不能覆盖原始证据。结果在 `results.json`；六张动作矩阵、序列、条件概率和基线保存在 `action-*.npz`。`observations.pt`、`reference-boundary.chk` 及 monitor 是本机原始状态产物。

依赖现有 D15 `validation01/layouts.npz` 中 staged 矩阵，以及本机可信的 D14 `recovery01/baseline/paused.pt` 和 `resume-baseline/summary.json`。后两者只用于历史张量诊断，不能恢复为 D15 配置下的物理训练。不要加载来源不明的 pickle/torch 检查点。

本轮 DLL SHA256 为 `36a89269057d5ec146d6d5ecf11e1a95909b00d38643020ca88da550607df12c`，代码沿用 D15。缺基础库时按现有 `main.py prepare` 构建，并设置新 build-dir；缺 comparison 库和参照时按 [D15 复现](../D15/REPRODUCE.md) 生成。主运行中的历史诊断需要上述本机原始文件；GitHub 上的小型 JSON/NPZ 证据不能替代缺失的历史检查点。没有这些原始产物时可以执行下面的独立机制测试，但不能声称完整重现历史拟合。

## 回归检查

```powershell
$env:PYTHONUTF8 = '1'
$env:FAST_NATIVE_BUILD_DIR = "$PWD/runs/results/D12/basebuild01"
$env:D12_LIBRARY = "$PWD/runs/results/D15/validation01/physical.dll"
New-Item -ItemType Directory -Path runs/results/D16/repro-tests -Force | Out-Null
python -B -m pytest tests/native7200/test_d16.py tests/native7200/test_d14.py tests/native7200/test_d12.py tests/native7200/test_agent_migration.py tests/native7200/test_configuration.py tests/native7200/test_config_audit.py -q -rs --basetemp runs/results/D16/repro-tests/tmp -o cache_dir=runs/results/D16/repro-tests/cache --junitxml=runs/results/D16/repro-tests/junit.xml
```

未设置 D12_LIBRARY 时，真实 native 状态相关测试会跳过，因此不能只引用测试退出码宣称全部机制通过。D12 的可选大型历史检查点测试在本轮跳过一次，详见日志；其余指定测试均运行。

tests01 的一次失败来自测试夹具：原先的实例在总量必要条件处已经判定无解，没有进入被注入未知状态的 MILP。随后改为三件 2×2 物品放入两个 3×3 容器，保证总量条件通过但装箱无解，确实触发 MILP。原失败日志保留，不作为原型算法故障或性能结果。tests02 验证修正，tests03 验证优化器隔离。regression02 因未预先建立 basetemp 父目录导致 41 个夹具初始化错误（另 32 通过、1 跳过）；创建父目录后，使用相同代码运行 regression03，作为最终完整指定回归。

PowerShell 将 native stderr 进度包装为 `NativeCommandError` 文本；check01 中这些是 `NATIVE_EVENTS` 进度，主程序完成并写出 results.json，没有 traceback。不要将该文本误读为仿真失败，也不要仅凭没有 traceback 判断通过，须核对结果和所有断言。
