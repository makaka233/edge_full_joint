# D17 复现

所有命令从现有项目根目录运行。沿用 D15 的基础库、comparison 库和参照布局，RAM/SSD、请求过程与物理事件均未修改。缺少库时按 D15/REPRODUCE.md 构建。原始目录不能覆盖；新运行使用新的名称。

```powershell
$env:PYTHONUTF8 = '1'
$env:FAST_NATIVE_BUILD_DIR = "$PWD/runs/results/D12/basebuild01"
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
python -B main.py --build-dir runs/results/D12/basebuild01 physical --d17-check --d12-library runs/results/D15/validation01/physical.dll --output runs/results/D17/repro-development
```

首版原始执行源码 `54928d893266fb15f5eae0faeb87fca4ec197517`，目录 check01。它生成24条完整分支、首版12/12训练/留出评价、两张 global 布局及6个完整前缀快照。之后的修订提交只新增独立价值模型、收集参数和测试，不修改原始分支定义。

```powershell
python -B main.py --build-dir runs/results/D12/basebuild01 physical --d17-check --d17-traffic 127704 127705 --d17-global-layouts 3 --d17-collect-only --d12-library runs/results/D15/validation01/physical.dll --output runs/results/D17/repro-fresh
python -B main.py --build-dir runs/results/D12/basebuild01 physical --d17-paired --d17-data runs/results/D17/repro-development/dataset.pt --output runs/results/D17/repro-freeze
python -B main.py --build-dir runs/results/D12/basebuild01 physical --d17-paired --d17-data runs/results/D17/repro-development/dataset.pt --d17-validation runs/results/D17/repro-fresh/dataset.pt --d17-frozen runs/results/D17/repro-freeze --output runs/results/D17/repro-paired
```

新留出收集源码 `5dd62f99de69a51dcda4abf56a34c30fc432bc02`，原始目录 fresh01。global0/global1 复用相同初始化、随机流的前两次动作；global2 是同流第三次动作，未按物理回报挑选。旧24分支对修订版全部成为开发数据，新20分支不参与输入标定、优化器或训练步数选择。程序每个模型在读取验证特征之前保存训练权重。所有三种子结果保留。

原始修订训练位于 paired-freeze01，拟合时没有读取 fresh01。`--d17-frozen` 只加载这些已保存权重及训练集标定量，执行零个优化器步骤，并验证训练数据哈希。报告中的模型文件哈希必须与冻结时一致。不是从验证回报接续训练。

`dataset.pt` 包含矩阵、派生特征及真实分支标签；配对模型还需同目录 `prefix-<seed>-<history>.pt` 读取当前原始状态。配对 native 文件 `.chk`/`.chk.monitor` 保留完整物理恢复状态。只加载可信本机产物；小型远端 JSON 无法代替缺失的状态快照。

```powershell
$env:D12_LIBRARY = "$PWD/runs/results/D15/validation01/physical.dll"
New-Item -ItemType Directory -Path runs/results/D17/repro-tests -Force | Out-Null
python -B -m pytest tests/native7200/test_d17.py tests/native7200/test_d16.py tests/native7200/test_d14.py tests/native7200/test_d12.py tests/native7200/test_agent_migration.py tests/native7200/test_configuration.py tests/native7200/test_config_audit.py -q -rs --basetemp runs/results/D17/repro-tests/tmp -o cache_dir=runs/results/D17/repro-tests/cache --junitxml=runs/results/D17/repro-tests/junit.xml
```

没有 D12_LIBRARY 时真实状态检查会跳过。所有优化器单元检查都是一次性机制测试，不计为正式 actor 训练。连续物理检查中积压不会触发 terminal；标签必须等待全部目标请求结清，期间背景请求继续。不要将内部求解、梯度步数或重复分支的请求数当成新增独立物理样本。
