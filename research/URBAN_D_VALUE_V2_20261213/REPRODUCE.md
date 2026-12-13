# Windows 复核

从项目根目录执行。轮次 URBAN_D_VALUE_V2_20261213，Python 3.11.7、Torch 2.11.0+cpu（单线程）、NumPy 2.4.6、SciPy 1.17.1。Matplotlib 用于原始图。所有新命令用全新子目录，不覆盖任何一次失败。

## 仅用 Git 证据复核，零物理窗口

```powershell
$r = 'runs/results/URBAN_D_VALUE_V2_20261213'
python -B -m edge_joint.native7200.validation.urban_step_review "$r/trial" "$r/check_scores"
python -B -m edge_joint.native7200.validation.urban_step_report "$r/check_training"
```

第一条用初始化、独立噪声键和物理账本重建两次更新，核对高斯抽样、布局指纹、优势、梯度和最终网络指纹，输出逐位置 CSV、平方和分解、资源压力诊断和图。只重放数学更新，不重跑原生引擎，不重新求解矩阵。第二条校验封存的公开文件、逐窗时间分解和费用，生成原始训练散点。完整原始请求与 CPU 跟踪需要本机 NPY。输入文件采取 Git 原始字节，注意 CRLF 与 LF。

本机另执行了以下命令，从封存的 requests.npy 和各臂 hosts.npy 汇总 128 个推理阶段分组。读取时按阶段数组列和从 1 起算的派发节点编码映射，0 表示尚未派发。仅分发小型 dispatch.csv。

```powershell
python -B -m edge_joint.native7200.validation.urban_step_report "$r/traces" --with-host-traces
```

实际执行的回归命令如下。历史故障日志 tests.log 保留，重测为 regression.log，含离线诊断附加测试的版本存为 final_tests.log。重新验证请使用新的日志文件与临时目录。

```powershell
$r='runs/results/URBAN_D_VALUE_V2_20261213'; New-Item -ItemType Directory -Force $r | Out-Null; if (Test-Path "$r/check_tests.log"){throw 'existing file'}; python -B -m pytest -q -p no:cacheprovider tests/native7200/test_urban_step_review.py tests/native7200/test_urban_value.py tests/native7200/test_urban_value_physics.py tests/native7200/test_urban_credit.py tests/native7200/test_urban_credit_archive.py tests/native7200/test_urban_credit_blocks.py tests/native7200/test_urban_position.py tests/native7200/test_urban_position_evidence.py tests/native7200/test_urban_position_moves.py tests/native7200/test_urban_position_clocks.py tests/native7200/test_urban_density_evidence.py tests/native7200/test_density_head.py tests/native7200/test_urban_density_audit.py tests/native7200/test_urban_density_physics.py tests/native7200/test_graph_action.py tests/native7200/test_urban_graph.py tests/native7200/test_urban_graph_history.py tests/native7200/test_urban_graph_math.py tests/native7200/test_urban_profile.py tests/native7200/test_urban_review.py tests/native7200/test_urban_demand.py tests/native7200/test_urban_score_metrics.py tests/native7200/test_urban_score_physics.py tests/native7200/test_urban_score_audit.py --basetemp "$r/check_base" *> "$r/check_tests.log"; $code=$LASTEXITCODE; Get-Content "$r/check_tests.log" -Tail 18; exit $code
```

## 原始物理依赖

- 城市档案 runs/results/URBAN_INFERENCE_20261213/study，receipt.json 的 SHA256 为 a6dd98f0d13dfa535363da6ba8ba15d1b73563911e68a9d8227f44d7c442b1bd。需档案中的 scheduler.json、2026122501/scenario.json 和 build/receipt.json。
- 同一档案 2026122501/build/env_b_probe.dll 的 SHA256 为 de789d13b129ff240645cd97d913e18c9babaaafae5b070ba320cf3201a893a3。
- S 模型 runs/results/NATIVE7200_FORMAL_20261212/13/formal336_seed13_14/seed13_evaluation.pt 的 SHA256 为 fe58ebb67f03839eea172fee0eabbb2df31d8a6624efb1f3436a59744973169d。实际 S 向量指纹见 trial/identity.json。保持资源先验、探索率 0、无更新。
- 本地训练状态在 $r/trial/s15_v0.pt、s15_v1.pt、s16_v0.pt、s16_v1.pt。trial_seal.json 封存全部 113 个文件，包括 4 个检查点与 52 个 NPY。Git 不分发模型或逐请求二进制文件。源代码和小型证据足以复核已公布的数学结果，完整物理复跑须具备上述原件。

## 实际物理命令

首轮在 ef9d4b0ae1fc5116381ea53261525be168f09b71 执行。下面是原命令，原目录已存在时入口会拒绝，复验时将输出名改成全新的名称。首条最多含 16 个训练 GS 和 64 个独立评价 GS。求解时间受主机负载影响，超时位置不保证完全相同。

```powershell
python -B -m scripts.native_7200s env-d --run --urban-d-learning --output "$r/trial" *> "$r/trial.log"
```

补充复核在 77ed68869e1c0ec1d7f7efbd9beb4e826a3d5f16 执行。此命令仅适用于本次封存的 trial 和 trial_seal.json，需要完整本地文件。先核验全包 SHA、D 参数、源码、S 和 DLL。仅允许不改变整数最优性条件的离线评价，禁止对其他实验的训练结果套用，禁止在原训练已完成评价时追加。程序沿用主入口的 env-d 子命令转发，实际城市见 urban_profile.city_profile() 和身份记录。

```powershell
python -B -m scripts.native_7200s env-d --run --urban-d-holdout --output "$r/holdout" *> "$r/holdout.log"
```

若重新审查逐请求物理账本，在新子目录中复制或只读链接原组的请求、部署、汇总、各方案 JSONL 与终态、派发节点和时钟 NPY，使用 prototype_verify.verify 重建资源及截止核验。该函数会新建输出，勿对已归档的原目录再次调用。
