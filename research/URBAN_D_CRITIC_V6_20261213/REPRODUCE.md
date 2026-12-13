# V6 复现与失败日志

本轮在同一工作目录运行。源码预登记 b6108dcf37e8e195b6ae6cec34aa41c1afe079f5，独立评价执行 cdc54818058140e7e4e1439dba22199ef440e716，复核模块 4b4b518eb5ab56febf4d93191f14846c969337e3。工作目录为仓库根目录，Windows PowerShell。环境见[运行身份](../../runs/results/URBAN_D_CRITIC_V6_20261213/sealed/identity.json)。Python 3.11.7、PyTorch 2.11.0+cpu、NumPy 2.4.6、SciPy 1.17.1、Matplotlib 和 pytest。保留 Git 文件字节，不要转换行尾。脚本要求输出到本轮目录下的全新子目录，原始实验和旧输出不可覆盖。

## 只读复算，新增 0 GS

在交付分支执行。仅使用 Git 中的 V5 训练记录与 V6 公开文件，无需 DLL 或旧权重。拟合五个诊断模型并逐条核对锁定预测、优化器更新记录、配对排名、频率子集和物理下界。由于采用严格相等检查，浮点库或环境不同可能使重放停止。失败时保留输出。

```powershell
$r='runs/results/URBAN_D_CRITIC_V6_20261213'
python -B -m edge_joint.native7200.validation.urban_critic_report "$r/sealed" "$r/run" "$r/recheck"
```

本机若另有原始 NPY 和诊断用 PT，可以在复算命令末尾指定 --local，并改用另一个新目录，额外校验原件哈希，复原阶段派单。公开版本直接提供 [dispatch.csv](../../runs/results/URBAN_D_CRITIC_V6_20261213/report/dispatch.csv)。公开数据可复算锁定结果，无法脱离依赖重新运行原生仿真。

## 完整物理重跑，会新增 96 个独立窗口

仅在原始运行依赖齐全时使用。启动前需要再次指定全新输出名。两条命令使用同一 Git HEAD，期间不要更改源码。再次运行生成的锁定批次通过 --forecast 引用。锁定的历史批次和另一个源码提交不允许混用。重跑复核时将上一节的 sealed 和 run 一起换为新名字。

```powershell
$r='runs/results/URBAN_D_CRITIC_V6_20261213'
python -B -m scripts.native_7200s env-d --urban-d-v6 --preflight --output "$r/new_lock"
if ($LASTEXITCODE -ne 0) { throw 'Preflight failed' }
python -B -m scripts.native_7200s env-d --urban-d-v6 --run --forecast "$r/new_lock" --output "$r/new_run"
```

本机只读物理原件如下。

- C++ DLL 位于 `runs/results/URBAN_INFERENCE_20261213/study/2026122501/build/env_b_probe.dll`，SHA256 为 de789d13b129ff240645cd97d913e18c9babaaafae5b070ba320cf3201a893a3。依赖同目录构建收据及上级 study 的原场景、收据与调度器清单。
- S24 原件位于 `runs/results/NATIVE7200_FORMAL_20261212/13/formal336_seed13_14/seed13_evaluation.pt`，SHA256 为 fe58ebb67f03839eea172fee0eabbb2df31d8a6624efb1f3436a59744973169d。使用冻结 S24，保持原资源先验，探索率零。S24 参数指纹 ef9679dc4bed8bee31b4ea0ff1ec2f616db1a26f1dd22c3bfd2f3e6328103067。
- V6 本机 sealed 目录保留五份离线诊断 PT，run 的八个请求目录保留 296 份 NPY，约 797.46 MiB。各文件哈希见[锁定收据](../../runs/results/URBAN_D_CRITIC_V6_20261213/sealed/receipt.json)和[运行收据](../../runs/results/URBAN_D_CRITIC_V6_20261213/run/receipt.json)。不提供这些二进制文件的 Git 副本。
- 训练档案位于 `runs/results/URBAN_D_VALUE_V5_20261213/run`。本轮公开锁定文件 SHA256 为 18cd2ed640a629c3cf0df395f8223777894a8c9686ccabee57041d46d52c7e49。物理运行收据 SHA256 为 5c8e1f20e90e8ffb8ec1484f2960340914ef83de4675d425acba49ef9cc00761。

## 实际执行命令和错误

下列为本轮已执行的最终命令记录，目录已占用。重复执行要修改输出名。测试的 --basetemp 也必须指定新路径。

```powershell
$r='runs/results/URBAN_D_CRITIC_V6_20261213'
python -B -m scripts.native_7200s env-d --urban-d-v6 --preflight --output "$r/sealed"
python -B -m scripts.native_7200s env-d --urban-d-v6 --run --forecast "$r/sealed" --output "$r/run"
python -B -m edge_joint.native7200.validation.urban_critic_report "$r/sealed" "$r/run" "$r/report" --local
python -B -m edge_joint.native7200.validation.urban_critic_report "$r/sealed" "$r/run" "$r/public"
python -B -m pytest -q -p no:cacheprovider tests/native7200/test_paired_readout.py tests/native7200/test_urban_v5_control.py tests/native7200/test_urban_v5_report.py tests/native7200/test_urban_v5_training.py tests/native7200/test_urban_v5_audit.py tests/native7200/test_urban_v4.py tests/native7200/test_urban_v4_step.py tests/native7200/test_urban_v4_report.py tests/native7200/test_bounded_density.py tests/native7200/test_row_policy.py tests/native7200/test_urban_v3.py tests/native7200/test_urban_step_review.py tests/native7200/test_urban_value.py tests/native7200/test_urban_value_physics.py tests/native7200/test_urban_credit.py tests/native7200/test_urban_credit_archive.py tests/native7200/test_urban_credit_blocks.py tests/native7200/test_urban_position.py tests/native7200/test_urban_position_evidence.py tests/native7200/test_urban_position_moves.py tests/native7200/test_urban_position_clocks.py tests/native7200/test_urban_density_evidence.py tests/native7200/test_density_head.py tests/native7200/test_urban_density_audit.py tests/native7200/test_urban_density_physics.py tests/native7200/test_graph_action.py tests/native7200/test_urban_graph.py tests/native7200/test_urban_graph_history.py tests/native7200/test_urban_graph_math.py tests/native7200/test_urban_profile.py tests/native7200/test_urban_review.py tests/native7200/test_urban_demand.py tests/native7200/test_urban_score_metrics.py tests/native7200/test_urban_score_physics.py tests/native7200/test_urban_score_audit.py tests/native7200/test_urban_v6.py tests/native7200/test_urban_v6_frequency.py tests/native7200/test_urban_v6_metrics.py tests/native7200/test_urban_critic_report.py --basetemp "$r/final-tmp"
```

[物理日志](../../runs/results/URBAN_D_CRITIC_V6_20261213/physical.log) · [锁定日志](../../runs/results/URBAN_D_CRITIC_V6_20261213/sealed.log) · [本机复算](../../runs/results/URBAN_D_CRITIC_V6_20261213/report.log) · [公开复算](../../runs/results/URBAN_D_CRITIC_V6_20261213/public.log) · [测试日志](../../runs/results/URBAN_D_CRITIC_V6_20261213/final.log)

1. 首轮预检 0aeab1d02ac60bfcebe110664d06625d880e6bc1 使用 preflight 目录。[首次物理启动](../../runs/results/URBAN_D_CRITIC_V6_20261213/run.log)混用了 --run 和 --review，参数解析拒绝执行，新增 0 GS。改为 --forecast，加入 CLI 测试。修正前后锁文件逐字节相同，见[首次预检收据](../../runs/results/URBAN_D_CRITIC_V6_20261213/preflight/receipt.json)。
2. [首次事后复算](../../runs/results/URBAN_D_CRITIC_V6_20261213/audit.log)读 CSV 时混用了字符串和整数需求键，触发断言。统一键类型后单独复算成功，未改物理结果，新增 0 GS。
