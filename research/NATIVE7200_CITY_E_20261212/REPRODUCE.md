# 环境 E 复算和干净重跑

从 Windows 项目根目录运行，使用包含本说明的 `research/native7200-city-e-20261212`。沿用[环境 D 的运行依赖与模型身份](../NATIVE7200_CITY_D_20261212/REPRODUCE.md)，Python 3.11.7、NumPy 2.4.6、PyTorch 2.11.0+cpu、Zig 0.13.0、Matplotlib 3.11.1。需要完整 Git 工作树及既有小型参考记录。命令使用新的输出名，任何已有实验目录都禁止覆盖。独立运行与核算统一通过 scripts.native_7200s 进入。

## 不运行物理、无需模型的复算

~~~powershell
$r = "runs/results/NATIVE7200_CITY_E_20261212"
python -B -m scripts.native_7200s env-e --review "$r/study2" --output "$r/offline01"
~~~

从 Git 中的 D/E 输入指纹、每期账本、费用和验证回执重建 daily.csv、periods.csv、contrasts.csv、layout_overlap.csv 及两图。预期 KEEP in range 0 4。大数组不齐时，review.json 的 trace_arm_days 显示实际复核了多少个主对照臂日。缺失轨迹对应的跨节点次数、载荷分解与固定路径估算无法从小型账本独立重建。可读取本轮已提交的分解结果。

[离线检查](../../runs/results/NATIVE7200_CITY_E_20261212/portable.json)仅从 Git 暂存区导出两轮的 189 份小型运行文件，临时将复算函数的 D 引用路径指向该副本，未加载本地大数组。四份 CSV 和两图与本机全量审核的 SHA256 一致。绘图字节依赖本机字体与库版本，异机优先对照 CSV 数值。

## 干净运行

~~~powershell
python -B -m scripts.native_7200s env-e --preflight --output "$r/inputs01"
python -B -m scripts.native_7200s env-e --probe --output "$r/probe02"
python -B -m scripts.native_7200s env-e --run --output "$r/repeat01"
python -B -m scripts.native_7200s env-e --review "$r/repeat01" --output "$r/recheck01"
~~~

第三行使用 288 GS。只需一份 E 完整运行即可。无需首轮失败断点，无需从 study 恢复。运行前至少留出 12 GiB。模型归档 `runs/results/NATIVE7200_FORMAL_20261212/13/formal336_seed13_14/seed13_evaluation.pt` 和项目便携 `runs/results/NATIVE_7200S_WINDOWS/toolchain/ziglang/zig.exe` 仅在本地。模型 SHA256 为 `fe58ebb67f03839eea172fee0eabbb2df31d8a6624efb1f3436a59744973169d`。无模型时不能重跑物理。

比较各硬件和需求下 input.json、plans.json 与逐期终态指纹。不同运行不要求含有执行耗时、输出目录和提交号的文件整体字节一致。完整本地数组位于 study2/硬件键/需求键 下，共约 2.48 GiB。每组 hashes.json 封存请求、宿主、阶段时钟和终态指纹。旧 D 的 requests.npy 和轨迹仅用于逐请求复算旧对照，清洁运行启动依赖旧小型文件。首轮 study 另有约 1.24 GiB 失败与成功现场，继续只读保留。

## 本轮命令及故障

~~~powershell
python -B -m scripts.native_7200s env-e --probe --output runs/results/NATIVE7200_CITY_E_20261212/probe1
python -B -m pytest -q -p no:cacheprovider tests/native7200/test_city_e.py tests/native7200/test_prototype_city.py tests/native7200/test_environment_b_fork.py --basetemp=runs/results/NATIVE7200_CITY_E_20261212/tests1
python -B -m scripts.native_7200s env-e --run --output runs/results/NATIVE7200_CITY_E_20261212/study
python -B -m scripts.native_7200s env-e --run --output runs/results/NATIVE7200_CITY_E_20261212/study2 --reuse runs/results/NATIVE7200_CITY_E_20261212/study
python -B -m pytest -q -p no:cacheprovider tests/native7200/test_parameter_cpu.py tests/native7200/test_parameter_history.py tests/native7200/test_parameter_payload.py tests/native7200/test_parameter_study.py tests/native7200/test_city_demand.py tests/native7200/test_city_infrastructure.py tests/native7200/test_city_layouts.py tests/native7200/test_city_verify.py tests/native7200/test_city_value.py tests/native7200/test_environment_b_fork.py tests/native7200/test_configuration.py tests/native7200/test_migration_boundaries.py tests/native7200/test_city_report.py tests/native7200/test_config_audit.py tests/native7200/test_fixed_environment_b.py tests/native7200/test_prototype_city.py tests/native7200/test_prototype_layouts.py tests/native7200/test_prototype_demand.py tests/native7200/test_prototype_verify.py tests/native7200/test_environment_b_pair.py tests/native7200/test_environment_b_transfer.py tests/native7200/test_prototype_report.py tests/native7200/test_city_e.py tests/native7200/test_city_e_metrics.py tests/native7200/test_city_e_review.py --basetemp=runs/results/NATIVE7200_CITY_E_20261212/tests2
python -B -m scripts.native_7200s env-e --review runs/results/NATIVE7200_CITY_E_20261212/study2 --output runs/results/NATIVE7200_CITY_E_20261212/review
python -B -m pytest -q -p no:cacheprovider tests/native7200/test_parameter_cpu.py tests/native7200/test_parameter_history.py tests/native7200/test_parameter_payload.py tests/native7200/test_parameter_study.py tests/native7200/test_city_demand.py tests/native7200/test_city_infrastructure.py tests/native7200/test_city_layouts.py tests/native7200/test_city_verify.py tests/native7200/test_city_value.py tests/native7200/test_environment_b_fork.py tests/native7200/test_configuration.py tests/native7200/test_migration_boundaries.py tests/native7200/test_city_report.py tests/native7200/test_config_audit.py tests/native7200/test_fixed_environment_b.py tests/native7200/test_prototype_city.py tests/native7200/test_prototype_layouts.py tests/native7200/test_prototype_demand.py tests/native7200/test_prototype_verify.py tests/native7200/test_environment_b_pair.py tests/native7200/test_environment_b_transfer.py tests/native7200/test_prototype_report.py tests/native7200/test_city_e.py tests/native7200/test_city_e_metrics.py tests/native7200/test_city_e_review.py --basetemp=runs/results/NATIVE7200_CITY_E_20261212/tests3
~~~

首轮运行提交为 `61f1ac350efc6ee9b6ade139f89970d26167c45c`，恢复提交为 `48d8e40be7740438fe0cd4ef832646c0bdb16ffd`。前置探针运行时 HEAD 尚在城市 D，以两个实验各自编译的 build/receipt.json 及 inter_probe.csv 为实际依据。[原协议](PROTOCOL.md) · [失败及预算变更](RECOVERY.md) · [新进程断点回读](../../runs/results/NATIVE7200_CITY_E_20261212/checkpoint_check.json) · [首轮失败日志](../../runs/results/NATIVE7200_CITY_E_20261212/study.log) · [恢复执行日志](../../runs/results/NATIVE7200_CITY_E_20261212/study2.log) · [151 项针对性回归](../../runs/results/NATIVE7200_CITY_E_20261212/tests3.log) · [逐请求复核日志](../../runs/results/NATIVE7200_CITY_E_20261212/review.log)。

恢复命令中的 --reuse 只适用于保有首轮完整本机现场和 UTF-16LE 日志的情况。原始检查点没有用于生成 study2 的续接轨迹。已完成的静态三臂分别复制回原数组和 JSONL 重新核对，未成功的分支均从午夜重新执行。两组独立输入的 10 点边界与首次已结算终态完全吻合。首轮失败原因未定位。Zig 首次构建缓存出现 libunwind 的 dllexport 重声明警告，未阻断 DLL 构建。PowerShell 进度日志可能标记标准错误输出，首轮确实退出 1，恢复运行和离线复核均退出 0。
