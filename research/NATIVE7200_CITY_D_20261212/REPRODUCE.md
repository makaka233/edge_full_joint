# 城市 D 复现说明

从主项目根目录运行，使用分支 `research/native7200-city-d-20261212`。父版本 `7503c64dffa98b01a003f0f225d19a3fab97d24e`。物理运行提交 `62759a246e25baf672ac578c7dc6f0f27f480b66`，复算模块和小型证据随其后续提交交付。使用含本说明的版本可同时运行与复算。后续提交没有改变物理代码。每次使用新的输出目录，原记录禁止覆盖。

## 本机条件

- Windows x64，Python 3.11.7、NumPy 2.4.6、PyTorch 2.11.0+cpu、Matplotlib 3.11.1、pytest 9.1.1。中文绘图用 Microsoft YaHei。字体、后端和版本会影响图像字节。
- 原型构建依赖已有项目便携 Zig 0.13.0，位置 `runs/results/NATIVE_7200S_WINDOWS/toolchain/ziglang/zig.exe`。编译器与生成物哈希见[构建记录](../../runs/results/NATIVE7200_CITY_D_20261212/study/2026122301/build/receipt.json)。私有生成的 C++ 副本及 DLL 保留在本轮 build 目录。未向系统安装程序。
- 运行依赖只读 `runs/results/NATIVE7200_FORMAL_20261212/13/formal336_seed13_14/seed13_evaluation.pt`。归档 SHA256 为 `fe58ebb67f03839eea172fee0eabbb2df31d8a6624efb1f3436a59744973169d`，只取 late_S，推理权重指纹见 [scheduler.json](../../runs/results/NATIVE7200_CITY_D_20261212/study/scheduler.json)。未上传权重。缺少该文件时仅执行预检、探针或离线复算，不能替换模型。
- 已入库的历史输入包括 `runs/results/NATIVE7200_ENV_C_20261212/study` 下的 scenario.json、preflight.json、day7/20261113/plans.json 和 `runs/results/NATIVE7200_PARAM_20261212/run1` 下的 cpu_summary.json、payload.csv。载荷与基准输入哈希由程序校验。不要修改这些记录或已有环境 C 的配置。
- 实跑前程序检查超过 12 GiB 的可用空间。执行池最多 6 个仿真并发、2 个组并发。此次从 study/identity.json 至 receipt.json 约 279 秒，包含构建、模拟、复核及写盘。多个对照共享前段，不能用该墙钟耗时预测长期训练时间。

## 最小复算及重新运行

~~~powershell
$base = "runs/results/NATIVE7200_CITY_D_20261212"
python -B -m scripts.native_7200s env-d --review "$base/study" --output "$base/check01"
~~~

复算只读。通过组内哈希、实际动作日历、计费和每期计分核验后，比较新目录与 [review](../../runs/results/NATIVE7200_CITY_D_20261212/review) 下的 daily、windows、contrasts、timing、payback、hardware 表。缺失逐请求数组时，review.json 报告 missing_large_files，跳过 services.csv 重建。原分服务表仍已提交。新建的 review.json 包含本次复算代码的哈希、物理版本及生成文件哈希。[portable.json](../../runs/results/NATIVE7200_CITY_D_20261212/portable.json) 记录了在同一台机器只导出暂存区 110 份 study 文件、移除对本地 103 份大数组及断点的依赖后运行的核对结果。六张 CSV 和三张 PNG 与全数据复算的 SHA256 一致。该检查验证输出可再生，不独立重演物理执行。

~~~powershell
python -B -m scripts.native_7200s env-d --preflight --output "$base/inputs01"
python -B -m scripts.native_7200s env-d --probe --output "$base/probe01"
# 下两行仅用于获准重新执行相同预算时
python -B -m scripts.native_7200s env-d --run --output "$base/repeat01"
python -B -m scripts.native_7200s env-d --review "$base/repeat01" --output "$base/recheck01"
~~~

重新运行应逐组对照 input.json 的外生与 ABI 指纹、plans.json、decision.json、verified.json 的终态指标与动作摘要、各臂的 terminal / ticks / hosts 数组哈希。不要要求包含运行时间、绝对路径、编译时间或后来提交号的文件逐字节相同。日期以日号为准，服务和节点编号从 0 开始，GS 编号从 1 开始。原始 hosts 数组为一基编号，0 表示未派发。费用与结算容差见 [复核代码](../../edge_joint/native7200/validation/prototype_report.py) 和[资源核验说明](VERIFICATION.md)。

## 本次命令记录

下列命令的目标都已存在，重跑时请改输出名和 pytest 的临时目录。前置 pre1 记录的是工作区提交前的父 HEAD。正式实验独立生成源清单、参数、构建探针和回执，以 study 目录的身份为准。

~~~powershell
python -B -m scripts.native_7200s env-d --preflight --output runs/results/NATIVE7200_CITY_D_20261212/pre1
python -B -m pytest -q -p no:cacheprovider tests/native7200/test_parameter_cpu.py tests/native7200/test_parameter_history.py tests/native7200/test_parameter_payload.py tests/native7200/test_parameter_study.py tests/native7200/test_city_demand.py tests/native7200/test_city_infrastructure.py tests/native7200/test_city_layouts.py tests/native7200/test_city_verify.py tests/native7200/test_city_value.py tests/native7200/test_environment_b_fork.py tests/native7200/test_configuration.py tests/native7200/test_migration_boundaries.py tests/native7200/test_city_report.py tests/native7200/test_config_audit.py tests/native7200/test_fixed_environment_b.py tests/native7200/test_prototype_city.py tests/native7200/test_prototype_layouts.py tests/native7200/test_prototype_demand.py tests/native7200/test_prototype_verify.py tests/native7200/test_environment_b_pair.py tests/native7200/test_environment_b_transfer.py --basetemp=runs/results/NATIVE7200_CITY_D_20261212/tests1
python -B -m scripts.native_7200s env-d --run --output runs/results/NATIVE7200_CITY_D_20261212/study
python -B -m pytest -q -p no:cacheprovider tests/native7200/test_parameter_cpu.py tests/native7200/test_parameter_history.py tests/native7200/test_parameter_payload.py tests/native7200/test_parameter_study.py tests/native7200/test_city_demand.py tests/native7200/test_city_infrastructure.py tests/native7200/test_city_layouts.py tests/native7200/test_city_verify.py tests/native7200/test_city_value.py tests/native7200/test_environment_b_fork.py tests/native7200/test_configuration.py tests/native7200/test_migration_boundaries.py tests/native7200/test_city_report.py tests/native7200/test_config_audit.py tests/native7200/test_fixed_environment_b.py tests/native7200/test_prototype_city.py tests/native7200/test_prototype_layouts.py tests/native7200/test_prototype_demand.py tests/native7200/test_prototype_verify.py tests/native7200/test_environment_b_pair.py tests/native7200/test_environment_b_transfer.py tests/native7200/test_prototype_report.py --basetemp=runs/results/NATIVE7200_CITY_D_20261212/tests2
python -B -m scripts.native_7200s env-d --review runs/results/NATIVE7200_CITY_D_20261212/study --output runs/results/NATIVE7200_CITY_D_20261212/review
~~~

[预检日志](../../runs/results/NATIVE7200_CITY_D_20261212/pre1.log) · [首批 134 项](../../runs/results/NATIVE7200_CITY_D_20261212/tests1.log) · [物理执行](../../runs/results/NATIVE7200_CITY_D_20261212/study.log) · [含复算的 137 项](../../runs/results/NATIVE7200_CITY_D_20261212/tests2.log) · [全数据复算](../../runs/results/NATIVE7200_CITY_D_20261212/review.log)。PowerShell 重定向日志采用 UTF-16LE。C++ 在标准错误输出 NATIVE_EVENTS 进度，Windows PowerShell 会附加 NativeCommandError 字样。实际进程退出码为 0，六组 VERIFIED 和末行 COMPLETE 及 receipt.json 一致。没有用该日志替代守恒或结果检查。

## 本地证据

每组路径为 `runs/results/NATIVE7200_CITY_D_20261212/study/<硬件键或scalar>/<需求键>/`。requests.npy、各臂的 *_hosts.npy、*_ticks.npy、*_terminal.npy 和四组 fork.chk 共约 3.25 GiB。本机保留，逐文件 SHA256 在对应 hashes.json，六组清单的 SHA256 在 [receipt.json](../../runs/results/NATIVE7200_CITY_D_20261212/study/receipt.json)。其余小型原始表、每期 JSONL、输入指纹、动作、账本和图已纳入版本控制。临时编译缓存和虚构绘图测试均不作为研究结果。
