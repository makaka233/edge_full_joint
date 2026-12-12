# 城市 F 复算说明

在项目根目录使用提交 3d49c8afb52151738eefc7009a6af8a9c1c36ede 或包含同一数学源码的交接版本。使用本机原有 Python 3.11、NumPy、SciPy（需 scipy.optimize.milp）和 Matplotlib，中文图使用 Microsoft YaHei。版本细节见[运行身份](../../runs/results/NATIVE7200_CITY_F_20261212/design/identity.json)。保留仓库内城市 D study 和 E study2 的已跟踪清单、布局及请求指纹。无需模型、编译、网络或修改系统配置。

## 原始命令

~~~powershell
python -B -m scripts.native_7200s env-f --design --output runs/results/NATIVE7200_CITY_F_20261212/design
python -B -m pytest -q -p no:cacheprovider tests/native7200/test_parameter_cpu.py tests/native7200/test_parameter_history.py tests/native7200/test_parameter_payload.py tests/native7200/test_parameter_study.py tests/native7200/test_city_demand.py tests/native7200/test_city_infrastructure.py tests/native7200/test_city_layouts.py tests/native7200/test_city_verify.py tests/native7200/test_city_value.py tests/native7200/test_environment_b_fork.py tests/native7200/test_configuration.py tests/native7200/test_migration_boundaries.py tests/native7200/test_city_report.py tests/native7200/test_config_audit.py tests/native7200/test_fixed_environment_b.py tests/native7200/test_prototype_city.py tests/native7200/test_prototype_layouts.py tests/native7200/test_prototype_demand.py tests/native7200/test_prototype_verify.py tests/native7200/test_environment_b_pair.py tests/native7200/test_environment_b_transfer.py tests/native7200/test_prototype_report.py tests/native7200/test_city_e.py tests/native7200/test_city_e_metrics.py tests/native7200/test_city_e_review.py tests/native7200/test_city_f_math.py tests/native7200/test_city_f_packing.py tests/native7200/test_city_f_shared.py tests/native7200/test_city_f_paths.py tests/native7200/test_city_f_resources.py --basetemp=runs/results/NATIVE7200_CITY_F_20261212/tests2
~~~

运行日志在 [design.log](../../runs/results/NATIVE7200_CITY_F_20261212/design.log) 和 [tests2.log](../../runs/results/NATIVE7200_CITY_F_20261212/tests2.log)。设计命令与回归独立执行。188 项定向回归通过，含 37 项本轮测试。未跑全仓库历史测试。预演使用当前工作树、尚无单独源码提交，补充需求构成分解后用上述 SHA 重算。预演与提交版的 18 项回执文件只有源码身份与新增分解的日程表不同，原有布局、输入、门槛、容量证书、单请求与共享下界文件逐字节相同。预演结果仅保留在本机同轮 preview 目录，不能用其父版本标记替代本轮提交。

初步开发时整链直接求解有超时，改用节点子集整数证书。贪心初始化曾遇到对整数剩余容量原地减去小数的类型错误，改用浮点工作副本，资源可行性继续由独立整数证明和原合法性检查交叉核对。两个问题均在计算结论前处理，未使用任何不完整结果。这里的 GS=0 指本轮未推进 C++ 事件时间、无新物理试验及训练。解析重建原请求与原测试集的工程单测分开统计。

## 再执行

每次用全新子目录，主程序拒绝覆盖。下例的 replay1 可换成后续序号。

~~~powershell
python -B -m scripts.native_7200s env-f --design --output runs/results/NATIVE7200_CITY_F_20261212/replay1
~~~

两份回执分别校验，不要求运行提交、路径或 MILP 的并列最优见证逐字节一致。容量临界点以有理数和整数上下界证书为准。检查指纹、计数和布局合法性，浮点差异复核到 1e-9 ms。若不同环境求解器限时未找到紧点布局，入口将中止，不能用超时判定无解。

~~~powershell
$dir = 'runs/results/NATIVE7200_CITY_F_20261212/design'
$receipt = Get-Content -Raw -Encoding utf8 "$dir/receipt.json" | ConvertFrom-Json
foreach ($entry in $receipt.hashes.PSObject.Properties) {
    $file = Join-Path $dir $entry.Name
    if ((Get-FileHash -Algorithm SHA256 -LiteralPath $file).Hash -ne $entry.Value) { throw $file }
}
Import-Csv "$dir/schedules.csv" | Select-Object hardware, reference_key, kind, timing_gain_ms_eq, first_factor, max_mix_factor
~~~

## 证据解释

- 每个硬件目录 scenario.json 保留实际数学配置。reference_*.json 包含历史请求字节指纹、12×32×10 次数、搜索键、评分摘要、各轮矩阵及四条完整布局序列。28×32 布尔阵按行、每字节高位在先打包，见 [city_f_plan.py](../../edge_joint/native7200/validation/city_f_plan.py)。
- schedules.csv 中的下界和 feasible_idle_ms 是全日请求加权的纯空载时延。后者取 A 或 B 的常驻矩阵，并非集合内最优。日程列按 12 个周期等权，含费用。best_change 和 first_route 的索引按 A、C 或 A、B、C、D 的顺序，取各自第 1、5、9 期矩阵首次出现的顺序去重，零基编号。两列只考虑有变化的序列，最优动态增益允许不变。
- plans.csv 的 gs 是原 12 期每期的解析映射。没有执行原调度器，无真实逐请求完成表、P99 或训练曲线。费用的脚本口径与原 fees 核对，分析式在 [city_f_math.py](../../edge_joint/native7200/validation/city_f_math.py)，执行入口为 [city_f.py](../../edge_joint/native7200/validation/city_f.py)。
- traffic 例子可读 scenario.json 的 hardware。链 [0,1,2] 只改变阶段 1。以 i=8 或 9 为原节点、j=10 为目的节点。计算 work_by_host_CU[1][i]/cpu_CU_s[i] 与 j 的差，乘 1000。链路项使用 environment_b_build.routes(hw)[2] 的 i→10 和 10→i 秒/Mbit，分别乘 input_Mbit[1] 与 input_Mbit[2] 再乘 1000。无竞争计算，未假设实际请求都如此派发。
