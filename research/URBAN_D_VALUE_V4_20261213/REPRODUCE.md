# Windows 复算与实际执行

入口沿用仓库根目录的 scripts.native_7200s env-d。预登记提交 7d34d4b1bdec458dc3d506a2f160d8a9103b6c40，物理执行提交 c58ef9320ba5c49bdea04e1b8910ebc40ed8069c。使用原 Windows Python 3.11.7、Torch 2.11.0+cpu、NumPy 2.4.6、SciPy 1.17.1、Matplotlib、pytest。无需改系统或安装 CUDA。Git 需保留原始字节。以下命令均从工程根目录执行。输出必须使用新名称，日志也应避免覆盖。

## 公开证据复算，0 GS

```powershell
$r='runs/results/URBAN_D_VALUE_V4_20261213'
python -B -m edge_joint.native7200.validation.urban_v4_audit "$r/run" "$r/replay"
python -B -m edge_joint.native7200.validation.urban_v4_report "$r/run" "$r/redraw"
```

第一条从初始化、随机键和真实训练账本重算连续采样、整数目标、梯度及 Adam 更新，核验训练动作和冻结矩阵，不需要模型、DLL 或重新求解。第二条检查冻结评价的逐窗和逐服务账本，再生成配对数据与图。检查使用原求解器给出的界，不独立证明最优性。若有本机全部原件，可在审计命令末尾加 `--check-local`，核验二进制文件哈希并统计各推理阶段派发。本轮两个离线输出名分别为 verified（带本机检查）、report。

## 本机实际执行

原运行使用以下程序与参数，命令所列 preflight 和 run 已封存，复跑请换新的子目录。预检只使用临时合成回报验证梯度，不产生物理结果。第二条实际运行会新增 176 GS，不属于离线复核。

```powershell
$r='runs/results/URBAN_D_VALUE_V4_20261213'
python -B -m scripts.native_7200s env-d --urban-d-v4 --preflight --output "$r/preflight"
python -B -m scripts.native_7200s env-d --urban-d-v4 --run --output "$r/run"
python -B -m edge_joint.native7200.validation.urban_v4_report "$r/run" "$r/report"
python -B -m edge_joint.native7200.validation.urban_v4_audit "$r/run" "$r/verified" --check-local
```

保留标准输出和错误流，日志名对应各步骤。脚本先运行四组独立单窗训练，再一次生成全部冻结计划。任何证书或核验失败会留下 failure.json 并中断。不要把独立训练拼接为时间序列。每条评价路径的四窗连续，窗口结束后仅计算原 1.50001 秒尾部。每个路径的初始安装不收费，后续无切换。

### 依赖及存放

- 原城市与运行依赖见 [identity.json](../../runs/results/URBAN_D_VALUE_V4_20261213/run/identity.json) 和 [收据](../../runs/results/URBAN_D_VALUE_V4_20261213/run/receipt.json)。原生引擎在 runs/results/URBAN_INFERENCE_20261213/study/2026122501/build/env_b_probe.dll，冻结 S 在 runs/results/NATIVE7200_FORMAL_20261212/13/formal336_seed13_14/seed13_evaluation.pt。需保留原 study 的 receipt、场景、构建清单与调度身份。缺少原件不能重跑物理。identity 中对整个配置目录做清单，含本机额外的 city_services.json，生效城市使用 city_workloads.json、city_infrastructure.json 和 urban_inference.json。
- 四个模型与优化器在本轮 run/s15_H.pt、s15_L.pt、s16_H.pt、s16_L.pt。含探索模式、尺度、偏移、参数、优化器、计数与随机状态。训练和评价原始请求、终态、派发节点与时刻等 NPY 文件留在各需求键子目录。全量哈希见收据。仓库不上传大文件。初始网络可由 CPU 单线程与种子确定性重建。
- 重跑时以实际的模型、矩阵和请求指纹逐项比对。连续指标的账本复算容差为绝对 1e−7，时钟工作量误差限 1e−6、容量误差限 1e−8。求解器、并行浮点环境或库版本变化可能影响近似矩阵。换机后不能用接近的平均时延代替身份核验。

## 测试

首次 10 项检查只运行 test_urban_v4_step.py 和 test_urban_v4_report.py，输出 step_tests.log。完整相关回归如下。

```powershell
$r='runs/results/URBAN_D_VALUE_V4_20261213'
python -B -m pytest -q -p no:cacheprovider tests/native7200/test_urban_v4.py tests/native7200/test_urban_v4_step.py tests/native7200/test_urban_v4_report.py tests/native7200/test_bounded_density.py tests/native7200/test_row_policy.py tests/native7200/test_urban_v3.py tests/native7200/test_urban_step_review.py tests/native7200/test_urban_value.py tests/native7200/test_urban_value_physics.py tests/native7200/test_urban_credit.py tests/native7200/test_urban_credit_archive.py tests/native7200/test_urban_credit_blocks.py tests/native7200/test_urban_position.py tests/native7200/test_urban_position_evidence.py tests/native7200/test_urban_position_moves.py tests/native7200/test_urban_position_clocks.py tests/native7200/test_urban_density_evidence.py tests/native7200/test_density_head.py tests/native7200/test_urban_density_audit.py tests/native7200/test_urban_density_physics.py tests/native7200/test_graph_action.py tests/native7200/test_urban_graph.py tests/native7200/test_urban_graph_history.py tests/native7200/test_urban_graph_math.py tests/native7200/test_urban_profile.py tests/native7200/test_urban_review.py tests/native7200/test_urban_demand.py tests/native7200/test_urban_score_metrics.py tests/native7200/test_urban_score_physics.py tests/native7200/test_urban_score_audit.py --basetemp "$r/unused_test_dir"
```

pytest 会管理 basetemp，请指定尚未存在的目录。本次相关回归包含公开物理证据复算，不是全项目测试。
