# V5 Windows 复现

起点 4b618c606ff11d5221c7224c3beb81ed666b3d6b，预登记 eb4e0fda3b8519ebed9c97ae0b7d9596b1741f17，物理执行 53a98e0d9d58f789e512304c312736ea678784c1。从仓库根目录运行，Python 3.11.7、Torch 2.11.0+cpu、SciPy 1.17.1、NumPy 2.4.6、Matplotlib、pytest。保留 Git 原始字节。每个命令需给出新输出名，不覆盖旧目录。

## 公开数据复算，新增 0 GS

使用交付时的分支，可在相同 CPU 软件环境下执行。公开复算不需要原始模型、DLL 或 NPY。

```powershell
$r='runs/results/URBAN_D_VALUE_V5_20261213'
python -B -m edge_joint.native7200.validation.urban_v5_audit "$r/run" "$r/replay"
python -B -m edge_joint.native7200.validation.urban_v5_training "$r/run" "$r/train_redraw"
python -B -m edge_joint.native7200.validation.urban_v5_report "$r/run" "$r/holdout_redraw"
```

- audit 从初始网络、逐样本键与原始 Reward 重算全部 32 次更新和各版本推理评分。对实际二值矩阵重算整数目标，核对求解器证书、执行矩阵、时钟和物理收据。不重新证明整数全局最优。加 `--check-local` 则还需本机原件，逐张量核对模型与 Adam、逐服务核对推理阶段派发。
- training 将每个独立主窗画为单点，横轴为采集顺序。梯度分别属于完整网络参数和四个读出坐标，数值大小不能直接比较。
- report 以每条带上的 8 小时完整路径配对。路径内部连续，各检查点相互独立。按 report.json 的 decision 裁决，不按最佳检查点选型。

## 实际执行命令

下列 preflight、run、with_sites、training、report 均为本次输出名。重跑必须换新子目录。只有 --run 启动物理，按协议产生 368 GS。日志保存在同轮根目录。首次离线复核目录 verified 留在本机，补充专用节点评分后再次离线复算至 with_sites，原六份文件字节相同，另增 site_scores.csv。交付后一套。

```powershell
$r='runs/results/URBAN_D_VALUE_V5_20261213'
python -B -m scripts.native_7200s env-d --urban-d-v5 --preflight --output "$r/preflight"
python -B -m scripts.native_7200s env-d --urban-d-v5 --run --output "$r/run"
python -B -m edge_joint.native7200.validation.urban_v5_audit "$r/run" "$r/with_sites" --check-local
python -B -m edge_joint.native7200.validation.urban_v5_training "$r/run" "$r/training"
python -B -m edge_joint.native7200.validation.urban_v5_report "$r/run" "$r/report"
```

每轮先锁定 32 个动作，每 8 条同策略样本只更新一次。版本 v 对应已完成 8v 个单窗。每步写入 s{seed}_{policy}_v{version}.pt 后从新对象加载，下一批从恢复状态开始。A 恢复 Adam 全状态。B 是无动量显式均值更新，保留冻结底座、方向矩阵、尺度与四个可学习系数。预先指定的下一批键和 Torch 随机状态也随检查点保存。B 的 draw 由版本、方向序号及正负索引组成，完整八键见每轮 update 和 identity。程序在第 8 步结束。

原生 DLL 在 runs/results/URBAN_INFERENCE_20261213/study/2026122501/build/env_b_probe.dll，S 归档在 runs/results/NATIVE7200_FORMAL_20261212/13/formal336_seed13_14/seed13_evaluation.pt。需原 study 的 receipt、场景、构建清单和调度文件。哈希见 [identity.json](../../runs/results/URBAN_D_VALUE_V5_20261213/run/identity.json) 的 physics。目录清单含本机历史 city_services.json，实际生效城市使用 urban_inference.json、city_workloads.json 和 city_infrastructure.json。全量文件哈希见 [receipt.json](../../runs/results/URBAN_D_VALUE_V5_20261213/run/receipt.json)，各组 requests、terminal、hosts 和 ticks 等 NPY 及权重留在本机。主程序输出 SYNTHETIC_PROTOTYPE_ONLY 标记为合成城市原型，底层实际执行 7200 秒 C++ 物理。

账本绝对误差容限 1e−7，工作量误差 1e−6，容量 1e−8。均值需二次生成相同矩阵和目标，求解相对差距 0.0005。两臂均限时 30 秒，未认证动作触发中止。逐项验证请求、模型和矩阵指纹，不能用接近的时延替代。

## 相关回归

首次 16 项及早期防篡改和绘图检查 15 项均为以下测试的子集。请给 pytest 指定尚不存在的 basetemp 目录。

```powershell
$r='runs/results/URBAN_D_VALUE_V5_20261213'
python -B -m pytest -q -p no:cacheprovider tests/native7200/test_paired_readout.py tests/native7200/test_urban_v5_control.py tests/native7200/test_urban_v5_report.py tests/native7200/test_urban_v5_training.py tests/native7200/test_urban_v5_audit.py tests/native7200/test_urban_v4.py tests/native7200/test_urban_v4_step.py tests/native7200/test_urban_v4_report.py tests/native7200/test_bounded_density.py tests/native7200/test_row_policy.py tests/native7200/test_urban_v3.py tests/native7200/test_urban_step_review.py tests/native7200/test_urban_value.py tests/native7200/test_urban_value_physics.py tests/native7200/test_urban_credit.py tests/native7200/test_urban_credit_archive.py tests/native7200/test_urban_credit_blocks.py tests/native7200/test_urban_position.py tests/native7200/test_urban_position_evidence.py tests/native7200/test_urban_position_moves.py tests/native7200/test_urban_position_clocks.py tests/native7200/test_urban_density_evidence.py tests/native7200/test_density_head.py tests/native7200/test_urban_density_audit.py tests/native7200/test_urban_density_physics.py tests/native7200/test_graph_action.py tests/native7200/test_urban_graph.py tests/native7200/test_urban_graph_history.py tests/native7200/test_urban_graph_math.py tests/native7200/test_urban_profile.py tests/native7200/test_urban_review.py tests/native7200/test_urban_demand.py tests/native7200/test_urban_score_metrics.py tests/native7200/test_urban_score_physics.py tests/native7200/test_urban_score_audit.py --basetemp "$r/new_test_dir"
```
