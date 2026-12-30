# H10 满 1000 次时暴露的失稳与完整层对照

[H10 训练与开发曲线](../../runs/results/REBUILD192/quartet_chart_1000/evidence.png)　[H7 延长对照](../../runs/results/REBUILD192/ext_trend_pair_1_1536/evidence.png)　[尚未完成的登记](EXTENDED.md)

**达到 1000 次非零更新，不能判定已摆脱过早平台。** H10 第 512 次三个面板曾同时没有失稳，随后发生严重回退。24 套共同单日系统第 896、960、1000 次的均时延为 62.803、0.490、177.320 秒，系统中位数依次 0.460、0.443、0.460 秒。后两次的差额主要来自同一个系统的复发。[真实资源和不可避免的积压](REPEAT_FAILURE.md)说明当时即使 S 最有利，给定矩阵也不能承载。

## 28 天真实开发评估

每行每策略均为 8 套系统，240,916,122 个请求。按所有请求计时，含最终结清。括号为曾出现帧末过万的系统数。表中两类 H7 和 H10 共用开发外源；训练时 H10 每批一个新系统、四条轨迹，另两版为两个新系统各两条，均为每批 4 回合 48 张部署。单种子 1931001。单元未结束，不挑选检查点用于交付。

| 已完成更新 | H7 共享层，秒 | H7 完整层，秒 | H10 完整层，秒 | H7 完整层快于共享层 |
|---|---:|---:|---:|---:|
| 48 | 1636.574 (8) | 1.940 (0) | 1.822 (1) | 8/8 |
| 512 | 9.030 (2) | 7.522 (3) | 1.775 (0) | 4/8 |
| 1000 | 2.132 (1) | 0.715 (0) | 41.078 (1) | 7/8 |
| 1536 | 1.395 (0) | 548293.260 (8) | 待查 | 0/8 |

H7 完整层 1536 的 8 个系统最终清空均超过 900 秒，帧末峰值为 10,622,841 个未完成请求。已观察到后续的部分恢复，不能将第 1536 次视为其最终性能。H10 第 1000 次长流的 499,418 个至少 128 秒的请求占请求数 0.2073%，占全部成本的 98.62%–98.75%。区间来自直方图桶边界。系统中位数 0.905 秒不能代表全体请求。即使最后清空很快也可能此前已发生严重阻塞。

## 实际训练信号

[原始批账](../../runs/results/REBUILD192/quartet_tail_1000/summary.json)重建 4000 个训练回合，4175448740 次请求执行。重放对数误差至多 2.89×10⁻¹⁴，参数变化范数核对最大差 6.60×10⁻¹⁷。失稳包括过万或末端清空超过 900 秒。以下投影针对涉及失稳臂的配对，按原始梯度或实际单位化后方向分别计算方向点积之和除以全方向平方范数之和。不同配对可能抵消，这不是梯度因果效应或方差。详见[后继系统试验](QUARTETSTEP_RESULTS.md)。

| 更新 | 失稳回合 | 所占原始成本 | 原始投影 | 实际方向投影 | 仅相关批次实际投影 |
|---|---:|---:|---:|---:|---:|
| 1–128 | 58/512 | 87.24% | 99.24% | 20.88% | 80.76% |
| 129–256 | 9/512 | 21.58% | 65.36% | 4.74% | 75.09% |
| 257–384 | 5/512 | 28.10% | 84.22% | 2.38% | 73.49% |
| 385–512 | 7/512 | 66.30% | 99.79% | 4.61% | 65.98% |
| 513–640 | 2/512 | 17.77% | 65.73% | 0.77% | 58.06% |
| 641–768 | 1/512 | 1.23% | 0.13% | 0.32% | 64.66% |
| 769–896 | 4/512 | 87.80% | 100.00% | 1.30% | 94.71% |
| 897–1000 | 33/416 | 97.89% | 100.00% | 8.01% | 94.99% |
| 1–1000 | 119/4000 | 84.23% | 99.96% | 5.33% | 79.26% |

接近 100% 的显示值为舍入。单位化确实削弱了全段大数值的影响，但失稳已再度集中于特定批次，不能说已保护原始回报或实际学习。不存在用单调变换或仅靠图轴变化就能证明保住原目标和排序的依据。

## 复现与版本

H10 启动 80932a47，H7 完整层 410f20ca、共享层 eee3a690。核对文件中保留完整版本、命令和逐系统摘要。各输出目录必须全新。

```powershell
python -B -m research.REBUILD192.quartet_eval --through 1000 --out quartet_eval_1000
python -B -m research.REBUILD192.quartet_chart --through 1000 --out quartet_chart_1000
python -B -m research.REBUILD192.quartet_tail --through 1000 --out quartet_tail_1000
python -B -m research.REBUILD192.duration_tail --through 1000 --out duration_tail_1000
python -B -m research.REBUILD192.extended_audit --source ext_full_1 --through 1536 --out ext_review_full_1_1536
python -B -m research.REBUILD192.extended_audit --source ext_simple_1 --through 1536 --out ext_review_simple_1_1536
python -B -m research.REBUILD192.extended_compare --full ext_review_full_1_1536 --simple ext_review_simple_1_1536 --out ext_compare_1_1536
python -B -m research.REBUILD192.extended_page --full ext_review_full_1_1536 --simple ext_review_simple_1_1536 --comparison ext_compare_1_1536 --out ext_trend_pair_1_1536
```

[三策略配对审计](../../runs/results/REBUILD192/quartet_eval_1000/report.json) · [两策略延长审计](../../runs/results/REBUILD192/ext_compare_1_1536/report.json) · [长尾](../../runs/results/REBUILD192/duration_tail_1000/summary.json)
