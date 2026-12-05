# EXP125R1 长期价值零GS实测结果

本文件由固定协议的全部18次历史回放与3次冻结外部历史预测生成。新物理GS=0。
不同历史转移2016条/臂（同一轨迹内相关，不是独立同分布样本）；old_once呈现2016次，old_replay/cross_block各22176次；每臂252次优化。

| 范围 | 方法 | V MAE | 已选择Q MAE | 因果均值基线MAE |
|---|---|---:|---:|---:|
| all | old_once | 403.046334 | 403.088965 | 148.286343 |
| all | old_replay | 394.623419 | 394.649877 | 148.286343 |
| all | cross_block | 348.343106 | 348.590281 | 148.286343 |
| A_pressure | old_once | 669.769261 | 669.715722 | 383.209232 |
| A_pressure | old_replay | 643.973759 | 643.939573 | 383.209232 |
| A_pressure | cross_block | 613.403293 | 613.552758 | 383.209232 |
| cpu_overload | old_once | 1025.423371 | 1024.347179 | 717.071332 |
| cpu_overload | old_replay | 1008.481330 | 1007.341108 | 717.071332 |
| cpu_overload | cross_block | 905.720553 | 904.922229 | 717.071332 |
| external | old_once | 233.054638 | 233.699582 | 150.069301 |
| external | old_replay | 230.941256 | 232.047223 | 150.069301 |
| external | cross_block | 189.932042 | 189.805359 | 150.069301 |

| 历史job | old_once V MAE | old_replay V MAE | cross_block V MAE | cross_block Q MAE | 因果均值MAE |
|---|---:|---:|---:|---:|---:|
| train.A.20320111 | 449.527516 | 405.327915 | 414.384542 | 414.647133 | 210.913323 |
| train.A.20320112 | 890.011006 | 882.619603 | 812.422045 | 812.458384 | 555.505140 |
| train.B.20320111 | 205.565870 | 205.614170 | 161.316962 | 161.620025 | 11.096723 |
| train.B.20320112 | 195.847586 | 196.190629 | 157.333747 | 157.715490 | 21.808001 |
| train.C.20320111 | 344.769291 | 344.105569 | 275.557798 | 275.764876 | 31.452205 |
| train.C.20320112 | 332.556737 | 333.882630 | 269.043543 | 269.335777 | 58.942665 |

固定价值子门槛：passed=false。

- all_prequential_V_and_Q_better_than_both_controls: True
- all_prequential_V_and_Q_better_than_causal_mean: False
- A_pressure_no_worse: False
- cpu_overload_no_worse: False
- external_V_and_Q_better_than_controls: True
- external_V_and_Q_better_than_causal_mean: False

这里只评价长期事实回报预测。跨块回报已发生后的修订可以正确，并不保证当前V/Q已经学会长期判断。T不同候选的真实收益排序仍需通过阶段A以后才允许进行的物理分叉；本批数据不能给未执行动作制造标签。

原始预测、每次目标修订、版本、优化记录、模型和逐世界不平滑图位于runs/results/EXP125R1/value_replay。评价固定使用末检查点，不按测试结果选择模型。
