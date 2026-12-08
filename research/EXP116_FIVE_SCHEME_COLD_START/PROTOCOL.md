# EXP116 冷启动版八场景冻结对比

比较停训后可恢复的 2,384 GS 冷启动策略与 EXP116 已登记的四个对照。复用上一轮八类场景的容量及工作量水平、种子 20261113 和 20261117、逐种子的 168 窗测试流和覆盖证书。S5 分别扫描 RAM 和 SSD。43 个名义水平对应 36 个实际环境，五方案共 360 条轨迹和 60,480 个冻结评价窗口。训练预算为 0 GS。 [上一轮协议](https://github.com/makaka233/edge_full_joint/blob/28ab9b216511911aa9aa5be3c903c46340b69fdd/research/EXP116_FIVE_SCHEME_FROZEN/PROTOCOL.md)

| 方案 | 执行策略 |
| --- | --- |
| P1 | 冷启动版 2,384 GS 的直接矩阵 D、学习调度 S 和自主 T |
| P2 | EXP115 历史 7,056 GS 整服务聚合权重，每两小时部署 |
| P3 | 冷启动版的 D 和 T，历史确定性阶段派发规则 |
| P4 | 历史 SAA/GASS 静态布局，冷启动版的 S |
| P5 | 冷启动版的 D 和 S，每两小时部署 |

先完成默认容量下的十条完整轨迹。每条轨迹核对原始请求身份、物理守恒、合法动作、调用次数和完整学习状态。比较用原判定截止与 8 秒尾窗。每个场景和种子按请求身份与同轮其他方案以及上一轮相同方案配对。P1 对 P5 用于观察相同 D/S 下的时机策略差异。P1 对历史 P1 用于比较整套策略，包含模型结构及训练预算差异。

报告分别保存完成与惩罚 E2E、惩罚 P99、原始 Reward、持有费、首部署费、后续切换费、总费、截尾、丢弃、严重 Reward 窗口、终态积压和布局变化。每个种子独立保留，场景级汇总可采用两种子等权平均。

冷启动训练源码为 `2d86f127effbe9536f611ed1dc4d9065115ccd0e`。上轮环境注册、权重与全部历史配对指标在本轮登记时封存，执行源码和文件校验值以本轮 `registration.json` 为准。原始结果写入 `runs/results/EXP116_FIVE_SCHEME_COLD_START/`。其中 `comparison.csv` 汇总逐种子指标，`paired_deltas.csv` 以同一场景和种子的 P1 为参考，`historical_deltas.csv` 比较本轮与上一轮同一方案。

```powershell
$root = 'runs/results/EXP116_FIVE_SCHEME_COLD_START'
python -m comparison.exp116_frozen.run register-cold-start --source <评价提交> --root $root
python -m comparison.exp116_frozen.run run --root $root --workers 6
```
