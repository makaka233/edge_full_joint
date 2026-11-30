# EXP093 D/S 联合长训历史图

本次仅读取原日志绘图，未运行训练或仿真，未修改原实验结论。
实验：work060，种子20261113与20261117；各5040环境步、630次D更新、40320次S更新；T更新0。原训练是630个8步回合。

![原始训练曲线](../../runs/results/EXP093/figures/ds_joint_training_raw_reward_e2e.png)

![固定验证曲线](../../runs/results/EXP093/figures/ds_joint_fixed_reward_e2e.png)

Reward直接使用原reward_raw，不重算为后续实验的奖励。时延使用真实完成时延和惩罚时延各自的请求分子/分母；固定验证汇总全部4场景的请求，不平均场景均值。全部原始点保留，无平滑、无删点。

源数据：seed20261113/和seed20261117/下的train.jsonl、fixed.jsonl与proof.json；绘图数值及源SHA256见runs/results/EXP093/ds_history_plot_data.json。

复现：`C:\tool\python\python.exe scripts/exp093_plot_ds_history.py`。该命令仅绘图。
