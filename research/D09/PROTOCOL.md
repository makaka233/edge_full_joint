# D09　重构前 DirectMatrix 的短训

只切换部署策略。沿用 ENV_DEMAND01 的 MixDemand、每期 7,200 秒的连续仿真、D08 固定负载感知调度和原始系统奖励。每期部署，T 不介入。现有 D08 入口保留。

- 来源为 [五种子冷启动](https://github.com/makaka233/edge_full_joint/tree/2d86f127effbe9536f611ed1dc4d9065115ccd0e/research/COLD_START)。按[存档](https://github.com/makaka233/edge_full_joint/tree/46676aa13c1702d09ba8d23ab5a6f89f88ebd87c/runs/results/DST_cold_v2_4400/training/workers/paired)的 initial.json 核对 D 和价值基线。沿用 LEGACY_DST01 的 Learners.proposal 和 learn_block，S、T 仅随容器初始化，不参与决策或更新。
- 20261113 至 20261117 分别从随机权重开始。每个种子最多四个八期训练段，用历史 DS 序号派生流量及探索种子。每段从空系统开始，段内连续。只读已到达的历史，896 个分数加标准差 0.5 的高斯探索，原解码器覆盖各阶段并按正分补充。维持现有资源约束。
- 任意时刻全系统超过 2,500 个未完成请求持续 30 秒即停止该轨迹，保留快照，停止该种子后续训练。失败段不更新，不填奖励与时延。整段在正常后续到达下结清后，按原奖励调用一次旧更新。用各期末的未完成数确定每批首次结清的边界，等价于旧更新判断末个任务完成时间是否晚于动作时刻。32 期以后的配对训练不在短训范围。
- 评估复用 D08 的 126901 至 126904，每条四期，两种需求顺序各两条。固定网络均值解码，对比每个种子起点与最后实际更新的权重，零更新时共用一次评估。按完整结清轨迹数统计，只有成对结清时比较四期原奖励和及按请求加权的平均时延。重复使用的需求不作为新的泛化证据。
- 从项目根目录运行。已有当前原生构建时可直接指定该目录，本轮使用 runs/results/D08_IMPL01/build02。首次构建可运行 `python -B main.py prepare --build-dir runs/results/D09/build01`，再替换下方目录。结果目录须未被占用。

```powershell
python -B main.py --build-dir runs/results/D08_IMPL01/build02 physical --d09 --output runs/results/D09/run01
```
