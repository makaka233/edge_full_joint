# 冻结运行配置

这些是EXP115实际生效的EXP114环境与训练配置。`identity.json`记录来源、SHA256及基准提交。

- `resources.json`：原EXP114节点与阶段表，逐字节复制。
- `environment.json`：work060校准配置。
- `user_lifecycle.json`：EXP115沿用的动态用户配置。
- `learning.json`：实际解析后的D/S配置，免于读取历史协议。
- `workload.json`：原计算倍率与内部数据目录；加载时将JSON三元组还原为tuple键。

底层仍读取未改动的`configs/world.json`和`experiment.json`，然后按原顺序适配。实际人数与请求来自UserPlan，不能以world.json旧users字段代替。

不得为清理或改善曲线修改这些配置；新研究使用独立协议和输出目录。
