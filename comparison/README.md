# 对比方案物理适配

当前入口为`python -m edge_joint`，两方案训练与恢复位于`edge_joint/matched_service.py`。聚合物理适配保留在`monolithic_service/environment.py`。

聚合方案CPU/RAM/SSD分别求和，每请求只调度并计算一次，内部阶段通信为零；分阶段方案保留逐阶段调度和真实内部通信。

旧EXP029等比较入口与一次性工具已归档，见`runs/archive/PATH_INDEX.csv`及清理前远程恢复分支。EXP116暂停；没有完成五方案或八场景正式比较。
