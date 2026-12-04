# 完整服务聚合部署与动态任务调度

`environment.py`保留EXP115实际物理适配。CPU、RAM、SSD为对应原阶段分别求和；每请求一次调度、一次整体计算、内部通信为零，保留入口传输及资源竞争。

入口：`python -m edge_joint --phase train --arm mono`。只训练D/S，固定2小时部署，不创建T。旧训练入口已归档。
