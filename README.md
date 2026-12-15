# 边缘计算仿真项目

新研究员请先阅读[研究目的、研究内容与仿真引擎交接说明](research/REBUILD02/AI_RESEARCH_REVIEW.md)。

项目重建起点。仅保留 `simulation/native/` 中的 C++17 仿真引擎源码。当前没有 Python 入口、需求生成器、训练或评价程序。

| 文件 | 作用 |
|---|---|
| `native_exact.cpp` | 离散事件引擎和独立命令行入口 |
| `native_api.cpp` | 动态库接口，直接包含引擎实现 |
| `scenario.hpp` | 引擎编译所需的静态场景表 |

可执行程序和动态库分别编译，各自只编译对应的一个 `.cpp` 文件。引擎仍含旧场景常量、固定矩阵、调度和推理逻辑。重建时需要重新审定这些假设。

`configs/`、`agents/`、`training/`、`comparison/`、`research/` 预留给后续开发。`tests/fixtures/` 保存回归输入，`runs/results/` 存放本地运行产物。归档路径见 `runs/archive/PATH_INDEX.csv`。
