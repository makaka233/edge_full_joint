# 协同边缘计算

当前研究版本采用 [Finish-PF 和跨周期真实完成时延](research/FINISH_PF_20261214/AI_RESEARCH_REVIEW.md)。默认 `evolving` 需求在源头统一乘以 0.90。CPU 按 Finish-PF 分配，有线按剩余数据量平方根分配，无线均分。尚未进行正式训练。

本轮采用固定 250 CU/s 版本，默认需求模式为 `evolving`。移动用户、固定设备和区域业务随物理时间演化。训练时可用 `--demand-seed` 固定外生需求。D、T 使用已到达请求的历史统计，S 保留 24 个物理特征，默认关闭直接加到 Q 值的人工资源评分。旧版 `variable` 等模式仅用于历史对照。

常规训练、冻结评价和时延观察均按完成时间减去到达时间计分。请求跨期继续执行，全部完成后归入到达期。无超时率目标、强制取消或额外罚时。旧 CSV 列名 `e2e_penalized_ms` 现在记录全批真实完成均值。新版本必须重新编译，旧 V3 物理检查点不能续接 V4。本机验证构建为 `--build-dir runs/results/FINISH_PF_20261214/build02`。历史对照见[原环境](research/FINAL_PHYSICS_20261214/AI_RESEARCH_REVIEW.md)和[首次无截止观察](research/LATENCY_OBSERVATION_20261214/AI_RESEARCH_REVIEW.md)。

[阶段容量与业务变化验证](research/CAPACITY_RISK_20261214/AI_RESEARCH_REVIEW.md)在 comparison 模块中比较旧部署、历史峰值和期望缺口三种离线规划。该验证不改变正式训练默认行为。请勿把诊断布局作为训练初始化。


**从 [main.py](main.py) 启动。** 每个 GS 连续仿真 7,200 秒。D 提出部署，T 控制部署时机，S 在生效布局上逐阶段派发。C++ 推进请求、队列和资源竞争。

| 目录 | 职责 |
|---|---|
| [configs](configs) | [环境和需求](configs/environment.yaml)、[服务和阶段](configs/services.yaml)、[训练和费用](configs/training.yaml) |
| [simulation](simulation) | [拓扑与观测](simulation/topology.py)、[需求](simulation/demand.py)、[环境交互](simulation/environment.py)、[奖励与费用](simulation/reward.py)、[C++ 底层](simulation/native) |
| [agents](agents) | [部署 D](agents/deployment/policy.py)、[调度 S](agents/scheduling/policy.py)、[时机 T](agents/timing/policy.py) |
| [training](training) | [联合训练](training/trainer.py)、[保存和恢复](training/checkpoint.py)、[冻结评价](training/evaluation.py) |
| [comparison](comparison) | 五方案、八类场景、独立对照方法和配对检查 |
| [tests](tests) | 回归测试、独立物理对照和验收工具 |
| [runs](runs) · [research](research) | 运行结果放在 `runs/results/<编号>/`。[核心工程交接](research/CORE_REFACTOR_20261213/AI_RESEARCH_REVIEW.md) · [当前版本范围](research/CORE_CLEAN_20261213/AI_RESEARCH_REVIEW.md) |

## 本地检查

在根目录运行。使用 Python 3.11 或 3.12、[项目依赖](requirements.txt) 和 C++ 编译器。首次编译执行 `python -B main.py prepare`。Windows 可用 Zig、MSVC、GCC 或 Clang。已有构建可直接核验，重新编译须用 `--build-dir` 指定新目录。

```powershell
python -B main.py status
python -B main.py audit-config --build-dir runs/results/NATIVE7200_BUILD
python -B main.py check
python -B main.py compare
```

## 最小运行

每次使用新的输出目录。下例跑两期、2.5% 负载，随后在同一用户计划上对比四个 D/S 组合。

```powershell
$r = 'runs/results/EXAMPLE_01'
python -B main.py smoke --output "$r/train"
python -B main.py evaluate --checkpoint "$r/train/seed13_evaluation.pt" --eval-seeds 911 --d early late --s early late --rate 0.025 --output "$r/eval.json"
python -B main.py compare --input "$r/eval.json" --output "$r/paired.json"
```

原生单窗评价仅覆盖 D/S。历史 EXP116 的 `comparison.csv` 也可交给 `compare` 核对，两个协议分开统计。[完整历史执行版](https://github.com/makaka233/edge_full_joint/tree/493770b9d46f59b79c4936014965fc7beec61e88/comparison) 使用当时的物理环境。

三份 YAML 采用 JSON 兼容语法，方便无第三方库时审计。C++ 表与参数由 `audit-config` 校验，运行时拒绝未经登记的更改。训练、恢复和旧版索引见[交接](research/CORE_REFACTOR_20261213/AI_RESEARCH_REVIEW.md)。
