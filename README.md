# 协同边缘计算

**多日区域任务**　[连续八天实测与结论](research/ENV_MULTIDAY_PHYSICS_20261213/AI_RESEARCH_REVIEW.md) · [离线核对及复现](research/ENV_MULTIDAY_PHYSICS_20261213/REPRODUCE.md) · [28 天需求设计](research/ENV_MULTIDAY_20261213/AI_RESEARCH_REVIEW.md)。`python -B main.py city-ready --city-profile regional_multiday` 加载研究配置。实测存在跨夜回本机会，跨需求与超时验收未通过。保留原默认配置，未启动训练。

**推荐仿真环境 ENV_FINAL_20261213**　[单文件交接书](research/ENV_FINAL_20261213/AI_RESEARCH_REVIEW.md) · [复核命令](research/ENV_FINAL_20261213/REPRODUCE.md) · [实际生效参数与布局](runs/results/ENV_FINAL_20261213/regional_16043.json)。在已构建的仓库根目录执行 `python -B main.py city-ready`，加载 `regional` 和硬件 16043，核对两种日型并退出，消耗 0 GS。硬件 16044 可用 `--city-key 16044` 选择。其他入口仍须显式指定 `--city-profile regional --city-key 16043`。以下保留历次实验和旧环境使用说明。

**部署与调度约束核查**　[同资源、同首段候选的下游副本交换](research/ENV_COUPLING_20261213/AI_RESEARCH_REVIEW.md) · [零 GS 复核](research/ENV_COUPLING_20261213/REPRODUCE.md)。该对照通过 `--coupling` 单独启用，原五方案保持不变。

**区域移动与共享链路 ENV_REGIONAL_20261213**　[交接与四组实测](research/ENV_REGIONAL_20261213/AI_RESEARCH_REVIEW.md) · [配置](configs/city_regional.yaml) · [离线复核](research/ENV_REGIONAL_20261213/REPRODUCE.md)。使用 `--city-key 16043 --city-profile regional` 或硬件键 16044 显式选择。保留公平基线及[结构核查](research/ENV_STRUCTURE_20261213/AI_RESEARCH_REVIEW.md)，正式训练暂停。

**从 [main.py](main.py) 启动。** 每个 GS 连续仿真 7,200 秒。D 提出部署，T 控制部署时机，S 在生效布局上逐阶段派发。C++ 推进请求、队列和资源竞争。

**城市边缘环境 ENV_FAIR_20261213**　[评分修正、独立验证与反例](research/ENV_FAIR_20261213/AI_RESEARCH_REVIEW.md) · [运行前约定](research/ENV_FAIR_20261213/PROTOCOL.md) · [节点与阶段](configs/city.yaml) · [复核命令](research/ENV_FAIR_20261213/REPRODUCE.md)。本轮用 `--city-key 15033 --city-profile compact` 或 `--city-key 15033 --city-profile dense`。省略 `--city-profile` 会沿用上版需求权重。整链评分已经修正，旧版物理账本应在[原提交](https://github.com/makaka233/edge_full_joint/tree/0301768000a8bbe7e669dc85d294700e05b4afae)复现。

| 目录 | 职责 |
|---|---|
| [configs](configs) | [环境和需求](configs/environment.yaml)、[服务和阶段](configs/services.yaml)、[训练和费用](configs/training.yaml) |
| [simulation](simulation) | [拓扑与观测](simulation/topology.py)、[需求](simulation/demand.py)、[环境交互](simulation/environment.py)、[奖励与费用](simulation/reward.py)、[C++ 底层](simulation/native) |
| [agents](agents) | [部署 D](agents/deployment/policy.py)、[调度 S](agents/scheduling/policy.py)、[时机 T](agents/timing/policy.py) |
| [training](training) | [联合训练](training/trainer.py)、[保存和恢复](training/checkpoint.py)、[冻结评价](training/evaluation.py) |
| [comparison](comparison) | 五方案、八类场景、独立对照方法和配对检查 |
| [tests](tests) | 回归测试、独立物理对照和验收工具 |
| [runs](runs) · [research](research) | 运行结果放在 `runs/results/<编号>/`。接手环境设计请读[仿真环境参数设计交接书](research/ENV_PARAMETER_DESIGN/AI_RESEARCH_REVIEW.md) |

## 本地检查

在根目录运行。使用 Python 3.11 或 3.12、[项目依赖](requirements.txt) 和 C++ 编译器。首次编译执行 `python -B main.py prepare`。Windows 可用 Zig、MSVC、GCC 或 Clang。已有构建可直接核验，重新编译须用 `--build-dir` 指定新目录。

```powershell
python -B main.py status
python -B main.py audit-config --build-dir runs/results/ENV_REGIONAL_20261213/build
python -B main.py city-ready
```

## 旧环境最小训练示例（会推进物理时间）

每次使用新的输出目录。下例跑两期、2.5% 负载，随后在同一用户计划上对比四个 D/S 组合。

```powershell
$r = 'runs/results/EXAMPLE_01'
python -B main.py smoke --output "$r/train"
python -B main.py evaluate --checkpoint "$r/train/seed13_evaluation.pt" --eval-seeds 911 --d early late --s early late --rate 0.025 --output "$r/eval.json"
python -B main.py compare --input "$r/eval.json" --output "$r/paired.json"
```

原生单窗评价仅覆盖 D/S。历史 EXP116 的 `comparison.csv` 也可交给 `compare` 核对，两个协议分开统计。[完整历史执行版](https://github.com/makaka233/edge_full_joint/tree/493770b9d46f59b79c4936014965fc7beec61e88/comparison) 使用当时的物理环境。

配置文件采用 JSON 兼容的 YAML 语法，方便无第三方库时审计。C++ 表与参数由 `audit-config` 校验，运行时拒绝未经登记的更改。训练、恢复和旧版索引见[交接](research/CORE_REFACTOR_20261213/AI_RESEARCH_REVIEW.md)。
