# 协同边缘计算 · 7200 秒仿真

每个 GS 实际推进 7,200 秒。C++ 处理请求、队列和资源竞争，Python 负责部署、调度、时机决策及训练。此分支保留已验收的仿真核心和对比方案，模型单独保存。

| 要做什么 | 从哪里看 |
|---|---|
| 改环境、核对参数 | [configs/native7200](configs/native7200) 中的 `contract.json` 登记生效输入和校验要求 |
| 看请求如何执行 | [C++ 仿真](edge_joint/native7200/native) 与 [Python 接口](edge_joint/native7200/native_bridge.py) |
| 看三模块如何协作 | [部署 D](edge_d/native7200.py) 提供布局，[时机 T](edge_joint/native7200/timing.py) 决定是否换部署，[调度 S](edge_s/native7200.py) 在生效布局上派发 |
| 训练、保存、恢复 | [训练主循环](edge_joint/native7200/run_formal.py) 与 [检查点](edge_joint/native7200/training_checkpoint.py) |
| 比较方案和核对结果 | [comparison](comparison) 管理五方案、八类场景、对照方法与配对检查 |
| 查回归与物理一致性 | [tests](tests) 和 [validation](edge_joint/native7200/validation)；旧 Python 物理实现仅供独立对照 |

## 从根目录运行

使用 Python 3.11 或 3.12、[依赖清单](requirements.txt) 和 C++ 编译器。Windows 可用 Zig、MSVC、GCC 或 Clang。所有命令经过 [同一入口](scripts/native_7200s.py)，加 `--dry-run` 可预览。

```powershell
python -B -m scripts.native_7200s status
python -B -m scripts.native_7200s prepare
python -B -m scripts.native_7200s audit-config --build-dir runs/results/NATIVE7200_BUILD
python -B -m scripts.native_7200s check
python -B -m scripts.native_7200s compare
```

首次使用才执行 `prepare`。已有构建可直接核验，重新编译时用 `--build-dir` 指定新目录。下例用新目录运行两期、2.5% 负载，再对同一用户计划交叉评价早晚 D/S。

```powershell
$r = 'runs/results/EXAMPLE_01'
python -B -m scripts.native_7200s smoke --output "$r/train"
python -B -m scripts.native_7200s evaluate --checkpoint "$r/train/seed13_evaluation.pt" --eval-seeds 911 --d early late --s early late --rate 0.025 --output "$r/eval.json"
python -B -m scripts.native_7200s compare --input "$r/eval.json" --output "$r/paired.json"
```

原生单窗只能比较 D/S。历史 EXP116 的 `comparison.csv` 可用同一个 `compare` 命令核对。两种协议分开统计。[原五方案完整执行版](https://github.com/makaka233/edge_full_joint/tree/493770b9d46f59b79c4936014965fc7beec61e88/comparison) 使用历史物理环境。

[训练恢复示例、验收范围与历史恢复点](research/CORE_REFACTOR_20261213/AI_RESEARCH_REVIEW.md) · [旧文件去向](runs/archive/PATH_INDEX.csv)
