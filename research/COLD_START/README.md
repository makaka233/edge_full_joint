# Windows 五种子冷启动修订版

本分支在 direct-matrix D 与原有 T 的基础上修订 S 的初始化与早期探索。实验设计见 [复验协议](PROTOCOL.md)，五种子实测、原方案的失败记录及新版的适用范围见 [研究报告](RESEARCH_REVIEW.md)。

在 GitHub 选择本分支的 Code → Download ZIP，解压到新的目录并在含有 README.md 的项目根目录打开 PowerShell。沿用此前已能运行项目的 Python 环境。检查输入和测试后执行正式训练。

```powershell
python -m scripts.prepare_joint_inputs
python -m pytest -q
python -m research.DST_ZERO_FRONTIER.fleet --arm direct-matrix --scheduler cold-outcome-ranker --windows 4400 --seeds 20261113 20261114 20261115 20261116 20261117 --jobs 5 --root runs/results/DST_cold_v2_4400
```

这是五个独立进程，每种子从零开始 4,400 GS。命令指定的新目录用于存放本次训练的日志、检查点和原始结算。每种子日志在该目录的 `seed_<种子>.log`，全部达到预算后会写入 `outcomes.json`。要重现短训，把预算改为 176、结果目录另取新名。原始随机贪心 S 和只做均匀启动的候选分别可用 `--scheduler outcome-ranker`、`--scheduler uniform-outcome-ranker` 重现。

正式训练完成后，在两条历史需求上冻结起点和终点，检查全部请求及原始训练窗口。评价使用两个进程。

```powershell
$run = "runs/results/DST_cold_v2_4400"
$evalRoot = "runs/results/DST_cold_v2_eval_4400"
python -m research.COLD_START.endpoint_eval --study $run --output $evalRoot --points 0 4400 --jobs 2
python -m research.COLD_START.report --study $run --holdout $evalRoot --endpoint 4400 --output runs/results/DST_cold_v2_report_4400
```

`training_windows.csv` 包含每个种子每个主训练窗的原始 Reward、惩罚后时延、截尾和费用。`endpoints.csv` 保留同一需求上各种子起终点的请求加权均值、P99、单请求最大值、费用与请求身份校验值。复现零次更新的独立压力测试可用以下命令。该测试直接初始化 D/S/T 并自主运行，不需要权重文件。

```powershell
python -m research.COLD_START.cold_eval --output runs/results/DST_cold_v2_zero_stress --jobs 2
python -m research.COLD_START.diagnose --output runs/results/DST_cold_v2_first_window
```
