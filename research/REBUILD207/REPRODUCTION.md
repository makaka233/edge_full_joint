# REBUILD207 复现

使用现有检出，项目根目录下的 PowerShell。实测 Python 3.11.7、NumPy 2.4.6、SciPy 1.17.1、PyTorch 2.11.0+cpu、pytest 9.1.1、Matplotlib 3.11.1。构建使用 ziglang 0.13.0。每个新标签必须唯一，已有记录不会被覆盖。原始目录均在 `runs/results/REBUILD207`。下列示例使用复现标签。

```powershell
python -m pip install --target runs/results/REBUILD207/compiler ziglang==0.13.0
python -B -m simulation.build207
$suite = (Get-ChildItem tests -Filter test_*207.py).FullName
python -B -m pytest -q -p no:cacheprovider $suite
python -B -m training.deployment physical207 supply C_supply_r2
python -B -m training.deployment physical207 episode C_hold_r2 --method resource --seed 207101 --steps 2 --trigger hold
python -B -m training.deployment physical207 episode C_redeploy_r2 --method resource --seed 207101 --steps 2 --trigger periodic
python -B -m training.deployment physical207 screen C_r2 --jobs 4 --budget 11
python -B -m simulation.review207 C_audit_r2 --panel C_r2 --hold C_hold_r2 --redeploy C_redeploy_r2
```

实测引擎文件 physical207.dll 的 SHA-256 为 `9c7d02b1dfc698df9b935bec7ab73ff8295f51eec4ac2552094ea2d635ee0e88`。重编译的二进制哈希可受构建目录等因素影响。C 版物理试验为 369e88e5，复核为 b37ef5fc。复核代码支持 `--jobs 1` 不使用多进程。A、B 已停止，各自依据和提交号见[交接](AI_RESEARCH_REVIEW.md)，本轮主入口默认使用 C。工作区原有大量未提交删除，不要在未保存的工作树上切换历史提交或批量还原文件。

## 测量与核验

```powershell
python -B -c "from simulation.build205 import calibrate; from simulation.build207 import ROOT; calibrate(ROOT/'anchor_r2')"
python -B -m simulation.calibrate207 --seed 20711 --repeat 9 --run 2
```

第一次本机锚点见 [anchor.json](../../runs/results/REBUILD207/anchor/anchor.json) 和[原始算子计时](../../runs/results/REBUILD207/transactions/transactions_seed20711_run1.json)。前者直接调用已有测量函数，后者记录了采集时的 Git HEAD 与当时未提交测量脚本的内容摘要，脚本随后提交于 b78b5c57。测量值是联合设计依据，不会在运行时按本机重新调整物理参数。

每个系统与方法单元有 run.json、world.npz、requests.npy、account.npz、progress.json 和 report.json。requests 按完成顺序存储，列顺序见 run.json，时延用完成时刻减到达时刻。相同系统按 arrival_id 对齐。account 最后一项为结清账本，之前是 900 s 边界快照。试算在 search_*/trial_*.npz，保留每次矩阵与全请求明细。任何未结清、缺少单元、数值失败、外源摘要冲突均不能用剩余单元代替。图表和审计可直接对原目录运行 `python -B -m simulation.review207 C_audit_r3`。

## 尚未运行的能力

`physical207 episode` 支持固定规则和 `--trigger hold|periodic` 两种外部条件。首部署没有保持选项。之后每次机会 T 可保持任意多个周期。`physical207 panel` 接收固定步数，`--holdout` 切至独立系统。独立或联合学习入口是 `python -B -m training.deployment physical207 train <新标签> --agents DST --seed <种子> --steps <步数> --updates <批次> --batch <每批回合数> --eval-every <评估间隔>`。可选 D、S、T、DS、DT、ST、DST。未激活的职责使用多资源规则、固定因果 S 或外部周期触发。评估、反事实、训练各有独立目录，每个物理回合重新生成系统。记录 training.json、episodes.jsonl、updates.jsonl、evaluation.jsonl、step_*.pt、summary.json。批次是上限，未变化不计有效更新。真实 S 神经回调及严重积压可能显著增加开销。还没有足以支持首次平台判定的实际学习轨迹。
