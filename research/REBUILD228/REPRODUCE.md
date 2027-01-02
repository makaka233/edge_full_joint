# 运行与证据索引

在项目根目录运行，保持同一源树。使用 Python 3.11、NumPy 2.4.6、SciPy 1.17.1 和 C++20。构建脚本查找 g++、clang++ 或 zig c++，本机使用 Zig。本轮没有强化学习、旧学习器、旧检查点、训练环境池或最优标签注入。主入口额外分派 physical228。原工作区已有的其他入口差异未加入本轮索引。版本由独立 Git 索引维护，未切换或重置用户当前分支。

```powershell
$env:PYTHONUTF8='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:EDGE_REV='5daa462df5d7d5a4cf519a6380a4871a6ef7a2c1'
python -m simulation.build228
python -m unittest discover -s tests -p test_physical228.py -v
```

输出相对于 [runs/results/REBUILD228](../../runs/results/REBUILD228)。每个 tag 独占一个目录，每个种子有 system.json、每种方法的矩阵、请求二进制记录及汇总。目录已存在时程序拒绝复写。复现时为每个 tag 加同一新后缀并同步更新 --fit 和 --model 的引用。模型、原始数据和编译产物不推到远端。使用同一编译工具链以固定标准库随机数实现。相同种子可重放外生过程，按时间预算终止的搜索可能因硬件调度选择不同矩阵，核对已运行的动作需使用留存的 .npy 文件和记录的调度策略。

## 版本、执行和失败

| 提交 | 目录 | 范围 |
|---|---|---|
| bae7024db92e67b87e7e78f9cfb25e7c6fbbd4ba | scales、development | 初始分布。228100 起跑全部 403 规模，30 秒补阶段。229000 起十系统各 10800 秒，整体均衡、补阶段、阶段均衡和多资源联合。已否决 |
| 0a10e8e14a1c576f41cf92bed71f8f582b51c63c | coverage、provision、labels | 更换模型资产、计算、供给及汇聚。230000 起 403 规模各 60 秒，229000 起十系统各 10800 秒。labels 为错误调度压力测试，已中断，部分文件不完整，不进入验收 |
| 0e1afb5fdd16da2097ca47dcf5bc9fd633dbd246 | rank、paired | 旧压力测试按连续前 32 个系统已有完整的 18 种部署记录拟合旧评分，仅用于诊断。分阶段调度检查 6、7、8，整服 8。232000 起十二系统 900 秒，1 CPU 秒、3 次各 120 秒。未隔离隐含活动参数，已废止 |
| 33b295f74d8fa9d56f41c5dfbe4941386fedb7d1 | repriced | 单调价格修正，重跑 231000 起 72 系统，每个 180 秒、28 种方法。独立试验，不能和后续分布相加 |
| 32d33658e2bf34b923c59d2eae5441345067a79f | capacity、calibration | 带设备工作量标定及整服起点以外的策略。全部规模和 72 系统监督校准 |
| 57e3107a22f783e6158f75a790d87531b89d7ee4 | carry | 同一环境，新增外部触发的连续性验证 |
| 687eaee065db0a3a149c44fc680d3ee78b6692a8 | finalcheck.log | 试算隔离、信息可见性及原始证据检查 |
| 5daa462df5d7d5a4cf519a6380a4871a6ef7a2c1 | selector、evaluation | 保留上述物理分布，独立动作和评估。按协议安排 |

初始入口和独立提交间的兼容差异只涉及工作区其他历史命令。时延、资源使用和物理曲线只使用匹配版本。首次测试在固定目录数量和非固定目录数量下使用了不同的建设条件分布，隔离断言失败。保留 checks.log。改为固定建设采样条件，只换目录随机源，并另测自然生成时变化的目录数量。随后有 recheck.log、transfer.log、roof.log 和 finalcheck.log。缺少日志或 incomplete 目录均不构成通过。

## 主批次

```powershell
python -m training.deployment physical228 --tag capacity --seed 230000 --grid --workers 9 --seconds 60 --methods fillbalance --raw
python -m training.deployment physical228 --tag capacity --seed 230000 --audit
python -c "from comparison.supply228 import inventory; inventory('capacity')"
python -m training.deployment physical228 --tag calibration --seed 231000 --count 72 --workers 12 --seconds 120 --raw --methods wholebalance wholejoint wholefit wholenetwork fillbalance fillfit filljoint fillnetwork balance pop fast spread stripe network joint fit cut cutbalance freebalance freejoint freenetwork freefit fillbalance-6 fillbalance-7 fillbalance-9 fillbalance-10 fillbalance-11 wholebalance-6 wholebalance-7 wholebalance-9 wholebalance-10 wholebalance-11
python -m training.deployment physical228 --tag carry --seed 233000 --count 2 --workers 2 --seconds 21660 --raw --methods changing-11 fillbalance-11
python -m training.deployment physical228 --tag carry --seed 233000 --audit
python -m training.deployment physical228 --tag selector --seed 231000 --count 72 --workers 8 --fit calibration
python -m training.deployment physical228 --tag evaluation --seed 234000 --count 6 --workers 12 --seconds 10800 --raw --separate --budget 2 --trials 3 --duration 120 --model selector/model.json --methods jointsearch portfolio summary jointsearchzero portfoliozero entire fillbalance wholebalance
python -m training.deployment physical228 --tag evaluation --seed 234000 --audit
```

## 量纲和重放

[原始结构](../../simulation/env228.py)每行 112 字节，按完成顺序写出。id 从 1 开始。出生、上传、入口、计算、阶段间和总时延均用秒。input、logical、cross、hop 依次为入口 Gbit、逻辑边界 Gbit、跨机 Gbit、跨越各方向的 Gbit 之和。work 是外部参考工作，served 按真实执行节点换算。route 每阶段 6 位，从低位开始。mask 低位记录已完成请求的阶段工作方向，第 8 位以上为内容类型。调度不预读结果文件。调度回调接受时刻、当前阶段、来源、整服标记、服务和用户及请求身份、工作与表示估计、内容类型、当前矩阵、锁定引用和可见物理状态。请求外生种子取系统种子乘 101 加 71，先验试算为加 12，二者分离。

检查脚本核对系统清单、外生身份签名、计数、原始请求时延分解、资源守恒、覆盖、路线、时间积分、期末剩余、原始文件长度和汇总。动态场景中离线轨迹核对用已实际部署过的矩阵并集，逐决策合法性由原生事件层实际选择时强制检查。完全相同外生记录的逐字段比较有独立测试。完整物理验证额外需要充分的未见系统、长期及不同对照，而单个 --audit 成功只说明相应批次工程证据闭合。

## 迁移、纠错和新增独立批次

设备紧约束失败记录的版本为 `7b01c42d9d2f98ff5cf068151ff9c559c665ff08`，覆盖重设计版本 `89d71968bd478d084173827c392c1a83fc059494`。前者不作为可采纳的环境。迁移验证使用 `c289f9e439037ffa490d59ee68bf1e239a6a75e2`。加入布局承载评分的纠错和新独立批次使用 `aeda6fb51d35cbf9e65c8551c1b23b33e45c6edb`。在该版带 --risk 的试算账本中，top_rule 记录了按最小峰值选出的第二备选，不能据此统计最佳直接规则。chosen、label、各次试算的实际矩阵与最后提交的矩阵可重放，后续修订已将 top_rule 单列为评分最优的直接规则。后续只读审查命令使用最终交付版本。

```powershell
python -m training.deployment physical228 --tag calibration --seed 231000 --audit
python -m training.deployment physical228 --tag installed --seed 230000 --grid --workers 5 --seconds 60 --methods fillbalance --raw --installed
python -m training.deployment physical228 --tag reserve --seed 230000 --grid --workers 5 --seconds 60 --methods fillbalance --raw --coverage
python -m training.deployment physical228 --tag reserve --seed 230000 --audit
python -c "from comparison.supply228 import inventory; inventory('reserve')"
python -m training.deployment physical228 --tag transfer --seed 235000 --count 6 --workers 12 --seconds 10800 --raw --separate --budget 2 --trials 3 --duration 120 --model selector/model.json --methods jointsearch portfolio summary jointsearchzero portfoliozero entire fillbalance wholebalance --coverage --transfer
python -m training.deployment physical228 --tag recovery --seed 235001 --count 1 --workers 5 --seconds 10800 --raw --separate --budget 2 --trials 3 --duration 120 --model selector/model.json --methods jointsearch portfolio summary jointsearchzero portfoliozero entire fillbalance wholebalance --coverage --transfer --risk
python -m training.deployment physical228 --tag risk --seed 236000 --count 6 --workers 12 --seconds 10800 --raw --separate --budget 2 --trials 3 --duration 120 --model selector/model.json --methods jointsearch portfolio summary jointsearchzero portfoliozero entire fillbalance wholebalance --coverage --transfer --risk
foreach ($tag in 'transfer','recovery','risk') {python -m training.deployment physical228 --tag $tag --seed 0 --audit}
python -c "from comparison.diagnosis228 import explain; [explain(t) for t in ['calibration','evaluation','transfer','recovery','risk']]"
python -c "from comparison.gate228 import gate; [print(gate(t)) for t in ['evaluation','transfer','recovery','risk']]"
python -c "from comparison.render228 import ROOT,render; (ROOT/'review.html').write_text(render(),encoding='utf8')"
```

复现前须将 EDGE_REV 改为实际执行提交。参数 --installed 的失效分布仅用于保留反例，其运行有错误退出，不能并入其他批次。不要在正式任务中把失败处理为缺失值。--coverage 为后续重设计。--transfer 允许在明确登记的另一种采购与群体分布上冻结同一监督模型。--risk 对各方的固定部署进行分流承载核算。独立批次先生成计划，保存每种方法的矩阵和调度，再启动实际回放，不读取同一系统的其他方法时延。

[原始错误任务与重新执行的检查规则](../../.agents/skills/edge-research-review/SKILL.md)见 R016～R022。验收脚本会对照试算文件、种子、候选矩阵、完整清单、原始记录、决策量、请求数和全部门槛。其自动结论只有数值不合格和待独立复核，不自动判定全面通过。
