# REBUILD221 复核与重放

源码 d93b2c21cabec2e6b6982a339b6632f67cf7717b，在主项目根目录运行。Windows、Python 3.11.7、NumPy 2.4.6、SciPy 1.17.1，C++20 共享库。构建函数优先查找 g++、clang++、zig，末项回退到既有工具目录中的 Zig 编译器。后者只提供编译工具。复核不读旧实验设置、退役策略或检查点。计时受并行进程和硬件影响。

## 保留已有数据

结果在 [共用目录](../../runs/results/REBUILD221/)，下列命令分两类。已有结果使用审计命令。重建数据只在同一项目中对应标签不存在时运行，标签文件以独占方式建立，不能覆盖旧标签。若新跑使用新标签，调整依赖的模型、回放源和分析标签。生成的文件较大，运行之前应核对磁盘余量。

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python -m simulation.build221
python -m unittest discover -s tests -p test_physical221.py -v
```

## 从空标签重建

```powershell
python -m training.deployment physical221 --tag GridB --seed 2211000 --grid --count 403 --workers 14 --methods Obalance
python -m training.deployment physical221 --tag WeekO --seed 2234100 --seconds 604800 --workers 1 --methods Obalance
python -m training.deployment physical221 --tag Supply --variant field --seed 2221000 --count 48 --workers 10 --methods Obalance:4,supplement:6
python -m training.deployment physical221 --tag RefB --variant reference --seed 2222000 --count 32 --workers 8 --methods Obalance:6,supplement:6
python -m training.deployment physical221 --tag FitR --variant reference --seed 2223000 --count 12 --workers 6 --scheduler 6 --methods supplement,balance,cutbalance,joint,network,pop,fast,fit,spread,stripe,cut
python -c "from comparison.joint221 import fit;fit('FitR')"
python -m training.deployment physical221 --tag CompareR --variant reference --seed 2231000 --count 12 --workers 6 --budget 1 --methods Obalance:4,Obalance:6,OP:6,supplement:6,supplement:7,supplement:8,cutbalance:6,network:6,balance:6,pop:6,fast:6,spread:6,stripe:6,fit:6,cut:6,joint:6
python -m training.deployment physical221 --tag DecisionR --variant reference --seed 2231000 --count 12 --workers 10 --budget 1 --methods P:6,H:6,P:8,H:8,search:8,OP:8
python -m training.deployment physical221 --tag SchedB --variant reference --seed 2231000 --count 12 --workers 6 --methods supplement:9,supplement:10 --replay CompareR
python -m training.deployment physical221 --tag SchedDP --variant reference --seed 2231000 --count 12 --workers 8 --methods OP:9,OP:10,P:9,P:10,H:9,H:10 --replay DecisionR
python -m training.deployment physical221 --tag FlowR --variant reference --seed 2231000 --count 12 --workers 8 --methods Ocertified
python -m training.deployment physical221 --tag DayP2 --variant reference --seed 2236000 --count 2 --workers 2 --budget 1 --seconds 86400 --methods P:6
python -m training.deployment physical221 --tag DayH --variant reference --seed 2236000 --count 2 --workers 2 --budget 1 --seconds 86400 --methods H:6
python -m training.deployment physical221 --tag WeekR --variant reference --seed 2235100 --workers 1 --seconds 604800 --methods supplement:6
python -m training.deployment physical221 --tag TransferR --variant reference --seed 2241000 --count 40 --workers 10 --budget 1 --methods OP:10,supplement:10
python -m training.deployment physical221 --tag ConfirmR --variant reference --seed 2241000 --count 40 --workers 12 --budget 1 --methods Obalance:10,P:10,H:10
python -m research.REBUILD221.characterize221
python -m research.REBUILD221.robust221
```

最后两个命令独占建立 capacity.jsonl 和 dispatch.jsonl。两者不执行物理请求。脚本后缀 221 不指定算法优劣。缺省物理时长 10800 s，缺省调度 4。复建时使用最终求解器，旧批次的浮点末位和基于墙钟的搜索路径可能变化。旧批次输入散列与本地版本说明见 [VERSION](../../runs/results/REBUILD221/VERSION.md)。

## 审计、分析及取证性重放

```powershell
foreach ($t in 'GridB WeekO Supply RefB FitR CompareR DecisionR SchedB SchedDP DayH DayP2 WeekR FlowR TransferR ConfirmR'.Split(' ')) { python research/REBUILD221/analysis221.py $t }
python -m research.REBUILD221.report221 inventory GridB WeekO Supply RefB FitR CompareR DecisionR SchedB SchedDP DayH DayP2 WeekR FlowR TransferR
python -m research.REBUILD221.report221 inventory ConfirmR
python -m research.REBUILD221.report221 graphs
python -m research.REBUILD221.capacity221 RefB CompareR DecisionR TransferR ConfirmR
python research/REBUILD221/audit221.py CompareR DecisionR SchedB SchedDP
python research/REBUILD221/audit221.py DayP2 DayH
python research/REBUILD221/audit221.py TransferR ConfirmR
python -m research.REBUILD221.limits221 CompareR DecisionR SchedB SchedDP
python -m research.REBUILD221.limits221 TransferR
python -m research.REBUILD221.report221 attribution CompareR DecisionR SchedB SchedDP
python -m research.REBUILD221.report221 attribution TransferR ConfirmR
python -m research.REBUILD221.decision221
```

以上命令会重建派生摘要，保留原轨迹。勿以 Python 优化模式运行，须保留断言。inventory 检查每个按 ID 保存的 float64 历时是否有限、为正，并对总和、面积和四项耗时做独立复算。摘要中的 SHA256 按方法、种子递增顺序串入原始延迟数组的二进制数据和对应 JSON 字节。每个方法的 JSON 保存节点/方向利用率、业务贡献、阶段计数、跨期状态、矩阵和搜索记录。缺省只保存全量逐请求总时延，按业务汇总分量。需要每一请求完整路径记录时在新批次启用 --full。

以下命令仅用于检验持久化动作，不算新策略、预算试算或独立样本。使用新输出标签。--recorded 取本方法本种子的历史动作，核对原来每个 ID 的时延。--replay 只读同方法后缀 8 的初始矩阵，允许改变 S，不读取未来表现给策略。

```powershell
python -m training.deployment physical221 --tag RecheckFixed --seed 2231000 --variant reference --methods OP:10,P:10,H:10 --count 12 --workers 8 --recorded SchedDP
python -m training.deployment physical221 --tag RecheckDay --seed 2236000 --variant reference --methods H:6 --count 2 --seconds 86400 --workers 2 --recorded DayH
```

## 回调契约

使用 simulation.world221.generate 建立独立系统，必要时先应用 comparison.revision221.revise。simulation.env221.simulate 接收合法 K×N 初始矩阵，行顺序由 off、stage、operations 解释。整服模式要求同服务各行相同。control(t,step,old,pins,obs) 在每个后续机会返回 None 或新矩阵，分别表达 T 保持和触发 D。新矩阵同尚在使用的旧副本取并集计算占用。矩阵由调用方产生，接口只校验，不增配、不修复。对照的 witness 不能替代学习智能体初始动作。

scheduler(t,i,source,whole,attrs,x,pins,obs) 返回 0 起始节点号。attrs 依次为服务、用户、请求 ID、5 个工作量和 5 个输入量，不足 5 段的部分不使用。obs.node 给出可用 U/s、活动数和剩余 U，obs.wire 给出各方向可用 Gb/s 和流数，obs.live 的列依次为请求、用户、服务、当前段、源、目的、传输指示、年龄、剩余量、速率、5 个工作量和 5 个数据量。D/T 另有各区域阶段计数与符号和、服务调用历史。回调参数为副本，S 不能修改矩阵。固定 S 可以用原生调度码。整服首次选择后锁定。每次新 simulate 均为新系统轨迹，不能在机会边界反复调用来代替长轨迹。
