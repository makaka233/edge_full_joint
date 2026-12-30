# REBUILD199 可复现命令

项目根目录运行，源代码及结果位于当前工作树。请在未生成同名结果的复现环境运行。已有原始记录时直接走文末只读核算。正式版本一次只运行一个标签，旧检查点、历史场景、训练数据与旧策略均不使用。本轮无模型。原始数据在 runs/results/REBUILD199，未打包外发。

## 版本边界

|版本|结果目录|范围|
|---|---|---|
|d4ece3d95debf2881258ad5b02f8509777d6f803|main|原始端口估计失败，部分运行，保留反例|
|d7d02844ce93b357518d1353d8c8ed10f26887c0|port|14天基准，physical199.dll，另有首日 factor 与冷起点下界 cold_port|
|efaed37bb3dfe09fc018e071ecc5e52404b6ad3d|delivery|完整数据交付与端口规划，physical199.dll，暴露后缀拥塞|
|35af04daf72a88040c9eab30ab60cdb3abe71ee2|exit|同一硬件和工作负载，全本地后缀出口估价，exit199.dll|
|761619ae41cb4c6e1047774e639d326547647a2a|precision|基准调度配合延长未通过数值迭代，单独复核|
|97e54c0d1977cfc1e23f84e1be9b94755ab942b3|challenge|补充整链、剩余空间与路线核对|
|8362cd01be9af501d585bc90cb59bc13c004114c|interfaces|同交付固定资产因子与容量下界|
|b8ead75be58e526477ff2bac38c545c20c775104|interfaces_joint|未改接口、目录或调度，追加原联合两组|

## 复现

在后续分析工具版本，从上表提交导出同一轮对应的数值核心到结果目录临时编译。不切换分支，不增加项目源码副本。首次准备需要 Python、NumPy、SciPy、pytest 与 Zig 0.13.0。PowerShell 脚本仅执行本地仿真。已有编译器时不需第一行。若需要复现早期失败，只按相应提交与命令重放。正式评估不依赖失败标签。二进制摘要、FMA、时钟舍入可能跨硬件有差别，必须独立汇总。物理程序记录运行时 HEAD 与被加载的 DLL 摘要，复现 HEAD 可能是含报告的新提交。

```powershell
python -B -m pip install --no-compile --target runs/results/REBUILD199/compiler ziglang==0.13.0
& ./research/REBUILD199/build.ps1
$env:OMP_NUM_THREADS=1
$env:OPENBLAS_NUM_THREADS=1
$env:MKL_NUM_THREADS=1
python -B -m pytest -q tests/test_physical199.py -p no:cacheprovider
python -B -m simulation.supply199
python -B -m simulation.packing199
python -B -m simulation.cold199
python -B -m training.deployment physical199 --label port --seeds 1994101 1994102 1994103 1994104 1994105 1994106 1994107 1994108 --jobs 12
python -B -m simulation.factor199 --jobs 2
python -B -m simulation.exposure199
python -B -m simulation.trace199
python -B -m training.deployment physical199 --label delivery --profile delivery --seconds 86400 --seeds 1994101 1994102 1994103 1994104 1994105 1994106 1994107 1994108 --jobs 4
python -B -m training.deployment physical199 --label exit --dll exit199.dll --profile delivery --seconds 86400 --seeds 1994101 1994102 1994103 1994104 1994105 1994106 1994107 1994108 --jobs 4
& ./research/REBUILD199/numeric.ps1
```

simulation.exposure199 生成 supply_delivery。第一次未按交付量规划端口的解析反例 supply_products 可调用 simulation.products199.unprovisioned 和 simulation.supply199.main(factory, 'supply_products') 单独核算。旧版 delivery 严重积压，复核 exit 无需先运行 delivery。四组 factor 是首日解释性对照，不截取未完成的长期成本。首次运行 cold199 后如需重算带 --reuse-check。

并行加速辅助工具 parallel199 只适用于本机已冻结摘要，不是复现依赖。对未开始的编号向前分发相同任务，校验源与 DLL，一次独立运行先写 exit_parallel，向 exit 发布完成的同一份文件。原排队程序遇到已有结果会拒绝重复写入，即使只因 FileExistsError 返回非零，也须逐个核对 .json、.npz、.failure、版本和账本，不可把拒绝重复启动视为物理通过。复现直接运行上面的单个 exit 命令即可。

## 独立核算

```powershell
python -B -m simulation.compare199 --label port
python -B -m simulation.floor199 --label port
python -B -m simulation.decision199
python -B -m simulation.wired199 --label port
python -B -m simulation.factor199 --report
python -B -m simulation.amendment199
python -B -m simulation.compare199 --label exit
python -B -m simulation.floor199 --label exit
python -B -m simulation.wired199 --label exit
```

compare199 对缺失单元逐个列出，只汇总七组全部完成的系统。对任一网络相对原对偶间隙超过 1e−7 的情况，另将 engineering_pass 置为 false 并非零退出。保留描述性原表及独立 precision 复测，禁止静默替换。decision199 和 wired199 要求全部样本已齐。核对 SHA、时域、DLL 和生成器标签。最后的 .json 及 .npz 是正式记录，.progress 只是心跳。旧版 port 每 4h 刷新 done、elapsed_D_s 及 elapsed_events_s，其余时点的在途量以 open 为准。空档不得推算完成数或平均时延。

## 首日联合诊断

在干净复现目录先按顺序核对投影，再执行两组补充诊断。控制台转存路径均在运行目录。每一组末尾保留失败或未完成项。不能以超时当成自然结清。

```powershell
python -B -m simulation.routecheck199
python -B -m simulation.cuts199
python -B -c "from simulation import supply199,cuts199,products199; supply199.main(products199.interfaces,'supply_interfaces'); cuts199.main(products199.interfaces,'cuts_interfaces')"
python -B -m training.deployment physical199 --label challenge --arms balance plus --seeds 1994101 1994102 1994103 1994104 1994105 1994106 1994107 1994108 --dll exit199.dll --seconds 86400 --profile delivery --jobs 5
python -B -m training.deployment physical199 --label interfaces --arms balance plus --seeds 1994101 1994102 1994103 1994104 1994105 1994106 1994107 1994108 --dll exit199.dll --seconds 86400 --profile interfaces --jobs 3
python -B -m training.deployment physical199 --label interfaces_joint --arms joint dynamic --seeds 1994101 1994102 1994103 1994104 1994105 1994106 1994107 1994108 --dll exit199.dll --seconds 86400 --profile interfaces --jobs 4
python -B -m simulation.amendment199 --reproduction-at-head
```

原始账本直接执行不带参数的 simulation.amendment199，分别核对原运行版本和 DLL。干净复现若全部由同一个新提交启动，使用 --reproduction-at-head 检查本地重编的库和当前提交。delivery 和 exit 的整张表需要全部完成，未完成时使用 amendment.json 的 min_mean_ms 下界和逐系统 cells。运行慢的单元不能当成零时延。cuts 的固定部署下界不适用于 dynamic 或改过的矩阵。

## 计量

每个种子及策略独立建站，外源与部署无关。NPZ 中 x 与 target 为部署及执行目标，meta、stats、visits、served、sent、seen 等按 4 小时累计，变量顺序见 training/physical199.py。CPU 为核秒，带宽和流量为 MiB/s、MiB，安装与内存为 GiB，时间为秒。网络每份传输在每个经过的资源各计一次流量，端到端成本只计一次时间。全系统驻留积分等于所有已结清时延总和。百分位用每倍频程 128 个直方图桶报告区间。

第一版 31500 秒出口诊断可用原版和修正版分别重放。主表没有这个终止条件。

```python
from training.physical199 import Engine, ROOT, make, choose, observation
w = make(1994101, 1)
x = choose("joint", observation(w))
for dll in ["edge199.dll", "physical199.dll"]:
    h = Engine(w, 1994101*29+17, ROOT/dll)
    try:
        r = h.run(x,31500,warm=True)
        print(dll,r['meta'][1],r['meta'][6:8],max(r['traffic']-r['sent']))
    finally:
        h.close()
```
