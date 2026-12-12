# 环境 C 复现说明

所有命令从同一套项目源码根目录运行。仅做已登记的环境诊断。没有训练、策略更新、候选搜索服务或后台任务。任何输出均使用新目录。历史权重只读，费率由既有计费模块提供。独立复算不加载 DLL、模型或大数组，除非显式指定本地明细。

## 身份与物料

|作用|身份|
|---|---|
|环境基点|5c4d0687664fb09b6fd74647ac937d8195843e38|
|预登记、物理执行、首轮逐请求复核|b3e0c8a62ff2184a6938d5799e31f579df762b0a|
|离线审计、绘图及机制分解|5c89f659dbb106d3a2b37087617bc9089de17496|
|离线核对最终代码和双重排名测试|162b29d24a1e2dee94e44949beeafbd4f495c760|
|冻结调度模型|`runs/results/NATIVE7200_FORMAL_20261212/13/formal336_seed13_14/seed13_evaluation.pt`，SHA256 为 `fe58ebb67f03839eea172fee0eabbb2df31d8a6624efb1f3436a59744973169d`|
|便携编译器|`runs/results/NATIVE_7200S_WINDOWS/toolchain/ziglang/zig.exe`，SHA256 为 `2e44af5bbf7a72ef8cbdae370284687c95d65a19affa469d2ad0364d905b8e84`|

本机 Windows，Python 3.11.7、NumPy 2.4.6、PyTorch 2.11.0+cpu、Matplotlib 3.11.1。中文图使用微软雅黑。仓库不附编译工具链、历史模型、NPY、二进制断点或 DLL。物理试验需要上表列出的本地文件。模型存档提交的是哈希，加载 late_S，检查 S24 张量形状并只做 CPU 推理。[执行清单](../../runs/results/NATIVE7200_ENV_C_20261212/study/identity.json)记录运行开始时的源文件摘要，含共用验证工具的目录清单。生成城市和到达的输入只有 [场址](../../configs/native7200/city_infrastructure.json)、[业务](../../configs/native7200/city_workloads.json)和[活动](../../configs/native7200/environment_c.json)。原城市草案与 B 的配置不参与生成。

## 只核对已发布结果

```powershell
python -B -m scripts.native_7200s env-c --review runs/results/NATIVE7200_ENV_C_20261212/study --output runs/results/NATIVE7200_ENV_C_20261212/check_fresh
```

复核各组的小文件摘要、部署序列、费率和逐期回报，独立重选设计集上的档位、核对离线路径以及物理预算，把结果写入新目录。检查 decision.json、contrasts.csv、curves.csv 和原始图。重画网络图见 [CITY_MAP.md](CITY_MAP.md)。Git 中的 service 级分解可阅读，但重做分解还需真实派发与时钟数组。

## 本地重新执行

```powershell
python -B -m scripts.native_7200s env-c --preflight-only --output runs/results/NATIVE7200_ENV_C_20261212/preflight_repro
python -B -m scripts.native_7200s env-c --output runs/results/NATIVE7200_ENV_C_20261212/study_repro
python -B -m scripts.native_7200s env-c --review runs/results/NATIVE7200_ENV_C_20261212/study_repro --with-local-traces --output runs/results/NATIVE7200_ENV_C_20261212/review_repro
```

预检执行模型检查、布局约束、空载路径和双来源重放，物理步数为零。完整命令每次最多执行 1,153 GS，含恢复复验。请勿把复算和重跑混淆。正式 train 和 resume 仍使用各自原有配置。交付版在相同主入口增加离线复算选项，运行身份及编译产物哈希可能改变。复现应逐组核对实际输入指纹、终态指纹、动作矩阵及净回报。相同 Windows 构建要求精确重放，如环境不同先查终态差异，不能只比均值。

## 本次实际命令

```powershell
python -B -m scripts.native_7200s env-c --preflight-only --output runs/results/NATIVE7200_ENV_C_20261212/pre1
python -B -m scripts.native_7200s env-c --output runs/results/NATIVE7200_ENV_C_20261212/study 1> runs/results/NATIVE7200_ENV_C_20261212/study.stdout.log 2> runs/results/NATIVE7200_ENV_C_20261212/study.stderr.log
python -B -m pytest -p no:cacheprovider -q tests/native7200/test_city_demand.py tests/native7200/test_city_infrastructure.py tests/native7200/test_city_layouts.py tests/native7200/test_city_verify.py tests/native7200/test_city_value.py tests/native7200/test_environment_b_fork.py tests/native7200/test_configuration.py tests/native7200/test_migration_boundaries.py tests/native7200/test_city_report.py tests/native7200/test_config_audit.py tests/native7200/test_fixed_environment_b.py --basetemp=runs/results/NATIVE7200_ENV_C_20261212/unit_final
python -B -m scripts.native_7200s env-c --review runs/results/NATIVE7200_ENV_C_20261212/study --with-local-traces --output runs/results/NATIVE7200_ENV_C_20261212/review
python -B -m scripts.native_7200s env-c --review runs/results/NATIVE7200_ENV_C_20261212/study --with-local-traces --output runs/results/NATIVE7200_ENV_C_20261212/audit > runs/results/NATIVE7200_ENV_C_20261212/audit.stdout.log 2> runs/results/NATIVE7200_ENV_C_20261212/audit.stderr.log
python -B -m scripts.native_7200s env-c --review runs/results/NATIVE7200_ENV_C_20261212/study --output runs/results/NATIVE7200_ENV_C_20261212/published_recheck > runs/results/NATIVE7200_ENV_C_20261212/published.stdout.log 2> runs/results/NATIVE7200_ENV_C_20261212/published.stderr.log
python -B -m pytest -p no:cacheprovider -q tests/native7200/test_city_demand.py tests/native7200/test_city_infrastructure.py tests/native7200/test_city_layouts.py tests/native7200/test_city_verify.py tests/native7200/test_city_value.py tests/native7200/test_environment_b_fork.py tests/native7200/test_configuration.py tests/native7200/test_migration_boundaries.py tests/native7200/test_city_report.py tests/native7200/test_config_audit.py tests/native7200/test_fixed_environment_b.py --basetemp=runs/results/NATIVE7200_ENV_C_20261212/unit_locked > runs/results/NATIVE7200_ENV_C_20261212/locked.log 2>&1
```

第一次离线复算写向 review，仅用小文件的检查写向 check_published。两者都因设计集数值逐位比对停止，未产生审计表。原始窗口求和和按请求终态反算的设计集累计回报最多差 2.6 × 10⁻¹³。修正后用原窗口顺序精确匹配已封存的全部分数，同时要求独立逐请求复算的第一名及分阶段档位完全一致。不修改原始文件或阈值。最终审计输出为 audit，小文件复核写向 published_recheck，共有 12 个文件字节一致。复核命令执行时修正在工作区，随后按上表提交。没有重跑物理仿真。

重跑以上命令时改用新的输出路径和测试临时目录，以免覆盖日志。预检 pre1 在物理源码提交前完成，完整运行开始时使用已提交版本再次核验。PowerShell 把 C++ 进度流中的 NATIVE_EVENTS 写入 stderr，可能出现 NativeCommandError 外壳。以退出码、逐组 verified.json、完整 receipt.json 及独立复算为准。不同线程的进度输出可能交错，逐组数据使用独立文件。

## 账本口径

- study/day{7,23,33}/{20261113,20261117}/input.json 保存绝对外生输入摘要与进入引擎的相对时刻数组摘要。移动 UID 非负，固定设备 UID 为负。每个请求按到达期结算一次，1.5 秒未完成按 11.5 秒计。只在轨迹终点继续运行 1.50001 秒背景流。期末在途和尾窗新增的未完成请求不等于被截尾的目标请求。
- *.jsonl 保留各期原始值、每 300 秒 CPU/有线/无线任务数、CPU 与有线剩余量，以及 168 项期内利用率。*.npy 与 fork.chk 留在对应本机目录，hashes.json 列摘要。汇总 CSV 内的每条分叉含自己所属的完整前缀。按 execution.json 计物理工作量，MOVE/BACK 的前五期只运行一次。日号 23 需求 13 另做一次独立 29 期 KEEP 重放。不得对全部路径简单求和冒充实际 GS。
- 每组审计检查到达时刻、外生键、账本长度、时钟、终态、在途、费用、计分口径。原生与外部惩罚时延的均值误差小于 10⁻⁷ ms，完成时延总和误差小于 10⁻⁶ s，数量和指纹精确比较。只有留出主对照的 whole5 和 split5 记录完整阶段目的地、CPU 开始时刻和调度时刻。其他组可核对终态与费用，不可推断具体阶段的动态信用。
- audit/by_service.csv 中时延分项为整链减分阶段，正数表示分阶段改善。spillover.csv 为改变部署后减 KEEP，正数为变慢。origin_pressure.csv 是假设请求在来源区域执行时的负载强度，实际调度可跨区域。midnight_proxy.csv 仅为事后按费用估计的往返差，不能当作新物理轨迹。

## 从实际派发重算四次候选

下段仅访问本机档案，确认候选能从切换前已经完成的批次与真实负载恢复。事件列用于事后检查覆盖情况，记录相交的区域和活动类型编号。它们没有输入候选函数。只在不存在 action_check.csv 的新输出目录执行，复算时请使用新的文件名。

```python
from pathlib import Path
import json
from hashlib import sha256
import numpy as np
from edge_joint.native7200.validation.environment_b_fork import candidate
from edge_joint.native7200.validation.environment_b_build import routes
from edge_joint.native7200.validation.city_report import decode,read
from edge_joint.native7200.validation.city_demand import CityDemand
from edge_joint.native7200.validation.city_value import H,TEST,CUT
from edge_joint.native7200.validation.environment_b import table
root=Path("runs/results/NATIVE7200_ENV_C_20261212")
src=root/"study"
spec=read(src/"scenario.json")
hw=spec["hardware"]
delay=routes(hw)[2]
out=[]
for day in TEST:
    for key in spec["demand_keys"]:
        folder=src/f"day{day}"/str(key)
        record=read(folder/"decision.json")
        assert sha256((folder/"fork.chk").read_bytes()).hexdigest()==record["checkpoint"]
        info=read(folder/"input.json")
        batch=np.load(folder/"requests.npy",mmap_mode="r")
        def load(kind):
            return np.load(folder/(record["keep"]+"_"+kind+".npy"),mmap_mode="r")
        end,hosts=load("terminal"),load("hosts")
        start,stop=[r["first"] for r in info["records"][CUT-1:CUT+1]]
        ix=start+np.flatnonzero((end[start:stop]>0)&(end[start:stop]<=CUT*H))
        gs=json.loads((folder/(record["keep"]+".jsonl")).read_text().splitlines()[CUT-1])
        busy=np.array(gs["utilization"][:32])
        x=decode(record["before"])
        y,details=candidate(x,hw,delay,batch[ix],hosts[ix],busy)
        assert len(ix)==record["n_observed"] and np.array_equal(y, decode(record["after"]))
        assert all(record[k]==v for k,v in details.items())
        events=CityDemand(spec,key).events
        active=[(i,g) for t,w,i,g in events if t+w>day*86400 and t<day*86400+29*H]
        out.append(dict(day=day,key=key,**details,n_observed=len(ix),pending=record["active"],
                        events=json.dumps(active),candidate_check="PASS"))
table(root/"action_check.csv",out)
print(len(out),"decisions independently replayed")
```
