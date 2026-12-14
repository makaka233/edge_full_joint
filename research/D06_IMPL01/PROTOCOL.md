# D06_IMPL01　小规模部署实现与验证

执行 [D06 数学设计](../D06/AI_RESEARCH_REVIEW.md)和[登记口径](../D06/PROTOCOL.md)。同一源码检出，主程序 physical 研究入口。正式训练默认策略和已暂停的 D05 均不改动。基线 bd0056a672ff630a32dccd17120da245b6502455。

- 使用 ENV_DEMAND01 的 MixDemand、相同的固定负载感知调度和原物理资源。部署网络只接收已结束的最近两期计数与边界物理观测，忽略相位。首装与后续网络独立。初始种子 13、14，后续网络用对应种子加 6000。每个角色三个参数块独立，噪声标准差 0.5，学习率 0.0003，每块每个已见观测上的 KL 上限 0.02。包含当前比例在内至多 16 次分布检查。
- 训练 126601 至 126608，每批一奇一偶，四批。每条四期。主动作在看见结果前固定。每个实际边界同时进行三种单块重抽对照。共享同一快照、请求序列和派发规则。主路径期末进入下一期，独立副本延续本地评分尾流。全批结束后才更新。失守即停，未到达后续状态不填补。记录潜变量和实际矩阵。首装、后续按每批预定 2、6 次机会归一。使用公开资料检索训练、留出键，未见与既有研究清单重合。
- 每期根据真实结清和上一期遗留请求的剩余责任量构造 D06 比较量，停算仅用生存时间。原程序统计只对完整连续轨迹给出。在途量严格超过 2500 且连续 30 秒才停算。所有物理失守保存原生现场。输出中 branches 第一项恒为真实执行，训练的其余三项依次对应全局、阶段和位置。reuse 给出实际执行的分支号。训练和留出各自共享相应的外生带。物理总秒数只累计真正执行的分支及尾流，不重复计算相同结果。
- 保存第 0、2、4 批检查点。完成训练后才打开 126701 至 126704。冻结均值模型逐条留出评估，末次另检验单次随机输出、保持同一首装。主路径可到达第二期后，末次均值另从同一快照评估替换成同批相反方向的已结束历史和保持当前部署。对照包括未训练 D02、历史 A/B 和用训练集分层样本与已有容量规划器固定的静态强基准。均不作为学习标签。没有从验证结果选模型。每条需求连续八小时，给出完整服务能力与成对时延。每种子共 15 个模型或规则组合。

在项目根目录运行。复跑更换输出子目录以保留首次结果。

~~~powershell
$r = "runs/results/D06_IMPL01"
$env:FAST_NATIVE_BUILD_DIR = "$PWD/$r/build01"
$env:OMP_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
python -B main.py --build-dir "$r/build01" prepare
python -B main.py --build-dir "$r/build01" physical --d06 check --output "$r/check03"
python -B -m pytest -q tests/native7200/test_d06.py --basetemp "$r/tmp-unit01" -o "cache_dir=$r/pytest-unit01"
python -B main.py --build-dir "$r/build01" physical --d06 run --output "$r/run01"
~~~

仿真执行文件、模型权重和原生停算快照留在本地对应结果目录。发布可复查的代码、运行清单、状态与权重指纹、矩阵和统计。检查阶段首次旧布局键名不一致，第二次发现标准快照不含分段计时，已修复独立比较入口，第三次检查通过。

## 核验与复现

请使用本分支 `782b8a5185630b745a0c9a2a5cce016c3978d240` 或之后的版本复跑。仿真实际版本 `09ec4ca41e43e5410d9733d7c0e137b17d77253a` 与离线核验版本 `afd968e0ad0a87f9756e80da5af71b24eef05646` 当时都继承了工作区未提交的匹配方法，发布版本已将相同方法独立放入 D06。结果目录需要使用新名称，并将下列路径同步替换。保留原始目录用于查证。

~~~powershell
python -B -m pytest -q tests/native7200/test_d06.py tests/native7200/test_d01.py tests/native7200/test_d02.py tests/native7200/test_d03.py tests/native7200/test_env_implement.py tests/native7200/test_physical_state_metamorphic.py --basetemp "$r/tmp-regression02" -o "cache_dir=$r/pytest-regression02"
python -B main.py --build-dir "$r/build01" physical --d06-review "$r/run01" --output "$r/verify01"
~~~

核验重新生成每条需求的四期字节流，检查真实提交矩阵、训练潜变量解码、反馈公式、实际分支及更新次数、已存停算现场和整期负载。核验程序不推进仿真。已公开的轻量文件可以独立做动作和反馈复核。没有本地 .chk 时，restored 计数和 failures 现场表为空。要复查现场需先重跑仿真。整期回算用的是完整外生带，含早停后未进入物理引擎的请求，只作离线解释。

## 停算前缀与分需求对照

以下为出结果后加做的只读算术核查，不参与模型或基线的选择。它对末次均值主路径按真实到达数截断，核对停算时间，计算每阶段在该前缀的工作量与其全部可用 CPU 时间之比。对照以相同长度的需求前缀计算。另对 A、B、强静态按需求方向分别取八个同长度期的均值。使用公开文件时没有 .pt 将跳过权重指纹核对。本地本轮实际检查了六份权重。

~~~powershell
@'
from pathlib import Path
from hashlib import sha256
import json
import numpy as np
from simulation.demand_mix import MixDemand, H
from simulation.topology import CPU, STAGE_SERVICE, WORK

root = Path("runs/results/D06_IMPL01")
f, v = root/"run01", root/"verify01"
read = lambda path: json.loads(path.read_text(encoding="utf8"))
review = read(v/"review.json")
out = {k:review[k] for k in ("sha","run_sha")}
prefix, grouped = {}, {}
for path in f.glob("init*.pt"):
    assert sha256(path.read_bytes()).hexdigest() == read(path.with_suffix(".json"))["sha256"]
for seed in range(126701,126705):
    d = MixDemand(seed)
    tape = []
    for j in range(2):
        tape.append(d.read(j*H,(j+1)*H))
        d.advance()
    for init in (13,14):
        tag = f"eval-d06-{init}-4-{seed}"
        t = read(f/(tag+".json"))
        k = t["periods"]-1
        stem = f"{tag}-p{k+1}"
        assert t["severe"] and sha256(tape[k].tobytes()).hexdigest()==t["tapes"][k]
        n = t["arrivals"]-sum(map(len,tape[:k]))
        rows = tape[k]
        assert rows[n-1]["t"]<=t["stop_s"]<=rows[n]["t"]
        dt = t["stop_s"]-k*H
        counts = np.bincount(rows["svc"][:n],minlength=10)
        work = counts[np.asarray(STAGE_SERVICE)]*np.asarray(WORK)
        x = np.load(f/(tag+".npz"))[stem+"-x"]
        capacity = x@np.asarray(CPU)*dt
        ratios = work/capacity
        i = int(np.argmax(ratios[0]))
        prefix[stem] = dict(arrivals=n,seconds=dt,stage=i,service=int(STAGE_SERVICE[i]),
            hosts=np.flatnonzero(x[0,i]).tolist(),work=float(work[i]),
            available=float(capacity[0,i]),ratio=float(ratios[0,i]),
            stage_max=ratios.max(1).tolist())
    for name in ("A","B","strong"):
        trial = read(f/f"eval-{name}-{seed}.json")
        for j,p in enumerate(trial["period_data"]):
            sign = "+" if (seed%2==1)==(j<2) else "-"
            grouped.setdefault(name+sign,[]).append(p["branches"][0]["mean_ms"])
out["stopped_prefix"] = prefix
out["static_equal_period_ms"] = {key:float(np.mean(a)) for key,a in grouped.items()}
(v/"prefix.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
'@ | python -B -
~~~
