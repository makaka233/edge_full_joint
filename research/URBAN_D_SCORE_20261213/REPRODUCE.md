# 复算说明

从仓库根目录使用 Windows PowerShell 与已有 Python。无需安装或改系统。上轮权重不作为 D 初始化来源。D 按种子重建，源材料来自已跟踪的 URBAN_INFERENCE_20261213 和 URBAN_D_GRAPH_20261213。零 GS 文件包含原始完整矩阵，物理验证另需原机本地的 DLL 和 S，二者未上传。

实际机器使用 Python 3.11.7、PyTorch 2.11.0+cpu、SciPy 1.17.1、NumPy 2.4.6。DLL 路径、S 权重和 SHA256 记录在 [物理输出](../../runs/results/URBAN_D_SCORE_20261213/physical/physical.json) 的 source 字段。目录在同一项目下，机器缺少相同原件时只能核对提交的统计记录，不能声称已完成本机重放。

## 检查

```powershell
$r = 'runs/results/URBAN_D_SCORE_20261213'
$tag = Get-Date -Format 'yyyyMMdd_HHmmss_fff'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -B -m pytest -q -p no:cacheprovider tests/native7200/test_graph_action.py tests/native7200/test_urban_graph.py tests/native7200/test_urban_graph_history.py tests/native7200/test_urban_graph_math.py tests/native7200/test_urban_profile.py tests/native7200/test_urban_review.py tests/native7200/test_urban_demand.py tests/native7200/test_urban_score_metrics.py tests/native7200/test_urban_score_physics.py tests/native7200/test_urban_score_audit.py --basetemp "$r/test_$tag"
```

此轮定向测试第一次 80 项，复用参考修复和回归测试后 82 项。日志在 tests.log、tests_final.log。涉及的测试只读取已归档证据，跳转到初始代码提交时证据还未加入 Git。

## 执行记录

以下路径记录本轮实际输出，不可覆盖。首次以 scores 启动被 Windows 拒绝创建多进程管道，未运行模型。checked 在允许创建 Windows 进程管道的环境中执行。首轮约束求解有两组超时。completed 仅使用锁定的 checked 集合，重新核验未完成案例。完整批量核验命令会从头开始，可能再触发 30 秒上限。不要修改失败文件或把近似解写入结果。

```powershell
python -B -m scripts.native_7200s audit-d-score --output "$r/scores"
python -B -m scripts.native_7200s audit-d-score --output "$r/checked"
python -B -m scripts.native_7200s audit-d-score --output "$r/completed" --complete-from "$r/checked"
python -B -m scripts.native_7200s audit-d-score --output "$r/replay" --physics-from "$r/completed"
python -B -m scripts.native_7200s audit-d-score --output "$r/physical" --physics-from "$r/completed" --reuse-references "$r/replay"
```

原 replay 命令在 fdd2012a 完成两条参考后，错误读取仅写入文件的利用率导致退出。81505fc7 修复后 physical 命令再执行 24 条。两条参考通过原日志摘要、输入和原始终态复核。仅限本地原始文件齐全时可用该恢复开关。复现新运行使用修复后的单条命令，不重复运行恢复步骤。

## 复验

从已发布分支复算时使用全新输出名。下列第一行独立执行完整 30 秒工程检查，第二行只用于复算已锁定的超时输入。第三行会运行 26 个独立完整物理窗口，只有已核验的输入才能进入，追加 --dry-run 仅查看命令。在其他机器上缺少所需本地文件时，改用附带的 physical.json 复核各方案。

```powershell
python -B -m scripts.native_7200s audit-d-score --output "$r/new_$tag"
python -B -m scripts.native_7200s audit-d-score --output "$r/complete_$tag" --complete-from "$r/checked"
python -B -m scripts.native_7200s audit-d-score --output "$r/replay_$tag" --physics-from "$r/completed" --dry-run
```

核对同一实现、模型、精度与求解器版本下的输入和模型哈希，逐位比较每个 matrix_hex 及 latent_sha256。硬件耗时不作逐位要求。不同版本求解器平局择优可能改变矩阵，未验证跨平台等价。

## 基于已有数据的分析

在根目录只读原始 npy 复算派发和乐观容量下界。不要替换归档 csv，以下版本输出到新目录。

```powershell
@'
import json, numpy as np, csv
from pathlib import Path
base = Path("runs/results/URBAN_D_SCORE_20261213/physical")
from datetime import datetime
out = base.parent / datetime.now().strftime("offline_%Y%m%d%H%M%S%f")
out.mkdir()
cfg = json.loads(Path("runs/results/URBAN_INFERENCE_20261213/study/2026122501/scenario.json").read_bytes())
hw = cfg['hardware']
record = json.loads((base/"physical.json").read_bytes())
assert record["gs"]==26 and len(record["rows"])==26
report = []
for row in record["rows"]:
    arm, n, key = row["arm"], row["arrived"], row["key"]
    folder = base/"physics"/str(key)
    x = np.unpackbits(np.frombuffer(bytes.fromhex(json.loads((folder/"plans.json").read_bytes())[arm][0]), np.uint8)).reshape(28,32).astype(bool)
    jobs = np.load(folder/"requests.npy")[:n]
    ends = np.load(folder/(arm+"_terminal.npy"))[:n]
    hosts = np.load(folder/(arm+"_hosts.npy"))[:n]
    util = json.loads((folder/(arm+".jsonl")).read_bytes())["utilization"]
    assert (ends != 0).all() and (ends<0).sum()==row["timeouts"]
    assert abs(row["reward_raw"] + .01*row["penalized_ms"] + row["total_cost"]) < 1e-8
    for sid,chain in enumerate(hw["services"]):
        which = jobs["service"] == sid
        t = ends[which]
        dt = np.where(t<0,11500.,(t-jobs["t"][which])*1000)
        peak = max(util[j] for i in chain for j in np.flatnonzero(x[i]))
        report.append(dict(day=row["day"], arm=arm, service=cfg["urban"]["services"][sid][0],
             requests=len(t), timeouts=int((t<0).sum()),penalized_ms=float(dt.mean()),
             replicas="/".join(str(x[i].sum()) for i in chain),
             sole_hosts="/".join(str(int(np.argmax(x[i]))) if x[i].sum()==1 else "-" for i in chain),
             dispatched_to="/".join(str(np.count_nonzero(np.bincount(hosts[which,j],minlength=33)[1:])) for j in range(len(chain))),
             peak_cpu=peak))
with (out/"by_service.csv").open("x",newline="",encoding="utf8") as f:
    writer=csv.DictWriter(f,fieldnames=list(report[0]))
    writer.writeheader()
    writer.writerows(report)

from pathlib import Path
import numpy as np, json, csv, math
root=Path('runs/results/URBAN_D_SCORE_20261213/physical')
hw=json.loads(Path('runs/results/URBAN_INFERENCE_20261213/study/2026122501/scenario.json').read_bytes())['hardware']
cert=[]
for r in json.loads((root/'physical.json').read_bytes())['rows']:
    sub=root/'physics'/str(r['key'])
    arm=r['arm']
    b=np.load(sub/'requests.npy')[:r['arrived']]
    end=np.load(sub/(arm+'_terminal.npy'))[:len(b)]
    layout=json.loads((sub/'plans.json').read_bytes())[arm][0]
    x=np.unpackbits(np.frombuffer(bytes.fromhex(layout),np.uint8)).reshape(28,32).astype(bool)
    for sid,chain in enumerate(hw['services']):
        mask=b['service']==sid
        arrivals=b['t'][mask]
        actual=int((end[mask]<0).sum())
        assert np.all(np.diff(arrivals)>=0)
        # Optimistic microsecond grid. Service time shortened, deadline
        # extended and release moved earlier. Every job requires all stages.
        best=0
        peak=0.
        site=stage=None
        for i in chain:
            if x[i].sum()!=1: continue
            j=int(x[i].argmax())
            seconds=hw['work_by_host_CU'][i][j]/hw['cpu_CU_s'][j]
            peak=max(peak,len(arrivals)*seconds/7200)
            duration=math.floor(seconds*1e6)-1
            finish=lost=0
            for t in arrivals:
                ready=math.floor(t*1e6)-1
                deadline=math.ceil((t+1.5)*1e6)+1
                candidate=max(ready,finish)+duration
                if candidate<=deadline: finish=candidate
                else: lost+=1
            if lost>best: best,site,stage=lost,j,i
        assert best<=actual
        cert.append(dict(day=r['day'],arm=arm,service=sid,requests=len(arrivals),actual=actual,
                         max_sole_pressure=peak,unavoidable_at_least=best,host=site,stage=stage))
with (out/'service_bound.csv').open('x',newline='',encoding='utf8') as f:
    wr=csv.DictWriter(f,fieldnames=list(cert[0]))
    wr.writeheader()
    wr.writerows(cert)
for a in ['ref','A_mean','B_mean','A_sample','B_sample','C_sample','D_sample']:
    rr=[z for z in cert if z['arm'].endswith(a)]
    print(a,sum(z['actual'] for z in rr),sum(z['unavoidable_at_least'] for z in rr))
print(max(cert,key=lambda q:q['unavoidable_at_least']))
'@ | python -B -
```
