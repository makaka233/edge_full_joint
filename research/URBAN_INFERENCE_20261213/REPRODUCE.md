# 复现与接手

运行提交 `355d450c33a87ac16a9e46d062df72e8ae9edc89`。从项目根目录执行。保留 [原始设计协议](PROTOCOL.md) 和原生 7200 秒工程依赖。所有输出均在 runs/results/URBAN_INFERENCE_20261213/ 之下，必须使用新目录。

## 低成本检查

```powershell
python -B -m scripts.native_7200s env-urban --review runs/results/URBAN_INFERENCE_20261213/study --output runs/results/URBAN_INFERENCE_20261213/review_again
python -B -m scripts.native_7200s env-urban --plan --output runs/results/URBAN_INFERENCE_20261213/plan_again
```

第一行仅核对已发布记录、重新汇总和画图。第二行只重建两个历史日的参考需求与矩阵，校验实际物理输入前的部署日程 SHA256。两者都不推进物理时钟。仅凭 Git 中的逐期和汇总表可核算日结果，不能重建已执行请求的完整轨迹。

## 原始执行

```powershell
python -B -m pytest -q -p no:cacheprovider tests/native7200/test_urban_demand.py tests/native7200/test_urban_profile.py tests/native7200/test_urban_review.py tests/native7200/test_city_e.py tests/native7200/test_city_f_check.py tests/native7200/test_prototype_verify.py --basetemp=runs/results/URBAN_INFERENCE_20261213/tests
python -B -m scripts.native_7200s env-urban --holdout --output runs/results/URBAN_INFERENCE_20261213/study
python -B -m scripts.native_7200s env-urban --review runs/results/URBAN_INFERENCE_20261213/study --output runs/results/URBAN_INFERENCE_20261213/review
```

第二行包含完整构建和 216 GS。已存档时不要再次向同一目录写入。复现需项目的 Windows 便携 Zig、Python 3.11、NumPy、PyTorch、Matplotlib 与原生工程依赖。保留原始城市 D、E、F 的受控输入和基线签名。调度器只读 runs/results/NATIVE7200_FORMAL_20261212/13/formal336_seed13_14/seed13_evaluation.pt 的 late_S，文件 SHA256 为 fe58ebb67f03839eea172fee0eabbb2df31d8a6624efb1f3436a59744973169d。模型与编译工具不上传。S 的资源先验保持启用，探索与更新都为零。

[study/identity.json](../../runs/results/URBAN_INFERENCE_20261213/study/identity.json) 是运行与配置索引。study/2026122501/ 下有两张参考日原始表 prior_9.json、prior_12.json、配置和构建回执。每个评价日的 input.json 给出外生指纹与计数，plans.json 给出逐期矩阵，aliases.json 记录被完全相同路径复用的角色。每个十六进制矩阵按高位优先解包并重排为 28×32。逐请求 *.npy 仅在本地，签名在 hashes.json。验证程序检查已签名小文件；本机还有数组时同步核对其哈希。

## 补充复算

以下 PowerShell 片段仅对本机已运行的派发和原始需求做只读核对。保留完整时间、位置、UID 及固定设备类型，在同一键下重建旧需求。仅完成请求计算独占路径与共享资源增加的时延，超时单独记 11500 ms，各项均按全部到达数归一化。共享耗时包含 CPU、无线和有线，保持实际路径不变。此项无法预测重新调度的结果。结果文件只可新建，重复核对时请另取两个新文件名。

```powershell
@'
import csv
from pathlib import Path
import numpy as np
from edge_joint.native7200.validation.city_e import read, table, digest
from edge_joint.native7200.validation.environment_b_build import routes
from edge_joint.native7200.validation.prototype_demand import PrototypeDemand

out=Path("runs/results/URBAN_INFERENCE_20261213")
root=out/"study/2026122501"
city=read(root/"scenario.json")
hw=city["hardware"]
spec=city["urban"]
models=np.array([c[s[1]] if s[1] is not None else -1 for c,s in zip(hw["services"],spec["services"])])
heads=np.array([c[0] for c in hw["services"]])
sizes=np.asarray(hw["input_Mbit"])
exclusive=np.asarray(hw["work_by_host_CU"])/hw["cpu_CU_s"]
route=routes(hw)[2]
sites=list(map(int,spec["inference_sites"]))
traffic,account=[],[]
for day,key in ((23,20270211),(26,20270212)):
    group=root/str(key)
    checks=read(group/"hashes.json")
    def array(name):
        assert digest(group/name)==checks[name]
        return np.load(group/name,mmap_mode="r")
    batch=array("requests.npy")
    original=PrototypeDemand({"days":56},key)
    spans=[]
    for r in read(group/"input.json")["records"]:
        step=day*12+r["gs"]-1
        old=original.requests(step)
        if r["tail"]:
            old=old[old["seconds"]<step*7200+1.50001]
        window=slice(r["first"],r["first"]+r["count"])
        new=batch[window]
        assert np.array_equal(new["t"]+day*86400,old["seconds"])
        assert all(np.array_equal(new[k],old[k]) for k in ["uid","ap"])
        changed=new["service"]!=old["service"]
        assert not changed[old["uid"]<0].any()
        traffic.append(dict(day=day,gs=r["gs"],tail=r["tail"],arrived=len(new),
            fixed=int((old["uid"]<0).sum()),changed_mobile=int(changed.sum()),
            **{f"s{i}":v for i,v in enumerate(np.bincount(new["service"],minlength=10))}))
        if not r["tail"]:
            spans.append(window)
    for a,tot in read(group/"verified.json")["arms"].items():
        hosts=array(a+"_hosts.npy")
        end=array(a+"_terminal.npy")
        for i,sl in enumerate(spans):
            b=batch[sl]
            done=end[sl]>0
            n=len(b)
            sid=b["service"][done]
            chain=hosts[sl][done].astype(int)-1
            off=chain[:,0]//8!=b["ap"][done]//8
            first=b["ap"][done]
            idle=sizes[heads[sid]]/hw["ap_Mbps"]
            acc=np.zeros(len(sid),bool)
            for j,site in enumerate(chain.T):
                used=site>=0
                stage=heads[sid[used]]+j
                idle[used]+=exclusive[stage,site[used]]+sizes[stage]*route[first[used],site[used]]
                acc[used]|=np.isin(site[used],sites)&(stage==models[sid[used]])
                first=site
            remote=((chain[:,1:]>=0)&(chain[:,1:]!=chain[:,:-1])).any(1)
            shared=end[sl][done]-b["t"][done]-idle
            assert (shared>=-1e-5).all()
            terms=np.array([idle.sum()*1000,shared.sum()*1000,(~done).sum()*11500])/n
            assert abs(terms.sum()-sum(tot["per_period_ms"][i][k] for k in ("cpu","access","wireless","inter","penalty")))<1e-6
            account.append(dict(day=day,arm=a,gs=i+1,arrived=n,completed=done.sum(),
                model_on_special=acc.sum(),first_off_region=off.sum(),stage_handoff=remote.sum(),
                idle_ms=terms[0],sharing_ms=terms[1],timeout_ms=terms[2]))
table(out/"demand_check.csv",traffic)
table(out/"dispatch_check.csv",account)
print("Checked",len(account),"GS and",len(traffic),"input blocks including tails")
'@ | python -B -
```

## 分业务尾部

事后取 675 ms（约为周末最佳常驻完成 P99）作为两方案共同的计数切点，检查发生变化的业务。验收判定仍使用原始全精度 P99，未替换为这一切点。

```powershell
@'
from pathlib import Path
import numpy as np
import csv, json
from edge_joint.native7200.validation.environment_b import table
r=Path('runs/results/URBAN_INFERENCE_20261213')
base=r/'study/2026122501'
rows=[]
for tag in csv.DictReader((r/'review/daily.csv').open(encoding='utf8')):
    day,key,a=tag['day'],tag['key'],tag['arm']
    g=base/key
    n=int(tag['arrived'])
    b=np.load(g/'requests.npy',mmap_mode='r')[:n]
    t=np.load(g/(a+'_terminal.npy'),mmap_mode='r')[:n]
    threshold=float(tag['p99_completed_ms'])
    for i in range(10):
        use=b["service"]==i
        dt=1000*(t[use]-b['t'][use])
        done=dt[dt>=0]
        rows.append(dict(day=day,arm=a,service=i,arrived=len(dt),timeouts=len(dt)-len(done),
            above_arm_p99=int((done>threshold).sum()),completed_ms=done.mean(),
            service_p99_ms=np.quantile(done,.99),over_675_ms=int((done>675).sum())))
        if a in ('D','B') and day=="26":
            print(a,i,len(dt),len(dt)-len(done),round(done.mean(),2),round(np.quantile(done,.99),2),int((done>threshold).sum()),int((done>675).sum()))
    assert sum(row['timeouts'] for row in rows[-10:])==int(tag['timeouts'])
table(r/'tail_check.csv',rows)
'@ | python -B -
```

|补充证据|SHA256|
|---|---|
|demand_check.csv|c7e1b36a12b3d79af5c82b70d92110ab8f54db739abefeb31bd3bd990468ffd5|
|dispatch_check.csv|9d2b5ca3072546a0e9d5747b0007e6f577fc1c95ba91d59ab4a17b16dd32b7c0|
|tail_check.csv|aae16a9868f6e6597ab47a8b85350a6eccc69aae0d4be82e77c684c615e40105|

旧 F 负载诊断取 [原配对日表](../../runs/results/NATIVE7200_CITY_F_CHECK_20261212/review/daily.csv) 中每组按 Reward 选择的最佳常驻。以本机各组 requests.npy 计分前缀、相应 *_hosts.npy 的非零执行点、scenario.json 的阶段工作量复算。令 k 为服务首阶段编号加请求内阶段序号，i 为宿主记录值减一。按实际派发累加 work_by_host_CU[k,i]，计算 cpu_CU_s≥18 各站工作量占比。未用总请求数代替阶段工作量。以每个阶段最小的 work_by_host_CU[k,i]/cpu_CU_s[i] 得到空载最快站集合。
