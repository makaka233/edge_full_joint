# 本轮复核与复现

物理提交 `1c6b304200e7b6b8272d0c44c1a31831fa303d67`。从项目根目录运行，使用[封存输入](../../runs/results/NATIVE7200_CITY_F_20261212/design/receipt.json)与[研究协议](PROTOCOL.md)。没有使用评价日搜索布局。

## 不重复仿真的复算

发布目录包含每期账本、签名、布局、输入摘要、日统计、守恒结果及编译检查。主入口允许本地大型 .npy 缺席时核验发布表，并重算日指标和 24 项配对。逐请求派发仍需本机原始数组。使用新的输出目录。

~~~powershell
python -B -m scripts.native_7200s env-f --review runs/results/NATIVE7200_CITY_F_CHECK_20261212/study --output runs/results/NATIVE7200_CITY_F_CHECK_20261212/review_again
~~~

## 本机实际命令

首次 pytest 因结果父目录尚未建立，19 项通过、9 项临时目录初始化报错。建立父目录后原样重跑 28 项通过，未跳过测试。日志用 PowerShell 重定向保存。

~~~powershell
python -B -m pytest -q -p no:cacheprovider tests/native7200/test_city_f_check.py tests/native7200/test_city_f_pairs.py tests/native7200/test_city_e.py tests/native7200/test_city_e_review.py tests/native7200/test_prototype_verify.py --basetemp=runs/results/NATIVE7200_CITY_F_CHECK_20261212/precheck
python -B -m scripts.native_7200s env-f --holdout --output runs/results/NATIVE7200_CITY_F_CHECK_20261212/study
python -B -m scripts.native_7200s env-f --review runs/results/NATIVE7200_CITY_F_CHECK_20261212/study --output runs/results/NATIVE7200_CITY_F_CHECK_20261212/review
~~~

已封存的 study 和 review 禁止覆盖。只有重新执行完整物理试验才需要 --holdout，须另用新目录。需要项目内的便携 Zig、原 CPU 版 PyTorch 和历史调度模型。只读 `runs/results/NATIVE7200_FORMAL_20261212/13/formal336_seed13_14/seed13_evaluation.pt` 的 late_S。归档 SHA256 为 `fe58ebb67f03839eea172fee0eabbb2df31d8a6624efb1f3436a59744973169d`，权重向量 SHA256 为 `ef9679dc4bed8bee31b4ea0ff1ec2f616db1a26f1dd22c3bfd2f3e6328103067`。模型、DLL、编译缓存、逐请求内存映射文件保留在本机。

## 已执行派发的耗时分解

以下脚本只读取本机已完成的记录，无新增 GS。输出 dispatch_accounting.csv，拒绝覆盖，重查时改用新的输出文件名。按实际路径求每个正常完成请求独占各资源的传输和处理时间，把实际总时延减去它得到资源共享额外耗时，包括无线、有线和 CPU。调度本身受负载影响，该分解不能替代移除拥塞后重新调度的反事实。超时请求以整笔 11500 ms 另列，各贡献都除以总请求数，与已核日惩罚时延核对至 1e-6 ms。

~~~powershell
@'
import csv
import numpy as np
from pathlib import Path
from edge_joint.native7200.validation.city_e import read, table, digest
from edge_joint.native7200.validation.environment_b_build import routes

root = Path("runs/results/NATIVE7200_CITY_F_CHECK_20261212")
rows = []
for d in csv.DictReader((root/"review/daily.csv").open(encoding="utf8")):
    h, key, name = d["hardware"], d["key"], d["arm"]
    group = root/"study"/h/key
    hw = read(group.parent/"scenario.json")["hardware"]
    hashes = read(group/"hashes.json")
    def trace(file):
        assert digest(group/file) == hashes[file]
        return np.load(group/file, mmap_mode="r")[:int(d["arrived"])]
    b = trace("requests.npy")
    end = trace(name+"_terminal.npy")
    hosts = trace(name+"_hosts.npy")
    hop = routes(hw)[2]
    exclusive = np.array(hw["work_by_host_CU"])/hw["cpu_CU_s"]
    payload = np.asarray(hw["input_Mbit"])
    head = np.array([c[0] for c in hw["services"]])
    totals = np.zeros(6)
    for i in range(0,len(b),100000):
        sl = slice(i,i+100000)
        ok = end[sl]>0
        seq = hosts[sl][ok].astype(int)-1
        previous = b["ap"][sl][ok]
        k = head[b["service"][sl][ok]]
        floor = np.zeros((len(k),4))
        floor[:,0] = payload[k]/hw["ap_Mbps"]
        for j,site in enumerate(seq.T):
            used = site>=0
            stage = k[used]+j
            floor[used,1] += exclusive[stage,site[used]]
            floor[used,2+int(j>0)] += payload[stage]*hop[previous[used],site[used]]
            previous = site
        delta = end[sl][ok]-b["t"][sl][ok]-floor.sum(1)
        assert np.all(delta >= -1e-5)
        totals += np.r_[1000*floor.sum(0),1000*delta.sum(),11500*(~ok).sum()]
    totals /= len(b)
    assert abs(totals.sum()-float(d["penalized_ms"])) < 1e-6
    rows.append(dict(hardware=h,key=key,arm=name,uplink=totals[0],cpu=totals[1],
                     access=totals[2],inter=totals[3],path_ms=totals[:4].sum(),
                     sharing_ms=totals[4],timeout_ms=totals[5],penalized_ms=totals.sum()))
table(root/"dispatch_accounting.csv",rows)
print("Reconciled", len(rows), "actual paths")
'@ | python -B -
~~~

## 证据位置

- [执行回执](../../runs/results/NATIVE7200_CITY_F_CHECK_20261212/study/receipt.json) 和 [模型及代码指纹](../../runs/results/NATIVE7200_CITY_F_CHECK_20261212/study/identity.json)。各硬件目录下的 build/checks.json、inter_probe.csv、receipt.json 记录计算表、路由、到期和阶段传输探针。
- study/硬件键/需求键/ 下的 input.json、plans.json、boundaries.json、verified.json、cpu_ledger.csv、summary.csv、periods.csv、逐臂 jsonl 及 hashes.json。*.npy 为本机逐请求执行点、计时和终态。
- [日指标](../../runs/results/NATIVE7200_CITY_F_CHECK_20261212/review/daily.csv)、[逐期指标](../../runs/results/NATIVE7200_CITY_F_CHECK_20261212/review/periods.csv)、[配对差值](../../runs/results/NATIVE7200_CITY_F_CHECK_20261212/review/contrasts.csv)、[资源占用分解](../../runs/results/NATIVE7200_CITY_F_CHECK_20261212/dispatch_accounting.csv)。saved_ms 是对照减被考察方案，delta_reward 是被考察方案减对照。两者越大越好。
