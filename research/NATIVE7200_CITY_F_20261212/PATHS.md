# 城市 E、F 单请求空载最优路径

**最终 F 主表下，分阶段部署相对完整部署每个 AP 多出 34,184 条可行执行路径，两份硬件各 320 个 AP 与服务组合的最小时延均未降低。** 该结论限于一次只考虑一条请求、可为这条请求单独选择部署的条件。未生成新需求或运行物理 GS。

## 比较对象

固定服务的串行阶段 \(k_1,\ldots,k_L\)，用 \(v_1,\ldots,v_L\) 表示各阶段实际执行节点。以 \(d_k\) 表示阶段 RAM、SSD 预留向量，\(C_i\) 为站点两项可用容量。所有容量不等式逐项成立。

|模式|每条路径的充要条件|
|---|---|
|`stage` 分阶段放置|每台站点满足 \(\sum_{j:v_j=i}d_{k_j}\le C_i\)。例如 0→1→0 的第一、三阶段必须一起放得进 0 号站点|
|`full` 完整服务放置|每个出现过的站点均满足 \(\sum_j d_{k_j}\le C_i\)。可在多个完整宿主之间选择各阶段的执行点|
|`pinned` 整链同机执行|满足完整放置条件，且所有执行节点相同|

必要性来自每个被执行阶段必须已有部署。充分性来自只需为这条请求在涉及的站点各放一份所需阶段或整链，额外副本不会降低该固定路径的空载用时。三类可行集合由小到大为 pinned、full、stage，因此相同条件下最小时延依次不增。

记 \(v_0\) 为 AP，\(b_k\) 为阶段输入 Mbit，\(U\) 为上行 Mbps，\(w_{ki}\) 为阶段在指定宿主实际需要的 CU，\(c_i\) 为 CPU 速率。按原生固定最少跳路由逐跳串行传输，同节点间没有有线时间。空载秒数为

\[
T(v)=\frac{b_{k_1}}{U}+
\sum_{j=1}^{L}\left[
 b_{k_j}\sum_{e\in P(v_{j-1},v_j)}\frac1{B_e}
 +\frac{w_{k_j,v_j}}{c_{v_j}}
\right].
\]

枚举全部 \(32^L\) 条路径，包括重复站点。先做容量检验，再对每个 AP 独立取最小值。按节点编号的字典序给出一条并列最优路径。当前有八类三阶段、两类两阶段服务，所以每个 AP 每套硬件共考虑 \(8\times32^3+2\times32^2=264,192\) 条不同服务与路径组合。

## 结果

原始 E 保留全部可用容量。角色草案 `draft_by_role` 按机器角色直接给定容量，保留为早期对照。最终 F 主表从原始 E 逐台独立缩放，RAM、SSD 均取原值的三分之二，分别向下取整至 0.25 GiB、1 GiB。

|容量表|总 RAM / SSD（GiB）|full 可行数|stage 可行数|stage 新增数|pinned 可行数|
|---|---:|---:|---:|---:|---:|
|原始 E|239 / 1,768|264,192|264,192|0|320|
|角色草案 `draft_by_role`|164 / 1,256|148,052|259,048|110,996|260|
|最终 F 主表|157 / 1,166|229,869|264,053|34,184|305|

计数为每个 AP 上十个业务之和，两份硬件各自核对。新增数为同表 stage 减 full。最终主表资源总量低于草案，能单独容纳完整服务的节点与业务组合却更多。单请求可行性取决于各站点容量与单个服务的匹配。三套表中，两份硬件各自 320 个组合的三项最小值逐项一致。下表适用于全部三套容量，等权计算每个 AP 和每个服务，未按需求频率加权。

|硬件键|full 均值 ms|stage 均值 ms|pinned 均值 ms|full 优于 pinned 的组合数|
|---|---:|---:|---:|---:|
|2026122301|158.311|158.311|158.612|25 / 320|
|2026122302|158.673|158.673|159.185|28 / 320|

三套表的最优分阶段路径所选站点仅有 10、11、19、24、27。前两台为 22 CU/s 的校园节点，最终 F 的 RAM、SSD 分别为 6.5、48 GiB。另三台为 18 CU/s 的计算节点，最终 F 分别为 6、42 GiB。每一台均能独立放下任一完整服务。因此这些最优路径在完整部署中也有对应的可行安排。并列最优解可能还有其他选法。

两硬件的最大同机执行损失都出现在 AP 30 的服务 6。路径 27→10→10 用时 326.250 ms，路径 10→10→10 用时 337.549 ms。前者多出 18.876 ms 的中间传输、约 7.576 ms 的计算，同时把首段有线时间从 100.667 ms 降至 62.917 ms。这里的 11.299 ms 差值来自完整部署下逐阶段选点。

这些单请求最小值可以用作理想空载参照。不同请求可能需要不兼容的部署组合。没有要求覆盖其他服务、使用一张共享矩阵、同时承载所有请求，亦未计入并发竞争、持有费和切换费。因此不能将表中均值作为可实现的共享系统成绩，也不能据此排除资源争用下分阶段部署的价值。

## 复算方法

`compare(hw)` 输出 320 行。每个模式含 `_candidates`、`_path`、`_ms`、`_access_ms`、`_inter_ms`、`_cpu_ms` 和 `_within_deadline`。各模式共用 `wireless_ms`。无容量可行路径时计数为零且时延与路径为空。超过 1.5 秒仍保留空载理论用时并标记，未将其替换为超时计罚值。

~~~python
import json
import math
from pathlib import Path
from edge_joint.native7200.validation.city_f_paths import compare

spec = json.loads(Path("configs/native7200/city_f.json").read_text(encoding="utf8"))
draft = spec["draft_by_role"] if "draft_by_role" in spec else spec["by_role"]
root = Path("runs/results/NATIVE7200_CITY_E_20261212/study2")
for key in spec["hardware_keys"]:
    ref = json.loads((root/str(key)/"scenario.json").read_text(encoding="utf8"))["hardware"]
    for label in ("E", "draft_by_role", "F"):
        hw = ref.copy()
        if label == "draft_by_role":
            pairs = [draft[role] for role in ref["roles"]]
            hw["ram_GiB"], hw["ssd_GiB"] = map(list, zip(*pairs))
        elif label == "F":
            hw["ram_GiB"] = [math.floor(8*r/3)/4 for r in ref["ram_GiB"]]
            hw["ssd_GiB"] = [math.floor(2*s/3) for s in ref["ssd_GiB"]]
        rows = compare(hw)
        if label == "E":
            baseline = rows
        for mode in ("full", "stage", "pinned"):
            assert all(r[mode+"_ms"] == b[mode+"_ms"] for r, b in zip(rows, baseline))
            print(label, key, mode, sum(r[mode+"_candidates"] for r in rows[:10]),
                  sum(r[mode+"_ms"] for r in rows)/len(rows))
~~~

运行 `python -B -m pytest -q -p no:cacheprovider tests/native7200/test_city_f_paths.py tests/native7200/test_city_f_resources.py`，路径 6 项、资源 14 项均通过。路径测试覆盖独立小图穷举、跨完整宿主、非相邻阶段同机累积占用、仅分阶段可行、不可行与超过截止时间的区分。
