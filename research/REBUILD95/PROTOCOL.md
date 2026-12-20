# REBUILD95 · 第二阶段 2.2 部署耦合与可分解性

[规划](../REBUILD84/PROTOCOL.md) · [起点 6feb32f5](https://github.com/makaka233/edge_full_joint/commit/6feb32f5197574c22f2e99b7bb07f38b2a2a6292) · [上轮设计](../REBUILD94/PROTOCOL.md) · [受控运行](../../tests/verify_rebuild95.py)

## 先定问题与取样

在四个已用场景 90000001–90000004 的原始首帧、空系统和原序到达下，用相同临时调度规则和独立构造的 ABC 基图。168 期初始化，只读第一个两小时。原图及 S4 核验行已有结果，不能当作留出场景。每组选择 12 对变化，合并重复的原图与单改图。先查每行覆盖、RAM 和 SSD，非法角只用于论证可行域。四角齐全才比较成本。无搜索、学习或策略替换。

沿用 A 至 E 角色。行号从 0 起，数字加 D 或 E 表示在对应空闲节点增配该行，10A 唯一表示删去 S4 与索引共址的核验。D、E 是两处 24/640 空闲点。核验行依业务顺序为 1、4、7、10、13、16、19、21。

1. 同链。S4 索引 9D 或 9E 分别与另一空点增加核验、删除 10A 交叉。
2. 同 CPU。S4 和 S7、S1 和 S8 的核验分别在 D 或 E 同增。允许同时共路。
3. 候选同向链路。枚举不同业务的 56 个有序核验行对 $(i,j)$。从各自原有索引点到 D、E 的有向路径并集之间取交集，大小记 $q(i,j)$。第一对取反序为零的正值中最大者，第二对取余下正值中最大者。平局均按行号字典序。
4. 无直接共享。先取上项第一对反序，再在余下零值中取扩展至全部新旧核验点后共用有向边最少者。检查两种匹配范围。节点互换同时改变相对速度和地理位置，不能用组间差估计单一链路因果效应。

只读记录各行到各节点的派发数、每个 CPU 和有向链路的请求驻留积分。双改图另记两个指定行与目的地的任务同时活跃在同一资源上的秒数。删除角天然无该任务，不当阴性证据。该计时按资源各计一次，含未完成部分。共同候选路径、实际派发、同时占用和成本相互影响逐一检查。

## 事前判读

用 $F=1000J(7200)/M$ 表示每次到达累计毫秒，包含未完成年龄。负差有利。记 $x=F_{10}-F_{00}, y=F_{01}-F_{00}, I=F_{11}-F_{10}-F_{01}+F_{00}$。比较条件边际、变号、独立按负边取舍（零取不改）与四角最低的实际差距，列绝对交互超过 0.1 和 1 ms 的数量，作为量级敏感性，不作显著性或业务门槛。拆分 CPU 与有线驻留，核对忙时及额外竞争，按 900 秒窗口检查抵消。利用上轮完整子集去重同一行二阶项，检查改变第三点后的交互。仅作条件比较，四个场景分别列出，不把请求、窗口、共用图的多对变化当独立重复。

## 运行与停止

用户授权上限 128 次两小时推进、4 并发进程、20 分钟、1 GB。设计去重后各 26、29、28、27 张，共 110 次。风险即停该图，不拼接或外推缺角。先复核首组基图和 10D，再复核其余三组同图，再核对各组 10A 和 10E。与 REBUILD94 原 DLL 快照逐字段比对，失配即停扩样。每次检查同起点、外生指纹、窗口、守恒、矩阵、共享积分和派发覆盖。单进程四工作线程，1150 秒看门计时，先记调用再推进。原始输出仅存 `runs/results/REBUILD95/r1/`，manifest.json 包含源码和引擎版本、原图、方案与角色，单图文件按种子和变化命名，end.json 存预算和散列。拒绝覆盖。

项目根目录用 PowerShell 构建带 `REBUILD95_AUDIT` 的独立 DLL，再运行主入口。原有 DLL 保持原样，正常编译不含新增审计。复核依赖原 [REBUILD94 数据](../REBUILD94/EVIDENCE.md)。

```powershell
$res="runs/results/REBUILD95"
$zig=".\runs\results\NATIVE_7200S_WINDOWS\toolchain\ziglang\zig.exe"
$env:ZIG_LOCAL_CACHE_DIR="$PWD/$res/zig-local"
$env:ZIG_GLOBAL_CACHE_DIR="$PWD/$res/zig-global"
$flags=@("-std=c++17","-O2","-DREBUILD25_ACCEPTANCE","-DREBUILD29_ACCEPTANCE","-DREBUILD30_ACCEPTANCE","-DREBUILD47_CAPACITY","-DREBUILD51_OPEN","-DREBUILD58","-DREBUILD60","-DREBUILD61","-DREBUILD95_AUDIT")
New-Item -ItemType Directory -Force -Path $res | Out-Null
& $zig c++ @flags -shared simulation/native/native_api.cpp -o "$res/engine.dll" 2> "$res/build.log"
if ($LASTEXITCODE -eq 0) { python -B -m training.deployment rebuild95 }
```
