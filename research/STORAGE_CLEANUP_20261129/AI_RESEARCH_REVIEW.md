# 2026-11-29 runs 存储清理回执

已删除 10813 个文件，逻辑大小 17.190280 GiB；计入新增紧凑证据后的净减容 16.717652 GiB。
项目文件总量 75.227192 → 58.509540 GiB。
受保护文件 5889 个，路径、大小及修改时间核验全部不变；未运行仿真或训练。

|类别|删除 GiB|
|---|---:|
|model|7.942705|
|physical_ledger|1.600886|
|legacy|7.646689|

阶段性成果及附加保护实验：EXP019, EXP023, EXP028, EXP029, EXP037, EXP041, EXP043, EXP055, EXP056, EXP060, EXP061, EXP062, EXP063, EXP064, EXP065, EXP066, EXP067, EXP068, EXP069, EXP070, EXP071, EXP072, EXP073, EXP074, EXP075, EXP076, EXP077, EXP078, EXP079, EXP080, EXP081, EXP082, EXP084, EXP085, EXP086, EXP087, EXP088, EXP089, EXP090, EXP091。
EXP091仍是清理前的权限错误中断状态，本次未恢复或修改实验。comparison、deepseek_workspace、源码及原研究报告未删除。

## 保留与恢复边界
legacy保留evidence、checks、根目录SHA清单及四份现有绘图脚本依赖的训练日志，原路径不变。
非阶段性模型只清理具有完整config、seed、tracked_dirty=False源码历史且Git对象存在的组；必要上游父模型和保护实验显式引用的模型跳过。早期dirty标志含义不明、缺少恢复元数据等文件保留，不据此认定实验无效。
完整账本删前保留全部非详细数组字段；逐GS原Reward、E2E、P99、失败计数、成本及身份不平滑、不删负峰；每个删除时延数组保留数量、和、极值、P95/P99及哈希。所有保留字段均从写盘文件重新核对。不能平均cohort P99作为全世界P99。
紧凑记录不是完整事件快照。已删除权重/请求细节需要按原版本和预算重新训练/仿真；不承诺即时、逐字节复原，不把报告或哈希称作权重备份。

## 文件
- deletion_plan.json：逐文件路径、大小、SHA256、类别、保留compact引用。
- deletion_receipt.json：实际删除及失败清单。
- model_recovery.json：配置、seed、来源版本、上游依赖及跳过原因。
- compact/ 与 compact_verification.json：原始指标紧凑数据与完整性核验。
- protected_inventory.json / completion.json：保护范围与完成核验。
- runs/archive/PATH_INDEX.csv：保留旧映射并追加本次删除回执位置。

操作脚本只由已封存计划删除文件，PowerShell逐项检查绝对路径、保护名单、大小和SHA256；不递归删除整个runs目录。
删除失败数量：0。计划跳过项：86，具体原因见计划。

## 补充核验与备份
另核验 15 份成熟/当前关键模型的SHA256，全部一致。Legacy现保留 115.511 MiB。
实际删除时间：2026-11-29T13:19:07.2948518+08:00 至 2026-11-29T13:20:00.6425883+08:00（北京时间）；此前完成数据依赖、配置及哈希核验。
本次小于最初20–28GiB估算，原因是保留了不能充分证明可恢复的早期模型、当前依赖及必要完整日志；未为达到估算扩大删除范围。
模型来源涵盖20个历史源码提交，均存在于本地Git，并由记录的origin分支/标签包含；见source_recovery_refs.json。
Git备份包含原始标量曲线preserved_curves.jsonl、逐文件清单、删除回执、恢复配置和完整性证据；本地compact/保留更多摘要。
文件大小为逻辑大小汇总，并非磁盘簇释放量；提交Git备份后.git体积可能略增。
复核命令（更新回执，不再删除）：python scripts/storage_cleanup_20261129.py verify。
清理实现与证据提交：`00749f4e113c0583a484ec91b6140dddf513bc83`；分支：`maintenance/storage-cleanup-20261129`。最终报告在其后归档。
