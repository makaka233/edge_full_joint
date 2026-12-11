# 核心结构精简与六阶段工程验收

本轮完成当前7200秒原生候选的结构重构：活动代码进入根工程核心包，保留单一命令入口，配置及二进制身份可核验，Windows构建、原回归、迁移配对及同版本恢复均有实际证据。**可以进入下一阶段的物理一致性验收；不能据此宣布正式物理验收完成或启动长期正式训练。**

## 版本与保护

| 身份 | 内容 |
|---|---|
| 轮次 | `PROJECT_CORE_CONSOLIDATION_20261212` |
| 分支 | `research/project-core-consolidation-20261212` |
| 迁移前完整恢复点 | `dfc62bfc9aa5112c3a460d3a1faef49582043aed`，已核对远端同SHA |
| 移动前协议与旧归档索引备份 | `7d9c5169239caa21d15615150a871e59ece5e637`，已推送并核对远端 |
| 实现提交 | `856f3013e9d2edf3e7736c6263c464a0f4bc23c5`，已核对远端同SHA；见[发布回执](PUBLICATION.json) |
| 原生候选初始档案 | `2a3575739256f94d1557ee74a075f6ef830e84bd` |
| 原Python参考 | `733dbbc77d8e392e33808456efd1ed0297ab64df` |
| EXP116历史正式基准 | `5dabc081f7ed7a7a67bce2bf984e6b87430451fc`，身份未被替代 |

在同一源码检出中操作，没有建立第二套活动工程。开始前记录1474个已有改动或未跟踪文件的SHA256、417个已有模型/测试状态文件的大小和修改时间，以及88个候选文件的Git状态与SHA256。最终[保护复核](../../runs/results/PROJECT_CORE_CONSOLIDATION_20261212/preservation_final.json)通过：1474个文件内容未变，417个状态文件元数据未变。417项包含工程测试状态，不是417个正式模型；该项是元数据保护检查，不宣称逐个核验历史模型内容。

原有48个已跟踪历史日志/结果改动留原位，未混入本轮提交；大量本机独有研究文档也未移动或提交。旧模型、负峰、失败日志及实验记录未覆盖。没有安装软件、修改系统PATH、运行破坏性Git命令或强推。

已有归档索引的原633行先独立备份并发布，再追加72条本轮映射。旧字节前缀保持不变，72个新目标均存在。证据见[索引变更](../../runs/results/PROJECT_CORE_CONSOLIDATION_20261212/archive_index_extension.json)及[现有索引](../../runs/archive/PATH_INDEX.csv)。未借本轮追加重新认证旧633行的全部来源。

## 六项工程验收

| 阶段 | 状态 | 已完成内容与边界 |
|---|---|---|
| 1 固定身份与保护材料 | 通过 | 起点、远端恢复点、已有改动、模型位置、原索引及移动前引用均有记录；旧材料留原位 |
| 2 统一入口和说明 | 通过 | 根README只指向当前候选和 `python -m scripts.native_7200s`；提供状态、构建、检查、运行、恢复、评价与配置导出；历史通过索引访问 |
| 3 收拢活动代码 | 通过 | D/S进入既有包，T/编排/物理接口进入 `edge_joint/native7200`；公共运行代码不导入研究编号目录；旧路径只留薄转发或历史说明 |
| 4 配置与数据规范 | 通过 | 唯一活动配置目录、28文件权威注册表；Python/C++实际数值严格交叉核验；实际DLL/EXE及依赖身份检查；每种子写运行身份和指标单位 |
| 5 Windows兼容验证 | 通过本轮工程范围 | 实际构建、200项相关测试、4训练物理GS配对、1固定D/S评价GS通过；完整P9/正式负载验收未完成 |
| 6 归档与维护约束 | 通过 | 回归输入归入fixtures，移动表和兼容入口可追溯；维护规则规定一套源码、一个入口及固定交付位置；保留历史报告 |

完成的是上述六项工程验收，不是清空所有历史文件或重写C++物理内核。

## 代码变更及保持项

| 位置 | 改动原因 |
|---|---|
| `edge_d/native7200.py` | 收拢原D网络、Gaussian/评分解码和合法性逻辑 |
| `edge_s/native7200.py` | 收拢原S网络、Replay、目标网络及逐GS更新 |
| `edge_joint/native7200/timing.py` | 原T网络、DecisionCredit、DSample及StrictP8编排 |
| 同包 `run_formal`、`restartable_train`、`evaluate_formal` | 改为包导入和根目录运行；移除对历史入口的路径注入；仅新增运行身份写入，保留执行顺序 |
| 同包 `formal_*`、`deployment_resources` | 需求、观测、成本模块进入公共包，定位唯一配置目录 |
| 同包 `training_checkpoint`、`training_records`、`runtime_identity` | 原状态恢复和账本逻辑；登记完整活动源码/配置身份，记录单位与执行来源 |
| 同包 `native/`、`build_native`、`native_bridge` | 移动唯一活动C++源码；统一构建目录与加载前核验；保留原算法 |
| `configs/native7200/` | 三份原JSON输入字节不变；新增注册表和明确来源关系 |
| `tests/native7200/`、`tests/fixtures/native7200/` | 迁移20个原测试模块、11个原参考输入；增加结构与身份边界检查 |
| `edge_joint/native7200/validation/` | 收拢独立诊断，公共运行不依赖测试；历史格式比较器明确隔离 |
| 历史source目录 | 31个Python薄入口/导出及必要Shell兼容说明；不再保留第二份活动算法 |

三份C++文件、三份输入JSON及部署费用模块保持字节不变。D/S/T的11个核心类/函数按AST核对，需求、费用、训练记录等29个定义也核对原语义；路径和导入变化单独登记。原20个测试模块的83个测试函数和283处assert保留，未通过删测试或跳过来获得通过。

迁移表、AST核对和原测试契约分别见[核心移动](../../runs/results/PROJECT_CORE_CONSOLIDATION_20261212/core_moves.json)、[测试移动](../../runs/results/PROJECT_CORE_CONSOLIDATION_20261212/test_validation_moves.json)、[Agent AST](../../runs/results/PROJECT_CORE_CONSOLIDATION_20261212/agent_ast_parity.json)、[核心AST](../../runs/results/PROJECT_CORE_CONSOLIDATION_20261212/core_algorithm_ast_review.json)、[原测试契约](../../runs/results/PROJECT_CORE_CONSOLIDATION_20261212/test_migration_contracts.json)。

## 配置与身份

权威登记为 `configs/native7200/contract.json`，SHA256：

`fd7168de22da77eb66d99cf8baa5d6fe89bbba48056393be785c82a0c2b26bb0`

本轮采用严格校验而非重生成C++常量，避免目录迁移改变数值。28个活动文件涵盖输入、参数消费者、代理、物理源、构建、恢复和包初始化。注册表不能在启动时自动重算；有差异直接拒绝。已存在的OUTPUT表3项表示差异逐项登记，不能推广成任意浮点宽容。最后一次封存只修正配置导出中的来源路径说明，见 `contract_reseal_metadata_path_fix.json`。

实际生效配置可从[最终导出](../../runs/results/PROJECT_CORE_CONSOLIDATION_20261212/effective_config_final.json)核查：当前候选每GS为7200物理秒，原请求截止1.5秒、终末尾窗1.50001秒，超时惩罚按原11.5秒；AP上行、资源表、费用分母、需求规则均沿用候选。不能用EXP115的24秒代表窗口口径解释本候选。

原Reward仍为 `-(10 * mean_penalized_seconds + holding_cost + switch_cost)`。CSV的惩罚E2E为毫秒，运行身份另记录费用与计数单位。`timed_out`表示原截止截尾，不是静默丢包。Windows的RSS字段仍为-1表示不可用，不伪造内存数据。

每次训练运行记录28个源文件、注册表和DLL的SHA，以及构建manifest的SHA；初始HEAD为 `7d9c5169` 加当时工作区文件哈希。评价JSON自身没有独立的运行身份文件，本轮通过评价命令日志、模型哈希及整体证据关联。发布后[运行身份关联](../../runs/results/PROJECT_CORE_CONSOLIDATION_20261212/RUN_IDENTITY.json)核对了29项源码/注册表的Git对象内容，全部与实际执行哈希吻合。原运行时HEAD保留，没有改写成“已在后来的提交运行”。

## 实际验证结果

### Windows构建与回归

沿用现有 Python 3.11.7、NumPy 2.4.6、Torch 2.11.0+cpu、SciPy 1.17.1、便携Zig0.13.0。构建耗时约64.75秒，输出在 `runs/results/PROJECT_CORE_CONSOLIDATION_20261212/build_001/`，成功完成DLL、EXE及零到达守恒检查。

| 产物 | SHA256 |
|---|---|
| `fast_exact.dll` | `33fee40f8648bfc76f9787f108202da881bc366dfbb493952684eebccb6f1c5b` |
| `native_exact.exe` | `b66ac32f40b091faa6c453477bdca5d11fd9d5c90b316dc607c80eaba256cf94` |

完整相关回归实际196项通过（52.96秒），之后新增4项迁移边界检查通过（1.09秒），共200项。状态页报告链接调整后36项入口测试重复通过，不再次累加测试数量。日志见 `tests_001.log/xml`、`migration_boundary_tests.log`、`entry_final_tests.log`。

原物理回归预算已预登记：12个参数化物理测试，27个Runner/CLI分支，配对重复共13445条外部输入行，最大绝对时钟约7202.000001秒；包含在途状态、跨周期及守恒检查。它们不是13445个独立训练样本，也不是零物理开销。详情见[物理测试清单](../../runs/results/PROJECT_CORE_CONSOLIDATION_20261212/physical_test_inventory.json)。

### 迁移和恢复配对

新增实际训练物理预算为4GS：seed13连续2GS，与每GS退出恢复2GS。两者均为原source-thinning、流量0.001、300秒内核调用分块，原末尾结算不变。每条319个请求，两条共638次请求执行。

| 到达期GS（从0计） | 实际动作 | 请求 | Reward | 惩罚E2E(ms) | 副本 | 截尾 |
|---|---|---:|---:|---:|---:|---:|
| 0 | BOOTSTRAP | 181 | -3.2028164245657575 | 311.54202453266583 | 393 | 0 |
| 1 | REDEPLOY | 138 | -3.286775099645429 | 318.2350890464925 | 404 | 0 |

每条S更新2次，D/T均0次；最终物理时间14401.50001秒。此预算不能证明D/T物理学习。此次学习检查点GS边界队列为空；物理回归中的在途恢复不能替代积压学习检查点的独立验收。

- 同版本连续/恢复：原始CSV、工程CSV、布局和物理检查点逐字节相同；22个状态顶层键、5个网络、3个优化器、Replay、6组随机状态及优化器绑定逐值一致。
- 与迁移前 `CORE_STRUCTURE_SIMPLIFY_20261212/continuous`：只读映射11个已知旧类名后，通过上述对应检查。映射不会注入全局模块，不参与训练恢复。
- 独立保存的PyTorch ZIP可能具有不同字节，比较实际内容；非物理耗时和RSS作为运行环境字段说明，不冒充策略差异。原始账本不做平滑或删除。

证据见[同版本恢复](../../runs/results/PROJECT_CORE_CONSOLIDATION_20261212/resume_comparison.json)、[迁移前后比较](../../runs/results/PROJECT_CORE_CONSOLIDATION_20261212/migration_comparison.json)、[原始CSV](../../runs/results/PROJECT_CORE_CONSOLIDATION_20261212/continuous/seed13_raw.csv)。没有另行导出完整逐请求指纹账本，不把本次状态/输出配对扩大解释为正式逐请求全时域验收。

### 冻结评价与旧状态保护

额外实际执行1个固定D/S单GS冻结评价：独立需求seed911、流量0.001，163请求全部完成、零截尾，惩罚E2E283.31784216504985ms，Reward -2.9231978173661153，持有费0.09001939571561639，404副本。原入口不评价长期自主T，不能以这一结果宣称性能优越。[评价原记录](../../runs/results/PROJECT_CORE_CONSOLIDATION_20261212/evaluation.json)。

使用真实旧检查点执行零GS拒载检查，原seed/周期/模式完全一致时，在反序列化之前报 `Code/physical input changed since checkpoint`。旧文件哈希前后相同，见 `old_checkpoint_rejection_002.json`。迁移前完整状态仍须其创建版本恢复，不能通过编辑manifest强行续训。

## 失败和未覆盖范围

- 首次Agent单测在协同迁移尚未完成时缺少目标模块，保留 `agent_migration_tests.log`；完成迁移后原项通过，未删除测试。
- 首次收集未指定有效构建目录，6个模块因DLL不存在报错，保留 `test_collection_001.log`；显式选择成功构建后完整通过。
- 旧检查点首次手工拒载调用误填生命周期模式，保留 `_001.json`；随后从旧manifest读原模式再执行，`_002.json`证明源码身份保护实际触发。
- Zig工具链产生已有libunwind导出属性警告；完整 `build.log` 保留，构建退出码0。没有屏蔽失败以报告通过。
- 本轮不复算EXP116历史全套测试，因此此前SHA256快照失败的历史事实仍保留，不以本轮200项覆盖或消除。
- MSVC/GCC/Clang、Linux BLAS构建、中文原生文件路径、跨平台/编译器恢复均未实测；没有正式20req/s长期负载、168/336GS完整验收或七类P9全事件配对的新结论。
- 物理候选状态继续为 `UNVERIFIED_BACKUP_BLOCKED`。正式资源预检须运行时重新执行，不沿用旧内存快照。

## 复现入口与产物

所有命令从根目录执行，使用现有Python。完整命令分别保存于 `build_command.json`、`full_test_command.json`、`physical_commands.json`；[Windows说明](../../docs/WINDOWS.md)提供新目录复验命令。简要入口：

```powershell
python -B -m scripts.native_7200s status
python -B -m scripts.native_7200s --build-dir runs/results/PROJECT_CORE_CONSOLIDATION_20261212/build_001 audit-config
python -B -m scripts.native_7200s --build-dir runs/results/PROJECT_CORE_CONSOLIDATION_20261212/build_001 check tests/test_native_entry.py tests/test_native_platform.py
python -B research/PROJECT_CORE_CONSOLIDATION_20261212/verify_preservation.py
```

`check`含物理回归，其他以上命令零GS。保护脚本要求原本机材料存在；新克隆不能复现本机独有资料的保护审计。

本轮工程模型与完整训练状态位于 `runs/results/PROJECT_CORE_CONSOLIDATION_20261212/{continuous,resumed}/`，两个GS检查点分别包含 `learner.pt`、`physical.bin`、`manifest.json`。16个本轮二进制/模型/布局产物的路径、大小、SHA见[本地产物清单](../../runs/results/PROJECT_CORE_CONSOLIDATION_20261212/local_artifact_manifest.json)。这些是本机可用的工程验证状态，不是成熟正式模型，未推送大型文件。新克隆需准备编译器和依赖，按新输出目录重建；不得声称Git源码包含历史权重。

## 下一阶段

结构重构已经具备交接条件。下一阶段先在此唯一源码上完成尚缺的物理一致性配对，明确注册请求、事件类别、流量和预算；补齐正式负载、长时域以及积压学习状态恢复证据后，再决定环境重构和训练。原需求、Reward、资源分配、D/S/T学习逻辑及历史记录继续保留。

不需要继续为目录整理引入新工程体系。本轮没有新的算法收益证据，也没有自动授权正式长训。
