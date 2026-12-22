# REBUILD146　Agent-D 从零联合训练与远端 Windows 验收交付

**当前状态为程序和交付包已完成，尚未开始正式训练。由项目负责人在远端 Windows 启动。** 本地只做工程测试，未推进真实仿真，未使用仿真结果更新策略。没有本轮性能结论。

## 启动前

- 分支 `rebuild/REBUILD146`。可运行提交 `aefe3b7ae38c00cf94a95142fd37d72f39edac4b`，后续交接提交只记录交付信息。运行时 manifest.json 自动记录实际 SHA、源码与输入摘要。
- [本地 Windows 交付包](../../runs/results/REBUILD146/REBUILD146-Windows-aefe3b7ae3.zip)，2,871,100 字节，SHA-256 为 `e281e508f012b082012ba2b4fdc2e804bbb171496a1655f89461a84489dea73f`。该包在原工作区，不随 Git 上传。它含增量源码、引擎、对照参数、启动脚本及操作说明。只下载 GitHub 源码缺少两个运行输入。
- [服务器操作、预算和实验协议](PROTOCOL.md) · [启动脚本](Remote146.ps1) · [冻结配置](../../configs/rebuild146.json) · [打包源码](../../tests/pack_rebuild146.py)。默认服务器已有 `E:\HQS\edge_full_joint` 仓库和 REBUILD68 的 `96560e20bd3b8731b9d4582dd18f23ec0add4dc6`。脚本将切换已存在的工作区，先保留本地改动并确认没有其他训练使用该目录。没有此基线时见协议中的 GitHub 同步办法。

把包传至服务器 `E:\HQS`，按以下命令在 PowerShell 验证并准备。已有解压目录时不要覆盖，核对版本后复用。

~~~powershell
$zip = 'E:\HQS\REBUILD146-Windows-aefe3b7ae3.zip'
if ((Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash -ne 'e281e508f012b082012ba2b4fdc2e804bbb171496a1655f89461a84489dea73f') { throw 'ZIP mismatch' }
Expand-Archive -LiteralPath $zip -DestinationPath 'E:\HQS\REBUILD146'
Set-Location -LiteralPath 'E:\HQS\REBUILD146'
.\Remote146.ps1 Prepare
~~~

看到 `Preflight OK` 和 `run: false` 后，仅在远端启动一次。

~~~powershell
.\Remote146.ps1 Start
~~~

进入相同的解压目录，`.\Remote146.ps1 Status` 查询 PID、次数、批次和剩余时间。若中断，确认原进程已退出后按协议用 `.\Remote146.ps1 Resume`。完成后用 `.\Remote146.ps1 Export` 生成带 CRC 检查和 SHA-256 的回传 ZIP。保存打印出的路径和 SHA。后台启动不代表运行成功，务必核查状态和 .err。不要注销 Windows 用户。

## 本轮需要回答的问题

1. 两组随机初始化能否独立学会持续承载和改善时延。cold1、cold2 使用不同随机权重，没有预训练图、教师轨迹或专家布局。transfer 只作同结构对照。它加载 133 的 12401 A 生成参数、139 的 12401 flow 评分与图参数、145 的 12401 expanded 输出参数，不加载优化器。七个起图参数、历史输入、GATv2 注意力与流量共享预测、数量位置评分全部参与策略梯度。
2. 两组从零策略在相同开发场景上的失败率、时延与探索是否逐步改善。每次部署选择一张合法矩阵，外部每两小时调用。保持原有调度、物理规则与默认奖励不变。三期轨迹内保留请求和资源竞争，风险立即停止。每个场景四条轨迹作比较，限制单个场景的优势幅度以减轻少数极慢轨迹影响。此处理调整梯度相对权重，需结合原始结果判读。没有用测试结果挑模型。
3. 末轮能否在两周真实结清后通过 [79 的标准](../REBUILD79/AI_RESEARCH_REVIEW.md)。每个模型独立判断，八个场景全部自然结清且无风险，按请求合并平均端到端时延低于一秒。八对都完整时还要求总改善至少 5%，至少六条更快，恶化超过 10% 的至多一条。若初始模型停算导致配对不齐，分别报告终版承载与缺失配对，不能宣告全部通过。历史八种子用于回归验收，不能据此推断新场景的全部泛化能力。

## 运行边界和证据

12 小时上限包括停机和恢复。至多 24000 次推进、288 次更新尝试、16 路、8 GB。三组每批四个场景各四次独立采样，连续三期。第 0 批开发与首两批训练用于估时，确定训练批数，最多每组 96 批。为完整验收预留时间。明显降速时只按剩余机时在共同批次边界缩短。机时上限无法保证两周验收必然完成。

本地 113 项测试通过，含合成观测下的梯度、概率复算、初始参数隔离、保存与恢复、单图推理、模拟环境风险停止和结清、联合流程中断恢复、回传包校验。覆盖了一次测速计划 JSON 序列化问题的修正。本地已核验交付包及唯一 Git 前置提交，脚本 Prepare 在已对齐版本通过，Status 确认无运行记录。未实际切换服务器、未启动后台训练、未测远端 CPU 速度。预检只读取引擎目录与路由。当前运行使用 CPU，没有启用 GPU。

[智能体](../../agents/deployment/integrated.py) · [训练和验收](../../training/integrated_run.py) · [原主入口](../../training/deployment.py) · [工程测试](../../tests/test_rebuild146.py) · [本地工程测试日志](../../runs/results/REBUILD146/unit.log) · [本地交付清单](../../runs/results/REBUILD146/release-aefe3b7ae3/release.json)

正式数据只写入服务器 `runs/results/REBUILD146/`。回传后依次读 manifest.json、curves.csv、assessment.json 和 train、dev、eval 逐条记录。区分预定上限、实际尝试和有效更新。回传前不能把本地工程测试写成实验结果。
