# REBUILD48 · 工程复核与后续操作

## 本轮边界

工程阶段完成后，负责人确认进入真实训练与首次学习验收。使用 REBUILD47 的 Windows x64 引擎、目录、资源、拓扑、外生随机过程、固定调度和分配器。新代码由原入口分派，结果目录和参数结构独立。没有恢复已取消的固定布局、保持首张或方向审计。

## 工程检查

在项目根目录使用同一份工作树。若缺少本地引擎，按 [REBUILD47 复现条件](../REBUILD47/PROTOCOL.md) 取得原构建。只将哈希相同的 DLL 放到新目录。旧模型、旧配置和旧仿真断点不用于恢复新训练。

```powershell
$res = "runs/results/REBUILD48"
New-Item -ItemType Directory -Force -Path $res
if (-not (Test-Path "$res/engine.dll")) {
    Copy-Item -LiteralPath "runs/results/REBUILD47/engine.dll" -Destination "$res/engine.dll"
}
python -B -m training.deployment rebuild48 check
python -B -m training.deployment rebuild48 status
python -B -m unittest discover -s tests -p "test_rebuild48.py" -v
```

check 核验引擎 SHA256、容量版本、配置、工作树、随机流和参数隔离，不推进环境。status 读取最近一次状态文件，不能独立证明进程存活。新增测试使用初始资源帧、合成增量、模拟结清和临时存档，结果不作为性能证据。旧版回归分别使用 test_rebuild47.py、test_rebuild41.py 和 test_rebuild39.py，依赖本机对应版本的引擎或项目已有夹具。

## 真实验证流程

初始运行版本为 [fc1403d1b05e98aa3d151537f5d18c79a8181aea](https://github.com/makaka233/edge_full_joint/commit/fc1403d1b05e98aa3d151537f5d18c79a8181aea)。按顺序使用 `python -B -u -m training.deployment rebuild48 pilot` 和 `python -B -u -m training.deployment rebuild48 launch`。二者已执行，勿重复启动。中断后先核查进程、日志及最后一次提交的状态。

### 第 157 次更新的恢复尝试（已按要求停止）

原运行在第 628 期采集完成后、更新 157 提交前停止。经负责人同意，从[修正提交 e38ece6fc78840639e3775c3b2fc32950afd877d](https://github.com/makaka233/edge_full_joint/commit/e38ece6fc78840639e3775c3b2fc32950afd877d)使用 `python -B -u -m training.deployment rebuild48 resume` 尝试恢复，第 625～628 期的动作已离线复核。负责人在恢复过程中决定停止本机训练，断点和模型已清理，本机不可续训。

仅 REBUILD48 训练重放对未选分支超过绝对误差阈值的行调用原单前缀读出。重算时不跟踪梯度，按原合法掩码复核整行。已选动作超差、掩码不符、复核失败或整条路径超差仍停止。对数概率阈值维持每分支 2×10⁻⁶、整路径 2×10⁻⁵。损失和梯度继续使用原批量前向结果。

原元数据和校验摘要保存在本机 [before-replay-fix-156](../../runs/results/REBUILD48/before-replay-fix-156/) 与 [resume-version.json](../../runs/results/REBUILD48/resume-version.json)。活动版本字段指向修正提交，pilot.json 另存 collected_commit 标记实际试运行版本。核对训练、模型、仿真与配置目录的版本差异仅涉及两个重放相关文件，工作树与提交一致。重新保存断点时核对了参数、优化器、资格迹、参考和随机状态。恢复日志为 [resume.log](../../runs/results/REBUILD48/resume.log) 和 [resume.err](../../runs/results/REBUILD48/resume.err)，原日志未覆盖。

| 原入口的子命令 | 行为 |
| --- | --- |
| `rebuild48 pilot` | 首 4 期更新后重新加载，再到第 8 期完成第二次更新。核验参考、梯度、路径重放、权重改变量和资格迹后停止。试运行中断沿用同一子命令恢复 |
| `rebuild48 launch` | 仅从已验收第 8 期启动一次，沿用同一训练线。训练结束后检查各段账目并评估三个冻结版本 |
| `rebuild48 resume` | 已启动后恢复训练或评估，核对版本、配置、轨迹与断点是否匹配。不会从头再抽取另一条训练线 |

采用[配置](../../configs/rebuild48.json)中的四组，每组八路独立环境，每路 168 个两小时计分期，每四期同步更新一次。合计 168 次更新，首两次包括在内。冻结版本为 0、84、168，各自运行同一组八条两周留出轨迹。总计 9408 个单环境计分期，至多 56 个自然尾段。引擎每次只执行一张矩阵。任何模拟中断均以最近成功写入的 checkpoint.pt 为准。不要删除或混用动作档案、物理快照、策略和优化器。

主筛查延续终点相对初始的合并时延改善至少 5%、8 路至少 6 路改善、恶化超过 10% 至多 1 路。另列中点与终点变化。若本机有 REBUILD47 的 frozen-168.json，仅在八路的环境种子、策略种子与外生序列摘要完全匹配时比较。记录缺失则不报跨版结论，摘要错位则停止该比较并报错。不得补跑旧实验或挑选版本。

## 证据与解释

- run.json 记录源码版本、软件环境、配置、引擎和种子检查。pilot.json 记录两次更新和本次调用耗时。status.json 含进度、峰值内存或失败原因。恢复后的调用时间单独计算。
- train-r1/update-*.json 含参考、段内信号、价值、优势、各部分梯度、两条迹的范数、重放误差、裁剪、权重变化与耗时。两项方差是本段八路读出头梯度在扣除基线前后的样本方差之和，均不含跨段项，不能当成完整梯度的方差证明。
- 路径 KL 在采集路径上比较更新前后条件分布，分为继续或结束项和按原继续概率加权的阶段项。归一化熵与相对均匀分布的总变差只统计至少两种合法阶段的行。每列首次进入时，对共同合法的阶段对比较跨节点及同段相邻时刻对数优势的均方根。顺序与前缀同时变化，不能据此单独识别选址对时延的因果贡献。
- 训练组与冻结报告均记录结清后的平均时延及其负值。训练组包含不同版本，学习判断使用配对冻结结果。另报服务分解、请求数、吞吐、峰值、每阶段副本、RAM 与 SSD 使用率。REBUILD48-analysis.zip 只包括运行元数据、逐次更新和汇总 JSON，模型、快照及逐期动作留在本机。
