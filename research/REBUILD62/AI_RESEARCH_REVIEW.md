# REBUILD62　Agent-D 远端首次完整学习验收

2026-12-19 · [代码与引擎 03e0a8c0e4bf88f779b2b079ea78800612190cd9](https://github.com/makaka233/edge_full_joint/commit/03e0a8c0e4bf88f779b2b079ea78800612190cd9) · [复现协议](PROTOCOL.md) · [研究清单](../../toodo.md)

**当前结论仅限工程准备。** 负责人将在 Windows 服务器启动。本机真实计分期、训练更新、冻结评估均为零。服务器实际运行的 Git HEAD、引擎和配置哈希随 [manifest.json](../../runs/results/REBUILD62/first/manifest.json) 写入分析包。发布时的文档提交会使 HEAD 与上面的代码提交不同。

## 研究问题

在开放到达、固定 S、[虚拟时间资源分配](../REBUILD60/AI_RESEARCH_REVIEW.md) 和 [REBUILD61 有线带宽](../REBUILD61/AI_RESEARCH_REVIEW.md) 下，[Agent-D](../REBUILD58/AI_RESEARCH_REVIEW.md) 能否学会避免严重积压，并进一步降低全网平均请求完成时延？REBUILD58 已停止的四次更新不接续。算法、网络、奖励、种子、风险条件和[首次验收标准](../REBUILD57/PROTOCOL.md)保持原样。

## 工程与证据

- [原入口](../../training/deployment.py) 调用[共用验收程序](../../training/rebuild58.py)。新目录独立，随分支提供 [Windows x64 DLL](../../tests/fixtures/rebuild62/engine.dll)，启动前核对原配置与引擎哈希、版本和全部有线带宽。恢复保留最初截止时间。训练断点附带同次更新统计，支持断电后补齐刚提交的 JSON。
- [新测试](../../tests/test_rebuild62.py) 9 项通过。包括原动作与反馈测试、错误引擎拒绝、零计分期引擎保存恢复、统计补写、锁、预算和合成分析包。[原测试](../../tests/test_rebuild58.py) 5 项通过，两组有 5 项共用逻辑。本机 Python 3.11.7、PyTorch 2.11.0+cpu、NumPy 2.4.6。证据仅在本机 [版本](../../runs/results/REBUILD62/source_commit.txt)、[预检](../../runs/results/REBUILD62/preflight.txt)、[新测试](../../runs/results/REBUILD62/offline62.log)、[回归](../../runs/results/REBUILD62/offline58.log)。
- 真实首批的引擎续接、梯度与重放留给服务器验证。前两批通过也只表示训练链路运转。评估训练效果需回传[精简分析包](../../runs/results/REBUILD62/REBUILD62-analysis.zip)。仓库不含运行产物。

## 读数顺序

1. 核对完成状态、正式更新数、三版冻结覆盖、风险原因与提前停算期。训练遇失败仅重置该路，冻结评估遇失败保留该路终态。未结清轨迹没有完整时延。
2. 版本 168 的 8 路均结清且无风险才算承载。按总完成时延除以计分请求总数检查合并时延是否低于 1 秒。单列逐路时延与亚秒条数。
3. 0 和 168 有完整 8 对时，检查合并时延下降至少 5%、至少 6 路更快、恶化超过 10% 至多 1 路。84 和 168 都完整且无风险时，独立应用同一门槛。配对缺失则相应总体改善不可判定。
4. 训练奖励为每期计分在途面积增量除以 880200 再取负，停算可能截短观测。结合风险、承载、梯度、覆盖、副本和位置频数解读。单条线不支持多种子收敛或选址因果结论。
