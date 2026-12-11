# 历史来源与兼容入口

活动实现已迁入核心包。本目录保留原始报告、来源元数据和薄兼容入口，不再维护第二套算法。

从项目根目录运行：

```powershell
python -B -m scripts.native_7200s --help
python -B -m scripts.native_7200s status
python -B -m scripts.native_7200s audit-config
```

当前说明见[根README](../../../README.md)、[架构](../../../docs/CURRENT_ARCHITECTURE.md)和[Windows说明](../../../docs/WINDOWS.md)。

- D在 `edge_d/native7200.py`，S在 `edge_s/native7200.py`，联合训练/T/原生接口在 `edge_joint/native7200/`。
- 配置在 `configs/native7200/`；测试及固定参考在 `tests/native7200/`、`tests/fixtures/native7200/`。
- Python兼容文件只转发规范模块；训练CLI委托根入口并保留输出保护。
- 旧正式验收自动预算入口已明确停用，避免根据旧默认值启动长任务。
- 历史模型、日志和结果留原位。完整物理验收仍为 `UNVERIFIED_BACKUP_BLOCKED`。

## 历史恢复

迁移前实现和原README已在以下提交发布：

`dfc62bfc9aa5112c3a460d3a1faef49582043aed`

只读查看：

```powershell
git show dfc62bfc9aa5112c3a460d3a1faef49582043aed:research/NATIVE_7200S_BACKUP_20261211/source/README.md
```

旧完整检查点仍须原创建提交与二进制，不能修改manifest交给新代码恢复。这里的历史报告、`MANIFEST_SHA256.json`、`PROVENANCE.json` 描述原归档，不认证迁移后的活动源码。映射见既有 `runs/archive/PATH_INDEX.csv` 和本轮交接，历史结论未回写。
