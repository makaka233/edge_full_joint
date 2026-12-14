# D09_BACKUP01　实训现场备份与恢复验证

[备份提交 bf0577be83b755fb521ed74a5a7a330250df80cd](https://github.com/makaka233/edge_full_joint/commit/bf0577be83b755fb521ed74a5a7a330250df80cd) 以 D11 的 f57bdec6 为父提交，保留 D09、D10、D11 的历史。D09 实训登记提交为 b68546fd9320d41e24a0075209fda5df8a2a6e96。旧标签 D09-research-start 指向 bc912c3f，缺少与当时运行一致的 5 个文件版本以及 16 份现场。恢复实训应使用此备份分支。

[备份清单](../../runs/results/D09_BACKUP01/inventory.json) · [从 Git 对象恢复的结果](../../runs/results/D09_BACKUP01/restore.json) · [D09 实训记录](../D09/AI_RESEARCH_REVIEW.md) · [D11 只读核验](../D11/AI_RESEARCH_REVIEW.md)

备份分支保存了实训工作区中的 D05 相关源码、入口、测试与配置，原始 16 份仿真快照、D09 日志、Windows 原生库与构建凭据。排除了个人目录、编辑器配置、调试符号、缓存及编译器。旧压缩包只在本机。没有覆盖默认分支或原标签。该分支保存了当时的工作文件，不表示 D05 已经通过验证。

从备份提交直接取出并校验 147 个清单文件，41 个运行来源哈希全部一致，恢复的运行库可加载，5 个部署网络初始化与存档匹配，68 个动作矩阵核验一致。16 份现场逐份载入，时钟、接纳量、在途数和矩阵均与原记录一致。没有运行新训练。16 份是停算时的仿真快照。D09 从未更新参数，因此没有训练后模型可恢复。未验证从任意停算时刻精确续训。

在此分支根目录，使用与原运行匹配的可信 Windows 环境只读复核原来的 5 份训练快照。D11 的核验脚本从仓库读取 D09 原始库。

```powershell
$env:FAST_NATIVE_BUILD_DIR = "$PWD/runs/results/D08_IMPL01/build02"
python -B -m research.D11.verify_cohorts
```
