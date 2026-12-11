# PROJECT_SIMPLIFY_20261212：身份、文档与统一入口交接

## 结论

完成精简方案首轮阶段 1–2：保护本地材料、明确当前候选身份、修正根目录入口说明、集中架构与历史索引、提供一个可检查的命令入口。
**没有完成核心模块迁移、Windows 运行验收或仿真环境重构。** 当前候选仍为 `UNVERIFIED_BACKUP_BLOCKED`，没有新学习效果或收敛结论。

分支：`research/project-simplify-20261212`。
起点：`2a3575739256f94d1557ee74a075f6ef830e84bd`。
实际代码提交与发布回执见同目录 `PUBLICATION.json`（发布时记录），后续回执提交不改变候选物理实现。

## 本地保护与范围

- 在原主工作区建立独立分支，没有创建第二套源码目录。
- `git ls-remote` 已核验远端 `research/native-7200s-rebuild-backup-20261211` 指向起点 SHA。
- 开始时 Git 跟踪 2,314 个文件，其中 `runs/` 1,808 个；本轮不以删文件数量作为成果。
- 1,329 个已有改动或未跟踪文件记录了逐文件 SHA256。结束时只有本轮明确重做的 `scripts/native_7200s.py` 发生变化，其余不变、无缺失。
- 344 个现存模型记录路径、大小、mtime；结束时这些元数据均不变。**这是元数据保护检查，不冒称完整模型内容哈希核验。**
- 此前未完成的 Windows 适配补丁逐字节不变，仍保留为未提交工作；48 个历史日志/结果改动未纳入整理提交。
- 根 README 和原入口留有原文备份；旧 README 也可从起点 Git 提交读取。
- 原 ZIP 的 SHA256 仍为 `824753587c6e996832cc4a338a361c9e3dc13b482efa650c3641dc37a338c10d`。
- 本轮没有移动历史文件，因此既有 `runs/archive/PATH_INDEX.csv` 未改，没有增加虚假的归档记录。

完整保护清单位于本机 `runs/results/PROJECT_SIMPLIFY_20261212/inventory_before.json`；小型核对回执为 [protection_after.json](../../runs/results/PROJECT_SIMPLIFY_20261212/protection_after.json)。本地文件和远端源码备份仍需分别解释，Git 提交不代表大型数据已备份。

## 改动清单

| 文件 | 改动与目的 |
|---|---|
| `README.md` | 去掉旧 5040 GS 作为当前默认入口的误导；明确当前候选、验收边界、目录职责和三个零执行命令 |
| `docs/CURRENT_ARCHITECTURE.md` | 明确 native 候选、根 Python 参考、历史训练及两套配置/测试的角色；列出后续拆分条件 |
| `docs/RESEARCH_INDEX.md` | 索引当前候选、P0–P9、COLD_START、EXP116；区分 tracked 证据与本机遗留资料 |
| `docs/WINDOWS.md` | 说明本机状态、未提交适配、实际命令副作用、待办及不可跨平台直接恢复的边界 |
| `scripts/native_7200s.py` | 沿用既有入口位置，增加状态与命令预览；真实运行仍委托原候选程序 |
| `tests/test_native_entry.py` | 检验帮助/状态/预览无物理执行；检查输出路径、参数缩写、覆盖保护及 Windows 预检提示 |
| 本研究目录 | 记录范围、实际验证、问题和交接 |

没有改动本轮开始时的物理、需求、Reward、D/S/T 网络、更新时序或检查点实现。没有升级依赖、编译、加载原生库或执行仿真。

## 入口的实际行为

```powershell
python -B -m scripts.native_7200s --help
python -B -m scripts.native_7200s status
python -B -m scripts.native_7200s train --help
python -B -m scripts.native_7200s --dry-run train --seeds 13 --steps 2 --output runs/results/MY_EXPERIMENT/trial01
```

四种调用已实际执行，返回码均为 0；命令预览没有创建目标实验目录。[调用回执](../../runs/results/PROJECT_SIMPLIFY_20261212/commands.json)。

入口不隐式选择历史 `train_formal_joint`。命令预览给出候选源码位置、Git SHA、7200 秒时域、工作目录和真实 argv。
训练/评价输出被核验并以绝对路径传给子程序，防止 `~` 展开差异；拒绝 `--out`、`--res` 等可绕过检查的缩写。
新训练、烟测和评价拒绝复用已有输出路径；续训必须明确检查点，最终恢复仍由原身份校验负责。

`--help` 包括子命令帮助均不导入 Torch/NumPy/native。`check` 是原候选物理回归而非零 GS；没有在本轮调用。
`smoke` 保持原归档 `run.sh` 的 seed13、2 GS、0.025 流量默认值；此前未提交入口的 0.001 默认值不再作为归档等价配置。

Windows 的 `preflight` 实际调用明确退出并提示尚未支持，避免原 Linux `/proc` 检查在内存未知时输出 READY。此处没有把未提交的 Windows 预检修复混入发布版本。

## 核验、失败与成本

本轮最终 **19 项入口测试通过**，实测 0.07 秒。它们仅检验入口与文件路径保护，不能代替候选 55 项历史测试，更不能当作 Windows 物理验收。

```powershell
python -B -m pytest -q tests/test_native_entry.py --basetemp runs/results/PROJECT_SIMPLIFY_20261212/pytest_repro -o cache_dir=runs/results/PROJECT_SIMPLIFY_20261212/pytest_cache
```

原始记录：

- [首次测试](../../runs/results/PROJECT_SIMPLIFY_20261212/entry_tests.log)：12 通过、1 失败。测试把真实脚本在 argv 中的位置写错，把 `-u` 当成脚本；修正断言，没有删除测试或调整物理结果。
- [第二次测试](../../runs/results/PROJECT_SIMPLIFY_20261212/entry_tests_002.log)：13 通过。
- [最终测试](../../runs/results/PROJECT_SIMPLIFY_20261212/entry_tests_003.log)：增加参数缩写、绝对路径、评价参数及 Windows 预检检查后 19 通过。

总代价：**0 物理 GS、0 仿真请求、0 次编译、0 次依赖安装、0 次训练更新**。所有测试输出位于本轮结果目录，失败日志保留。33 个本地文档链接均存在，源码与文档格式检查通过。首次 pytest 失败日志保留其原始尾随空格，因此全量 `git diff --check` 会提示该日志的一处空白；未为消除提示改写原始失败证据。

## 未完成项与下一批工作

1. Windows 兼容补丁仍未通过运行验证。下一批独立审阅并验证构建/加载，不能根据残留 DLL 存在认定可运行。
2. 当前候选尚未迁入既有包，公共模块对历史实验的依赖也未在此轮重写。先建立物理和恢复等价证据，再做逐模块迁移。
3. JSON、C++ 常量和 Python 参数多源尚未合并；先核对实际生效字段、单位和数值精度。
4. 没有归档旧脚本或清理大数据。任何后续归档须核对引用、远端代码恢复点和本地独有模型/账本，再更新既有索引。
5. 七类 Python P9/C++ 内部事件配对及正式双种子 168/336 GS 验收仍未完成。本轮没有授权或执行这些长任务。

后续接手首先阅读根 README 和三份当前说明，不以旧报告中的“当前”或“通过”覆盖本轮状态。
