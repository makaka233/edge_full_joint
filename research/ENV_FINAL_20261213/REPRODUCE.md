# ENV_FINAL_20261213 运行与复核

代码版本 `b496d2bd5b3bf178bf46a149db196ed104a3e452`。使用含最终文档和证据的 `research/env-final-20261213` 分支。以下从项目根目录执行，使用已有 Python 3.11 环境和[项目依赖](../../requirements.txt)。各项核验均为 0 GS。

## 启用主环境

本次使用原有 Windows 原生构建。新检出只有构建记录，首次使用需要 C++ 编译器和 `python -B main.py prepare`。默认目录为 `runs/results/ENV_REGIONAL_20261213/build`。已存在构建时直接执行下列命令。使用其他目录构建时，为需要原生引擎的命令传入相同的 `--build-dir`。

```powershell
python -B main.py city-ready
python -B main.py city-ready --city-key 16044
```

`city-ready` 读取 CPU、阶段输入输出和工作量、104 个方向的带宽、32 × 32 路径，并在引擎中依次载入布局。两日均核对需求、28 × 32 × 39 布局特征和 74 维时机观测。未提交请求。校验状态为 `READY` 时，按硬件核对下列 `config_sha256`。该指纹只覆盖快照中的 `config`，排除了 Git 提交、编译器和本机路径。

| 键 | 配置 SHA256 |
|---|---|
| 16043 | `14f99a3b897249c784ec4b9937436c1216b5df3e7542e9af7c7594697ca0ac1a` |
| 16044 | `e2a8d906a33b05b75b32e83fa22feb07abbb0d1f6f5d824d8629a41ee84dae48` |

`status` 和 `--dry-run` 仍保留全项目历史验收标志 `UNVERIFIED_BACKUP_BLOCKED`，不执行本次入口检查。`city-ready` 仅验证区域配置、原生初始化和观测接线。项目的 `check`、`city-check` 和训练命令会推进物理时间，均不属于本次核验。

## 导出配置和复核原账本

将 `$f` 指向尚未使用的路径。仅复核已有数据时，三条 `city-review` 不要求原生构建，两套硬件来自组内身份记录。`--structure` 依赖输入目录已有的 `review/paired.json`。`--coupling` 读取原受控试验压缩记录和对应的居家对照。数值中的 224、48 GS 属于历史试验。

```powershell
$r = 'runs/results/ENV_REGIONAL_20261213'
$c = 'runs/results/ENV_COUPLING_20261213'
$f = 'runs/results/ENV_FINAL_20261213/recheck01'
python -B main.py city-ready --output "$f/regional_16043.json"
python -B main.py city-ready --city-key 16044 --output "$f/regional_16044.json"
python -B main.py audit-config --build-dir "$r/build" --output "$f/audit.json"
python -B main.py city-review --input $r --output "$f/review"
python -B main.py city-review --structure --city-profile regional --city-key 16043 --input $r --output "$f/structure"
python -B main.py city-review --coupling --city-profile regional --city-key 16043 --input $c --output "$f/coupling"
Get-FileHash "$f/review/paired.json","$f/review/periods.csv","$f/review/diagnostics.json","$f/structure/structure.json","$f/coupling/coupling.json","$f/structure/calendar_dispatch.json"
```

将哈希与[核验回执](../../runs/results/ENV_FINAL_20261213/verification.json)中的 `recomputed_identical_sha256` 和 `delivery_files_sha256` 对照。提交号、编译产物和本机路径可能变化，整份导出文件的哈希会随之变化。核对环境输入用上表指纹。`audit-config` 单独检查项目登记的源码和配置，实际区域数值以 `city-ready` 的导出为准。

## 回归

```powershell
python -B -m pytest -p no:cacheprovider -q tests/test_city_fair.py tests/test_city_profiles.py tests/test_city_bound.py tests/test_native_entry.py tests/test_city_mix.py tests/test_city_balance.py tests/native7200/test_city_demand.py tests/test_project_layout.py tests/test_regional_review.py tests/native7200/test_regional_links.py tests/test_city_coupling.py --basetemp "$f/regression"
```

[本次 72 项检查](../../runs/results/ENV_FINAL_20261213/tests.txt)涵盖入口保护、有效参数与原身份逐项对照、同一硬件下环境混用拒绝、两条需求、网络方向与存档、整链约束、五方案复算和下游交换记录。保持 `--basetemp` 在本轮未使用的子目录内。

本次仅给训练接入层补齐环境身份。检查点恢复要求原代码与硬件一致。冻结评价会拒绝同一硬件不同环境的模型，同一环境跨硬件时仍检查布局合法性并记录来源键。不能辨别环境的旧城市模型应在原提交使用。未对学习算法或收敛性做验证。

历史物理回放的命令和预算分别在[区域验收](../ENV_REGIONAL_20261213/REPRODUCE.md)与[下游配对](../ENV_COUPLING_20261213/REPRODUCE.md)中。新编译的二进制可以用于初始化检查。历史受控交换的完整重放要求与当时二进制哈希完全一致，普通重编译不保证满足该条件。离线复核不依赖该二进制。
