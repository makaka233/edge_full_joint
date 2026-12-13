# ENV_SHIFT_20261213 复核与复现

使用仓库根目录与主程序。物理运行使用提交 `6d46c6c4098d58eee246ff9c63bbfd054d58f34c`，由两份 `identity.json` 记录。当前研究分支还提供两组新数据的离线复核入口，物理配置和原生引擎相同。以下为 PowerShell 示例，输出须使用尚不存在的路径。

## 只复核已有证据

```powershell
$r = 'runs/results/ENV_SHIFT_20261213'
python -B main.py city-review --input $r --output "$r/recheck"
python -B -m pytest -q -p no:cacheprovider tests/test_city_bound.py tests/test_native_entry.py tests/native7200/test_city_demand.py --basetemp "$r/offline_tests"
```

第一条 Python 命令仅依赖标准库，检查配对请求数、每窗分业务账目、部署切换、恢复前缀、时延分解、静态下界和预算，生成 `paired.json`、`periods.csv`。对照[已发布汇总](../../runs/results/ENV_SHIFT_20261213/review/paired.json)中的原始文件 SHA-256 可查证账目是否变化。P99 使用原生回放时对全体完成请求算出的值，逐窗分位数不能还原全日分位数。离线测试不推进物理时钟。

## 从头重放时使用的参数

仅供另行复现。两组完整重放会再消耗 96 GS 和各臂结算尾窗。安装[项目依赖](../../requirements.txt)并准备 C++ 编译器。使用本分支时新记录的 Git SHA 为当前 HEAD，可以对照 `identity.json` 的 `runtime.source_sha256` 检查物理源文件和配置是否相同。

```powershell
$r = 'runs/results/ENV_SHIFT_20261213'
$b = "$r/build"
$out = "$r/replay01"
python -B main.py prepare --build-dir $b
python -B main.py audit-config --build-dir $b --output "$r/replay01_audit.json"
python -B main.py city-check --build-dir $b --city-key 0 --seed 7311 --output "$out/d7311_r0"
python -B main.py city-check --build-dir $b --city-key 8127 --seed 7312 --output "$out/d7312_r8127"
python -B main.py city-review --input $out --output "$out/review"
```

本次实际使用已核验的 `runs/results/ENV_CITY_20261213/build`，DLL 的 SHA-256 为 `063d2148cb4d833a1fe0528101c818ff4c0fce76c8226ce3ec9628042b5441bb`，核验记录见[配置审计](../../runs/results/ENV_SHIFT_20261213/audit.json)。有可用构建时跳过 prepare 并将 `$b` 指向该目录。重新编译后库文件哈希可能因平台而变。先比较请求摘要 `input.json`、实际物理表、矩阵，再比较完成数、超时和时延，忽略运行耗时及本地绝对路径。

启动城市环境须明确选择 `--city-key`。只有 `city-check` 默认使用 0，其他支持该选项的主程序入口在省略时保留旧环境。两组使用相同的固定矩阵和 P3 调度，不需要模型权重。
