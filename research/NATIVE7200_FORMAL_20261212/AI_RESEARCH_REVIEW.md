# 7200 秒 C++ 底层正式工程验收

2026 年 12 月 12 日，Windows x64。[严格验收回执](../../runs/results/NATIVE7200_FORMAL_20261212/acceptance/gate_1797050890387337000.json)为 **PASS**，允许发布 `simulation-core-rebuild-verified`。适用范围为本次七类边界对照和两种子长时序工程验证。未检验训练收敛、跨机器位级一致性、超出 336 期的运行或并行长期稳定性。

- 执行提交 `394b3897c1e198022c6e315aaffebd3a87b489e3`，生产源码沿用 `7537452dfbce1706a7b4d20f459643d51efd03ea`，未改物理、学习、配置、入口和门槛。后续交付补充审计脚本、证据及文档。保持启动时的静态状态字段，运行身份请核对实际 SHA 和独立验收回执。
- [协议](PROTOCOL.md)、[执行命令及耗时](../../runs/results/NATIVE7200_FORMAL_20261212/acceptance/commands.jsonl)、[源码及配置审计](../../runs/results/NATIVE7200_FORMAL_20261212/acceptance/config_1797050890387337000.json)、[构建清单](../../runs/results/NATIVE7200_FINAL_PERF_20261212/tile_build/build_manifest.json)。DLL SHA256 为 `826ba503cbf4da8d3cfc3d3e9e87dd74b9f74627016788f1c7b6f1f614eeaceb`。
- [回归测试](../../runs/results/NATIVE7200_FORMAL_20261212/acceptance/units_1797050890387337000.log)共 216 项通过。[补充核查](../../runs/results/NATIVE7200_FORMAL_20261212/audit_local.json)复读原始事件、长程账本和保留检查点哈希。[原始记录目录](../../runs/results/NATIVE7200_FORMAL_20261212/)保留超时、负峰、未通过的并行资源预检和所有命令退出码。六份指标文本日志结尾有原程序输出的空行，原样保留。
- 旧的 `NATIVE7200_ACCEPTANCE_20261212` 中断运行留在原目录。新记录独立从零生成。

## 全负载长时序

每种子执行两条独立轨迹。variable 用户计划、source-thinning、20 请求/秒基准倍率 1，实际到达随需求波动。每期完整连续 7200 秒，按 24 段各 300 秒调用同一引擎，每 8 期保存。终点另推进 1.50001 秒，加入下一期真实到达完成前一期截止结算。计数只包含主窗。两条 336 GS 都在 168 期退出进程，用原检查点恢复。命令中的 skip-precheck 仅用于避免重复构建和重复回归，已先独立检验实际构建、执行全部测试。串行入口仍执行资源检查。

| 种子 | GS | 主窗请求 | 超时 | 每期平均原始 Reward | 请求加权惩罚 E2E (ms) | D/S/T 更新 | KEEP / REDEPLOY | 主窗秒 |
|---|---:|---:|---:|---:|---:|---|---|---:|
| 13 | 168 | 31,637,418 | 3,334 | −3.75900 | 375.924 | 20/168/17 | 36 / 131 | 748.21 |
| 13 | 336 | 50,415,444 | 3,349 | −3.55663 | 356.937 | 30/336/38 | 189 / 146 | 1243.94 |
| 14 | 168 | 26,417,176 | 284 | −3.41487 | 334.332 | 20/168/17 | 12 / 155 | 622.05 |
| 14 | 336 | 51,541,254 | 1,150 | −3.58657 | 352.210 | 41/336/38 | 25 / 310 | 1217.95 |

命令计数排除首次 BOOTSTRAP，REDEPLOY 可能安装相同矩阵。时延按各期到达数加权，含超时惩罚。原验证器的 e2e_ms_mean 是等权窗口平均。长程 CSV 中没有单独的完成时延、P99 和两项费用明细，未据此推算。最差 Reward 为种子 13 的零基第 43 期 −4.88277，该种子单期最多 722 个超时。种子 14 的 336 期最差为零基第 230 期 −4.43704。两种子后期动作分布差异明显，当前数据不足以认定哪种决策更优。

总计 1,008 GS，160,011,292 个主窗到达，8,117 个超时，2,180,516,834 个主窗事件。统计包含配对重复执行，不代表独立请求样本数。逐期到达数等于完成数加超时数，最大守恒误差 3.65×10⁻⁹，最大容量误差 1.71×10⁻¹³，均低于 10⁻⁵。每期的更新时钟、开放账本、环形缓冲、时间、全流量标记、最终物理校验均通过。故障与过载在独立短测试中另计。

[前缀核验](../../runs/results/NATIVE7200_FORMAL_20261212/acceptance/prefix_1797050890387337000.log)确认两个种子各自的前 167 行已结算数据、前 168 行工程数据（除进程内存）及尾窗前 physical.bin 的 SHA256 一致。种子 13 第 168 行也一致。种子 14 在独立收尾时保留上期布局，连续运行下一期执行 REDEPLOY，副本由 413 变为 389。第 168 行均到达 237,757、超时 26，惩罚 E2E 分别 386.801870 和 386.803893 ms。差异处在协议预先识别的不同尾窗条件内，未删除或强制两者相等。该观察不能单独归因到某个具体派单。

## 七类原 P9 对照

原提交 `733dbbc77d8e392e33808456efd1ed0297ab64df`，原始 Python 类与 C++ 分别执行，核验原始 Git blob、输入哈希、相同 UID、访问点、服务、到达及截止，按顺序递归比对事件、KKT、状态和结算。浮点绝对容差 1e-7，相对容差 1e-8。[原始双侧事件带及回执](../../runs/results/NATIVE7200_FORMAL_20261212/acceptance/p9_1797050890387337000/)保留全部比较记录。学习调度取自本轮独立 168 GS 种子 13 的 late_S，冻结网络，探索率为 0。

| 对照 | 到达 | 逐字段配对记录 | 边界在途 | 超时 |
|---|---:|---:|---:|---:|
| 低负荷 | 278 | 6,252 | 2 | 0 |
| 高负荷 | 826 | 21,756 | 8 | 0 |
| 合法过载 | 1,016 | 11,936 | 34 | 1,016 |
| 保持与切换 | 914 | 24,035 | 5 | 0 |
| 截止碰撞 | 827 | 10,073 | 30 | 827 |
| 冻结学习型 S | 839 | 21,009 | 9 | 0 |
| 在途保存恢复 | 1,039 | 27,632 | 11 | 0 |

合计 5,739 个请求、122,693 条配对记录，每类超过 1,000 条。两侧在过载和截止碰撞用例中都出现全部超时。对照使用 7180–7220 秒附近的受控到达段，截止碰撞专门构造同刻事件。逐事件等价结论限于这些用例。长程只执行 C++，用物理检查、独立前缀及恢复验证持续运行。

## 计算成本和图表

北京时间 12:48:10 至 13:53:31，含回归、对照、图表和最终核验共 3,921 秒。六个执行段至最后主窗的累计计时 3,832.15 秒，约 3.80 秒/GS。主机 24 逻辑处理器、15.64 GiB 内存。[并行预检](../../runs/results/NATIVE7200_FORMAL_20261212/preflight.json)时仅 6.67 GiB 可用，低于 8 GiB。采用现有单进程串行方案，分别有 6.26 和 6.88 GiB 可用，满足 3.5 GiB 门槛。Windows 工程账本 RSS 字段为 −1，[独立进程采样](../../runs/results/NATIVE7200_FORMAL_20261212/memory.csv)观察到单进程最高 1,015.6 MiB、同秒工作集之和最高 1,160.1 MiB。约五秒采样，可能遗漏峰值与重复计入共享页。未以短程吞吐承诺五种子长训成本。

| 原始曲线 | Reward | 全请求惩罚 E2E | 超时 |
|---|---|---|---|
| 168 GS | [逐点](../../runs/results/NATIVE7200_FORMAL_20261212/figures/1797050890387337000/168/reward_raw_raw.png) | [逐点](../../runs/results/NATIVE7200_FORMAL_20261212/figures/1797050890387337000/168/e2e_penalized_ms_raw.png) | [逐点](../../runs/results/NATIVE7200_FORMAL_20261212/figures/1797050890387337000/168/timed_out_raw.png) |
| 336 GS | [逐点](../../runs/results/NATIVE7200_FORMAL_20261212/figures/1797050890387337000/336/reward_raw_raw.png) | [逐点](../../runs/results/NATIVE7200_FORMAL_20261212/figures/1797050890387337000/336/e2e_penalized_ms_raw.png) | [逐点](../../runs/results/NATIVE7200_FORMAL_20261212/figures/1797050890387337000/336/timed_out_raw.png) |

## Windows 复核与重跑

在仓库根目录使用 Python 3.11.7、NumPy 2.4.6、Torch 2.11.0+cpu、SciPy 1.17.1 和 Matplotlib。保留 Git 原始行尾，开启 Python 断言。只核查随 Git 交付的记录无需模型、编译器或推进仿真。此命令重读两侧物理带、校验源摘要、重算长程指标，并交叉核对保存的物理前缀哈希。它不签发新的严格回执。

```powershell
python -B -m research.NATIVE7200_FORMAL_20261212.audit --stamp 1797050890387337000
```

原机另加 `--local` 逐件核对保留的检查点。本机原件位于 `runs/results/NATIVE7200_FORMAL_20261212/<seed>/formal<GS>_seed13_14/seed<seed>_checkpoints/gsXXXXX/`，滚动保留末两份，含学习状态、物理状态及 SHA256 清单。长程第 168 期中间状态按原策略轮换，另存 manifest168 和物理摘要，status 中 PAUSED 是中途暂停凭据，最终以 summary 的 DONE 为准。physical.bin 含 S 权重，和 learner.pt、评价权重、DLL、编译缓存一样仅留本机。线上无模型交付无法直接读取此二进制重新签发 release_gate，需完整重跑。

完整重跑需按 [Windows 构建说明](../../docs/WINDOWS.md)准备便携 Zig 0.13.0，选择新目录。验收脚本先核查实际构建，再自动执行原训练、恢复、对照、画图和严格门槛。

```powershell
$r = 'runs/results/NATIVE7200_FORMAL_20261212/repeat01'
$b = "$r/build"
python -B -m scripts.native_7200s --build-dir $b prepare
python -B -u -m research.NATIVE7200_FORMAL_20261212.execute --build-dir $b --output "$r/run"
```

需要独立资源采样时，在运行期间另开 PowerShell，使用 `measure.ps1` 并将 Driver 设为本轮 execute 的 Python 进程号，OutputFile 设为本轮新运行目录下的 memory.csv。原机为 `./research/NATIVE7200_FORMAL_20261212/measure.ps1 -Driver 21436 -OutputFile runs/results/NATIVE7200_FORMAL_20261212/memory.csv`。新运行从 gate 文件名读取新 stamp，向 audit 传入相同的 `--output` 与新 stamp。复跑不覆盖本轮证据。若程序中断，先保留失败日志，检查对应检查点和资源，再以相同构建和输出路径调用 execute 并追加 `--continue-run`。正式物理设置更改后须重新配对。
