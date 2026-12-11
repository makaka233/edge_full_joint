# P9/V1 原Python逐请求档案与C++真实重放对照（2026-12-11）

## 已完成的实体验证（不同于数学公式抄写）

参考证据是仓库 `makaka233/edge_full_joint` GitHub Actions [48554894538](https://github.com/makaka233/edge_full_joint/actions/runs/48554894538) 的 `V1-raw-physical-validation` 原始请求档案（artifact ID `16409664166`，运行提交 `16b6e944fc6ce8b528b56a1249d41adc95ff5d0c`）。档案ZIP的SHA256已独立计算，与GitHub artifact记录的 `adc1a73cd11d35dec7e6e2b5078d1f7e9aee6b6b085d6f72de7dcc384835d7e9` 相同。

本轮通过 `scripts/replay_archived_p9_reference.py` 读取归档JSONL，按**真实请求ID而非文件行号**匹配原始到达时间、用户ID、接入节点及服务，调用编译型C++完整物理事件内核重新推进至14397.5物理秒（每臂接近两个GS），逐请求比较完成/超时状态及真实完成时间。之所以止于14397.5秒，是因为档案末尾包含当时尚未归档的未来/未结算请求；在缺失输入情况下不得继续用错误的物理流量推断后继状态。

| 原参考场景 | 部署 | 比较请求数 | 不匹配 | 最大完成时间绝对差 |
|---|---|---:|---:|---:|
| normal20 | A | 287,975 | 0 | 7.1054×10⁻¹⁵ s |
| normal20 | B | 287,975 | 0 | 1.8190×10⁻¹² s |
| gradual3 | A | 43,202 | 0 | 0 s |
| gradual3 | B | 43,202 | 0 | 0 s |
| gradual3 | A→B | 43,202 | 0 | 0 s |
| **合计** | | **705,556** | **0** | **1.8190×10⁻¹² s** |

机器可读收据见 `acceptance/p9_archived_request_parity/*.json`，总表 `summary.json`。同类原参考请求的前100秒A/B真实结果（并非合成数据）被提取为仅约180 KiB的自包含回归夹具 `tests/fixtures/p9_original_v1_normal20`，本交付的自动测试可直接离线重放，无需拉取37MB完整档案。夹具含原档案SHA和逐文件SHA，恢复脚本为 `scripts/build_p9_source_fixture.py`。该测试特意防止“直接把JSONL行号当作请求ID”的错误；原参考档案存在部分乱序行。

## 真实发现并修复的跨7200秒边界问题

初次实测 `gradual3/A_TO_B` 出现**1/43,202**条请求完成时间差异（请求ID 21626，偏差0.1011975534秒）。定位原生 `accelerated/native_exact.cpp` 的**诊断CLI `Engine::run`**：处理第一个部署切换后事件时，已取得事件真实时间 `e.at`，但随后把 `now` 错误回退至7200秒，导致资源的剩余工作在错误的时刻结算。

修复方式是只更新布局资格，不回退物理事件时间。再次运行归档源参考A→B，43,202条请求全部精确一致。新增 `tests/test_p9_cli_reference_and_preflight.py` 在7200秒两侧构造真实请求，比较CLI与正式训练使用的C++共享库连续推进路径。**没有改变正式训练的 `Engine::advance`、KKT速率或Reward语义。** 修改源码后旧检查点的源码SHA不再相同，不得以手工绕过身份校验的方式加载。

## 不能从本组证据得出的结论

上述档案只保存了已释放的**真实请求终态**，没有逐个内部CPU/链路KKT份额、事件堆快照与阶段S观测，也没有该次试验的学习型S真实权重/随机动作带。因此严格七类 `normal_low, normal_high, legal_bad_overload, keep_redeploy, deadline_boundary, learned_S, full_state_resume` 的 **P9原Python与C++逐事件同源验收仍未完成**。当前严格发布门槛 `release_gate.py` 应继续输出 `BLOCKED`，绝不把本次“5个请求终态场景部分PASS”冒充其所要求的七份完整事件级PASS收据。

## 复现

1. 从上述GitHub Actions下载原始`V1-raw-physical-validation` ZIP，核验SHA256；解压到独立目录，目录下应包含 `normal20/A/raw_requests/` 等。
2. `bash run.sh prepare` 编译原生共享库及CLI。
3. 运行 `python scripts/replay_archived_p9_reference.py --reference /path/to/extracted --native "$PWD/accelerated/native_exact" --scenario normal20 --arm A --end 14397.5 --output acceptance/p9_archived_request_parity/normal20_A.json`；对A/B及低流量A/B/A_TO_B执行相同过程。
4. `bash run.sh check` 在无外部档案情况下验证源档案100秒夹具及所有冻结训练语义。

所有比较器会对身份缺失、日志变短、超出容差或参考完成时间被篡改拒绝PASS；负例也已在单元测试中覆盖。
