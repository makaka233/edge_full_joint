# 协同边缘计算——仿真底层可靠性实测与未完成验收（2026-12-11）

**研究范围：仅修复并验收仿真底层，不调整仿真配置、Reward、D/S/T算法。**

## 1. 已有证据支持的实际结果

| 验收内容 | 实际完成情况 | 证据 |
|---|---|---|
| 历史Python P9/V1、C++原生真实请求终态配对 | **5场景、705,556条请求、0差异** | `acceptance/p9_archived_request_parity/summary.json`及5份独立收据 |
| 最大完成时刻绝对误差 | **1.819×10⁻¹² s** | 5份收据与源GitHub Actions原始请求归档 |
| 物理源版本相同 | 核心物理、截止取消、宏观推进、Reward账本**4个Git Blob SHA跨两提交相同** | `acceptance/original_P9_core_blob_cross_commit_identity.json` |
| 发现并修复A→B部署切换时钟回退 | 修复前1/43,202请求差异0.1011975534s；修复后43,202/43,202全一致 | `docs/P9_ARCHIVED_PYTHON_REFERENCE_PARITY.md`及新CLI边界回归 |
| 原生可靠性/同源梯度/需求/回归 | **55项自动测试通过** | `acceptance/strict_source_tests_55.log` |
| 正式20req/s双种子40GS前缀 | Seed13/14两种子曾各完成40GS，S/D/T为40/4/1；最新修复版本Seed14正式负载40GS重放CSV和归档**逐字节一致** | `evidence/formal40_seed{13,14}_partial/`、`evidence/p9_reference_replay_official40_seed14/` |
| 资源预检 | 当前cgroup内存上限**4GiB**，CPU配额4核；正式并行验收最低要求8GiB，正确返回`NOT_READY` | `acceptance/preflight_cgroup_verified_20261211.json` |

参考档案来自 [GitHub Actions 48554894538](https://github.com/makaka233/edge_full_joint/actions/runs/48554894538) 的 `V1-raw-physical-validation`，原提交 `16b6e944fc6ce8b528b56a1249d41adc95ff5d0c`、artifact ID 16409664166，档案SHA256：`adc1a73cd11d35dec7e6e2b5078d1f7e9aee6b6b085d6f72de7dcc384835d7e9`。新版原Python核心物理参考提交 `733dbbc77d8e392e33808456efd1ed0297ab64df`，所列4个Git Blob对照一致。

说明：历史归档请求晚尾部缺少尚未释放的真实结果，因此只检验**已证明请求集完整的14397.5秒前缀**，没有重建看不到的尾部。配对检查的是请求完成/截止**终态**和时间；没有完整内部每个KKT事件/队列快照。这些真实数字不能外推到未测试的七类全部状态。

## 2. 发现的问题与实施修复

**问题A，C++重放CLI跨7200秒部署切换的事件时间回退。** 在`accelerated/native_exact.cpp`中，`Engine::run`已取出真实事件时间`e.at`，却在切换布局时重新将`now`设置为7200秒；导致一条真实请求的物理完成时刻发生0.1011975534秒偏差。本轮改为切换资格时不回退时钟，保留在途旧部署任务。这只影响诊断重放入口，不修改正式训练的`Engine::advance`、KKT、Reward；新增CLI对正式Runner的实物测试。

**问题B，预检没有读取cgroup真实资源上限。** `scripts/preflight_official.py`现在使用可用cgroup内存与CPU配额，不会错误地把宿主可见内存当作容器配额。双进程正式负载尝试中发生Seed13无Python异常栈终止和容器`oom_kill=1`，由于没有内核逐PID记录，只标注为高度怀疑OOM，不能断言唯一死因；Seed14被保护性停止于第40GS，非完成336GS。

## 3. **未通过的发布硬门槛**

- **七类源P9/C++内部物理事件级等价**：包括`normal_low`,`normal_high`,`legal_bad_overload`,`keep_redeploy`,`deadline_boundary`,`learned_S`,`full_state_resume`。本轮历史源档案的5组请求终态配对不能替代这些源事件/CPU与链路KKT状态配对。`scripts/compare_p9_tapes.py`与严格发布检查已经提供，仍需要在两端导出对称事件原始trace。
- **正式流量双种子完整168/336GS**：`traffic-scale=1.0`、Seed13和14、每种子独立168GS与连续336GS及中途168GS全状态恢复。真实请求和超时不得丢失，原始Reward不得平滑、跨GS队列不重置，记录内存、墙钟和物理守恒。当前受测正式负载最长为40GS前缀；低流量336GS仅为工程诊断。

当前`acceptance/release_gate_post_source_parity_20261211.json`的`status=BLOCKED`，**不允许**创建`simulation-core-rebuild-verified`分支，也不能把候选当作已完成。此阶段不要求证明学习收敛。

## 4. 可复现命令

```bash
python -m pip install -r requirements-test.txt
bash run.sh prepare
bash run.sh check
python scripts/preflight_official.py --enforce --min-memory-gib 8 --min-disk-gib 8
# 仅在完整原P9物理事件对称导出以及充足计算资源下运行：
bash scripts/run_official_acceptance_parallel.sh
# 最后独立验收（必须出现 PASS 才能发布 verified GitHub 分支）
python scripts/release_gate.py --unit-log acceptance/strict_unit_tests_official.log --strict
```

本地的轻量原档案回归只需`bash run.sh prepare && python -m pytest -q tests/test_p9_archived_source_direct.py tests/test_p9_cli_reference_and_preflight.py`。完整原档案5组配对需要从上述GitHub Actions下载并校验档案SHA。失败样本、超时和阻断状态都保留，所有源码文件在包内`MANIFEST_SHA256.json`有SHA256。

**阶段判断：可靠性与源物理终态证据取得新进展；正式仿真底层重构工程验收仍未完成，不得进入下一阶段仿真配置改造。**
