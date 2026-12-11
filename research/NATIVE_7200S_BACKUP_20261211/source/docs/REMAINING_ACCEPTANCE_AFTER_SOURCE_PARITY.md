# 新仿真底层：本轮实际修复、证据与仍未通过的发布阻断条件

时间：2026年12月11日。**唯一研究范围是仿真底层可靠性，不做仿真配置/算法调整。**

## 实际完成

1. 原Python P9/V1 GitHub Actions真实请求档案对照：5组不同负载/布局（含A→B跨GS部署切换），总计705,556条已结算请求，0个完成状态或完成时间不匹配。原档案工件SHA已核对；保留逐项比较收据与轻量原参考夹具。
2. 找到原生CLI跨7200秒切换时错误回退事件物理时刻的缺陷。只修复诊断/重放入口；运行共享库的生产训练物理推进完全不变。原失败1条与修复后的通过结果均保留在报告。
3. 找到工程预检误将主机5.81 GiB当作进程可用内存的缺陷：实际上cgroup memory.max=4.0 GiB，cpu.max=4核/5个逻辑核。双进程正式长训尝试期间观测到cgroup `oom_kill=1`，Seed13在第8GS之前无Python异常栈地被终止（已完成7个GS，未达到下一检查点）；高度怀疑内存限制触发，但缺少内核逐PID日志，不能100%证明唯一死因。修复预检后如实返回 `NOT_READY`，禁止不符合硬件条件的正式并行验收。
4. Seed14在正式traffic-scale=1.0、连续336GS计划下实际运行前40 GS并取得真实检查点；S/D/T更新40/4/1次，前39个到达GS完整结算5,803,359个请求和32次超时。将其原始CSV与先前独立归档的Seed14正式40GS记录比较，SHA256**字节完全一致**：`4dec9fc4519d0aa21960e12c618ae4a037bbc8670bb98d9696c53f8153ec104f`。40GS后由验收负责人停止以保护当前4GiB环境，完整168GS或336GS没有完成。最后到达GS仍未结算，因此没有补造第40GS的Reward。
5. 新增真实原Python请求档案回归、源记录篡改拒绝、跨边界重放CLI对照、cgroup资源配额测试。新环境自动测试应运行55项，完整最终复测收据另附。

## 必须继续完成，当前不可自称“工程验收完成”

- 七类原Python P9与C++逐事件同一性：本轮只补到部分真实逐请求结果对照。源仿真器的对称事件/状态导出器、严重过载、截止、学习型S及检查点恢复场景，仍需直接配对；原`compare_p9_tapes.py`和严格fail-closed发布门槛已经存在，但原事件级参考数据没有齐全。
- 正式流量20请求/秒双种子各168/336GS：累计目标是两种子独立168GS和336GS，需完整记录请求数、真实失败、逐GS Reward/E2E、T实际信用边界、峰值内存/事件堆及168→336真恢复等价。现在正式负载最长验证前缀仍是40GS，诊断流量336GS不能替代。
- `scripts/release_gate.py`的严格状态仍须为 `BLOCKED`；没有在GitHub创建或标注 `simulation-core-rebuild-verified`。不修改门槛、不使用降速训练冒充正式验收、不上传模型权重。

## 长验收复现指令（需足够内存与CPU的Linux/WSL）

```bash
python -m pip install -r requirements-test.txt
bash run.sh prepare
bash run.sh check
python scripts/preflight_official.py --enforce --min-memory-gib 8 --min-disk-gib 8
bash scripts/run_official_acceptance_parallel.sh
```

正式运行中必须保留失败现场和真实物理后继状态，不使用低流量替代。只有 `release_gate.py --strict` 达到PASS，才能建立GitHub独立已验收分支，并以“仿真底层重构阶段工程成果”标注。正式验收通过不代表D/S/T收敛。
