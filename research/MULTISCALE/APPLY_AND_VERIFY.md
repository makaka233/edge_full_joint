# 将第三轮研究成果应用于完整历史工程

本成果有两种获取方式：

- **完整仓库**：独立GitHub分支`research/dual-timescale-continuous-46676aa`，本轮完成后包含历史仓库以及新增修改。
- **阶段性补丁包**：解压ZIP得到`edge_joint/multiscale`、`tests`和`research/MULTISCALE`等文件，只是子系统源码和测试，**不是包含EXP112/114全部数据、训练参数和模型权重的独立完整工程**。

在有原项目权限的本地机器上，使用指定研究分支而不是覆盖历史工作区：

```bash
git clone https://github.com/makaka233/edge_full_joint.git edge-dual-timescale
cd edge-dual-timescale
git switch research/dual-timescale-continuous-46676aa
python -m pytest -q tests/test_age_ledger.py tests/test_age_moments.py \
  tests/test_native_continuous.py tests/test_native_pair.py tests/test_validation_gate.py \
  tests/test_state_projection.py tests/test_stress_continuous.py \
  tests/test_real_native_optional.py tests/test_joint_bridge.py
python -m research.MULTISCALE.benchmark_synthetic --periods 168 --age moments
```

注意：`tests/test_real_native_optional.py`在本轮独立原型ZIP中被跳过；在**完整历史仓库**上应实际执行，并保存其运行结果与错误。如失败不得宣称原生集成通过。

## 已有和未有的保证

已测试：合成模型的队列工作量守恒、跨周期状态连续、不丢失已派发路径、短窗原生事件引用的接口约束、有限内存的年龄统计、拒绝未核验的训练回报。

未测试：正式EXP112/114的准确7200秒物理后继状态、CPU逐请求KKT与聚合误差的独立上界、真实E2E/P99/截尾的偏差、真正的三模块训练。若仅以统计工作量的误差通过作为D/T训练充分条件，就是违反本轮契约。
