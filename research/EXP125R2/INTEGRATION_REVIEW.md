# EXP125R2 入口、恢复与保留模块审查

本审查消耗 **0 新物理 GS**。工程接口通过不等于价值预测通过，更不等于 T 已学会部署时机；是否晋级仍取决于四组固定历史回放及总验收门槛。

## 实际入口与因果顺序

审查 `scripts/exp125_train.py` 的实际路径：`prepare()` 在当前 Reward 发布前冻结 `value_context`；`physical_step()` 先取得原引擎已经合法结算的 `rho`，再调用 `observe_reward()`，随后捕获后继状态的 context。before/after 均进入宏观经验日志和未更新的 pending。已有历史状态携带自己的 context，后续统计量变化不会覆盖它。

实际 `update_macro()` 先检查新采样动作的 D/T 行为版本与 Gaussian log probability，然后才更新 critic。旧 critic 经验继续得到后续真实 Reward 修订；Actor 仅使用当前 pending，不重放旧 Actor 梯度。陈旧版本或 logp 的夹具在 critic、历史账本与优化器变动前被拒绝。

S 原事件账本、费用发布位置和下一全局调度事件后继保持。没有把宏观 `rho` 再复制给 S 的各动作。`known_settlement` 状态别名回归通过，输出重定向到本轮目录，未改写 EXP125 的旧证据。

## 集成与完整恢复

`tests/test_exp125r2_integration.py` 最终 **5/5 通过，94.44 秒**。原始结果：`runs/results/EXP125R2/zero_gs/integration_pytest_final.xml`。

| 检查 | 实际结果 |
|---|---|
| 三个 8GS 接口更新 | fresh Actor 每次 8 条；critic 保留 8/16/24 条；旧目标修订 0/8/16 条 |
| 行为版本保护 | D/T 版本或 logp 不符在变更前拒绝 |
| 完整恢复 | 模型、优化器、10 条已发布信用、8 条保留经验、2 条未更新 pending、S 事件账本、真实存档队列、随机状态全部保留 |
| 恢复后下一次更新 | critic 状态、D 参数及后续 RNG 与未恢复分支逐项一致 |
| prepare 与推理一致性 | 不推进事件/时间/队列；附加价值 context 前后相同 RNG 的 D latent、logp、完整矩阵一致；真实终止值为零 |

这些是**组件序列化夹具**：完整恢复检查组合了已有评价的真实队列和另一条已有训练的图状态/信用历史。新采样但未执行的 D 动作只用于验证入口、概率和保存接口。它们不是同一条新物理轨迹，也不能证明该候选产生了档案中的 Reward。没有推进任何事件或宣称新候选有物理收益。

首次集成检查为 3 通过、1 失败：执行期间另一工作线程修改了 `core_value.py`，源代码 seal 正确拒绝恢复。原结果 `integration_pytest.xml` 和首次夹具保留；冻结源码后在独立 `integration_verified/` 目录重新执行通过。没有绕过 seal。

## 原 D、S 和跨块传播保留

固定汇总：`runs/results/EXP125R2/zero_gs/preservation.json`，包含每项 SHA、通过状态和原负记录。

相对 `b227c38dc79672b5c4f767cd410549e0b335ff8d`，以下文件的工作区字节 SHA 与 Git blob 完全相同：

- `edge_joint/core_deployment.py`
- `edge_joint/joint_action_design.py`
- `edge_joint/system_scheduler.py`
- `edge_joint/long_credit.py`
- `edge_joint/joint_value.py`

`core_value.py` 原有 10 个顶层函数/类的 AST 全同；新增 `HorizonGraphValue` 和 `R2Value`，未改写原 R1 值函数定义。旧 A 路径是否数值重现由专门价值测试验证，不从 AST 一致单独推断。

对原 R1 **48 个固定状态—动作身份**重复求解：完整矩阵逐位相同，目标、分流、CPU 代理和负载证书在原容差内一致；0 个理想 CPU 超载，最大负载率 **0.8869508758**，副本数 **74–104**，耗时 **89.997 秒**。它是原有限面板的回归，不是 48 个新的独立样本，也不证明真实调度下一定无积压。原始记录在 `zero_gs/preservation/CPU_reproduction/`，原 R1 panel SHA 未改变。

`tests/test_exp125r2_preservation.py` 首轮 AST 检查存在测试脚本编码别名拼写错误 `utf8-sig`；修正为 `utf-8-sig`，未改算法。负记录保存为 `preservation_initial_failure_pytest.xml`。该轮 CPU 实际重解已经通过，后续调用仅审计成功的源 seal/数据/结果，不伪称再次求解。最终保留检查与日志读取测试 **6/6 通过**，见 `preservation_pytest.xml`。

## 新日志读取

旧 R1 `tensor_state()` 对所有值调用 `torch.tensor`，不能读取新日志中的 `value_context` 字典。新增独立 `scripts/exp125r2_history.py`：只把原图字段转为张量，深复制并校验 context；不重算历史均值、不覆盖旧 context、不复制事后完整回报到学习器。

该 reader 按本轮实际日志的 `versions` 列表、latent/logp 与 before/after 解析。当前宏观日志没有 T 行为概率字段，因此明确返回 `behavior_probability=None`，不编造概率。它不改变本轮已经封存、使用 EXP124 老 schema 的四组回放脚本。JSON roundtrip 检查确认历史更新后旧 context 不变、V/Q 预测不变、缺失或不一致 context 被拒绝。

## 数学与公平性复核

经验权重实现是 **SUM(weight × 每条 MSE)**，不是先加权再求 mean，也不按每次权重和重新归一。168 决策周期结束时，每条经验跨目标版本累计名义系数为 1/8；总系数 21、21 次优化器更新、1848 次呈现、168 个独立历史经验身份与原方法相同。未结束前缀尚不均衡，暂停不能冒充结束。

此均衡只针对标准化残差空间的名义系数。PopArt、不同期限缩放、梯度裁剪、Adam 和目标版本差异仍影响实际梯度。因此不能声称早末期经验的最终参数影响完全相同，也不能把名义权重改善本身当作预测收益。

B/D 使用完整历史均值基础预测，不再额外加一份 `known_settlement_liability`；已知负担作为输入保留，避免重复记账。B/D 除显式期限结构外，还把直接特征中一个与图编码器重复的活跃请求数槽替换为历史信用均值，原活跃请求信息仍在图输入中。此改变保持参数数，但应披露 B 是“期限基础预测与因果均值条件化”的整体处理，不能把两者收益分别归因。

终止输出由结构强制为零；KEEP 不读取候选；相同候选与旧布局时差值门控为零。这些保证只约束网络结构，不证明真实不同布局的 Q 排序正确。CPU 回归与 S 信用通过同样不是阶段 B 的物理校准。

## 复现

```powershell
python -m pytest tests/test_exp125r2_weights.py -q
python -m pytest tests/test_exp125r2_history.py tests/test_exp125r2_preservation.py -q
python -m pytest tests/test_exp125r2_integration.py -q
```

已有 seal 的 CPU 回归读取并验证保存的实际求解记录；要再次求解，应明确另设输出目录，保留之前证据。集成夹具仅用于测试，不是正式研究训练入口。全部结论以本轮总验收报告为准，未授权物理实验或联合长训。
