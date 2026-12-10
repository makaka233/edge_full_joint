# P9：底层连续物理架构与学习数据流的验收（非算法优化）

研究起点：`46676aa13c1702d09ba8d23ab5a6f89f88ebd87c`，研究改造父分支 `research/p8-continuous-dt-learning-20261210`。本阶段只处理正确性、连续性与断点恢复，不修改网络、需求分布、Reward参数、D/S/T算法或物理优化策略。

## 1. 先复用历史已经完成的底层成果

- P0–P1：28阶段真实事件引擎、真实7200秒时钟、任务超时取消、跨周期到达归属的延迟Reward、费用分段、精确物理检查点。
- P2–P4：原28阶段CPU/链路真实分配、精确事件推进、资源守恒、历史请求有界归档、P99有界分位数区间与有条件的精确复用。之前P4报告记载了144891请求、1683393事件、完整7200秒的高并发实测，以及一次真实168周期的低请求量连续运行。这些只证明对应物理场景，不证明实际D/S/T联合学习。
- P5：24秒分层近似在部分场景中有效，但存在P99严重失真的反例，`training_authorized=False`不得解除。
- P6–P8：提供策略接口、阶段回放和D/T梯度，但是此前无完整32节点真实集成验证；P7物理恢复不完整，不能据此宣布可正式5040 GS长训。

## 2. 本轮工程补丁

| 文件 | 目的 |
| --- | --- |
| `edge_joint/placement_state.py` | 修复24维S物理配置下CPU任务`stage_id=-1`造成的D/T观测崩溃：从P0真实job_specs、仍存活请求与CPU资源句柄识别所属服务阶段。背景CPU工作不可伪造为某阶段；不改变任何物理工作量、事件或CPU/KKT计算。 |
| `edge_joint/physical_rebuild/p9_checkpoint.py` | 在真实7200秒周期结算并执行全部更新后，以单个原子文件保存P4物理/需求/延迟费用状态、P7未完成阶段的决策版本/RNG、S replay与优化器、P8 D/T经验/RNG及D/S/T权重。恢复采用P4已有精确恢复机制，并在推进新事件前恢复P7身份。旧P4对裸P7检查点的拒绝机制仍保留。 |
| `tests/test_p9_resource_observation.py` | 物理阶段身份的局部回归：前景请求工作、后台任务不伪装、缺失归属则报错。 |
| `tests/test_p9_physical_acceptance.py` | 真实原网络32节点/52链路/28阶段上，同需求P4/P7物理结果一致；两个连续7200秒周期保存、恢复与不中断执行一致；三真实宏周期中的D/S/T梯度通路及Reward溯源验证。测试的D/T强制候选仅为接口正确性夹具，不作为策略表现或动态部署收益证据。 |
| `.github/workflows/p9-physical-acceptance.yml` | GitHub独立P9分支自动运行P0–P9回归及P7真实物理烟测，成功/失败日志保存为工件。避免再次使用不具有完整工程依赖的“孤立测试通过”替代集成验收。 |

## 3. 必须满足的底层验收门槛

1. **时钟与来源**：真实7200秒周期连续推进；相同完整外生请求哈希；任意宏边界不得清空仍在执行的任务。不能拼接独立8 GS轨迹作为连续原始Reward。
2. **物理等价**：开启P7阶段记录后，同一动作、同一S、同一请求流的资源任务事件、完成/超时、排队工作和P4原始Reward与不开启时一致；验证CPU/链路守恒。
3. **跨期信用**：任务来自前一周期而在后一周期完成时，不重复计分、不迁移其到达期；阶段记录使用原派单时的S版本；KEEP不得为未执行D提案创造收益。
4. **断点恢复**：存储仅允许完整提交边界；检查点包含活跃请求与未完成阶段、延迟Reward、P7抽样RNG、三个模型及优化器；恢复后后继物理结果和更新符合原不中断运行，不得以丢失P7经验的旧P4恢复来冒充成功。
5. **可复现证据**：实际测试命令、Git SHA、所有原始失败/负例、逐窗Reward数据；不能以13项P8单元测试表示完整系统稳定训练。
6. **训练效率单独验收**：即使前5项正确，也不等于完成5040 GS×5计算预算；目前高负载全事件推进可能很慢。P5未经校准近似不能作为捷径。

## 4. 已执行与未执行的证据，严格区分

- 本地运行：`PYTHONPATH=. pytest -q tests/test_p9_resource_observation.py`，3项通过（CPU前景/背景身份检查）；P8原13项历史本地测试复核为13/13通过。独立模拟的P8状态与P7决策版本/RNG保存恢复检查通过，但不是完整物理事件测试。
- 本地运行：P9新增文件已通过Python语法编译。
- **仍未通过验收：** 本地执行容器无法DNS访问GitHub克隆完整仓库。`tests/test_p9_physical_acceptance.py`、P7实际两宏周期烟测、P0–P9回归以及P9完整物理检查点一致性，需要在完整GitHub工作树运行。只有CI实际完成并留有回执，才能逐项标记通过。
- **不得宣称：** 原始Reward已经收敛、平均E2E达到400 ms、S/D/T已在真实需求上完成5040GS五种子训练，或P5已获得快速安全预测认证。

## 5. 运行方法

```bash
python -m pytest -q tests/test_p9_resource_observation.py tests/test_p9_physical_acceptance.py
python -m pytest -q tests/test_physical_rebuild_production.py tests/test_physical_rebuild_macro_P1.py tests/test_physical_rebuild_P2.py tests/test_physical_rebuild_P3.py tests/test_physical_rebuild_P4.py tests/test_physical_rebuild_P5.py tests/test_p6_joint.py tests/test_p7_online.py tests/test_p8_learning.py
python -m research.PHYSICAL_REBUILD_P7.smoke --output /tmp/P9_P7_SMOKE
```

P9研究分支上的GitHub Actions也会执行这些命令，并保存原始输出；若Actions未运行或测试失败，**底层工程验收仍为未通过**。

## 6. 通过底层验收后的下一阶段：先讨论仿真设计，暂不优化算法

必须暂停D/S/T神经网络和奖励技巧调参，首先依据已完成的静态—动态、S主导、D初始密集部署的历史证据，统一讨论以下真实物理建模问题：

- 32节点/52链路、10服务/28阶段的参数来源与实际有效工作容量；当前仓库`configs/world.json`的CPU总量约366.92（配置单位），不可直接当作此前方案中的7200CU/s。
- 注册/注销/登录/登出和业务到达：2500–4500用户、每2h自相关、昼夜、区域—服务亲和及持续迁移；不能按GS人为切换需求。
- 阶段工作量、数据量、RAM/SSD异构、后台任务与CPU/有线竞争，哪些机制确实让强静态部署的适用范围发生有意义的改变。
- 副本安装是否需要传输、预热与临时双份资源，切换成本与持有成本在7200秒时间尺度的实际单位。
- 静态部署与动态部署的价值空间必须来自可信需求与物理竞争，不通过故意削弱S、强制重新部署或修改Reward来制造效果。

**纪律：未验收完成前不宣称底层已经成功；验收完成后先讨论仿真环境，不直接进入算法优化。**
