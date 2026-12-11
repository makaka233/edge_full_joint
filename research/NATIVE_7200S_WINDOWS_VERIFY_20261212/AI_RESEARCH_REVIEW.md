# Windows 原生运行验证：项目重构第二步

## 结论与身份

**本机 Windows 已能原生编译、加载并执行当前候选的最小连续训练/恢复路径。** 已完成单种子两次各2GS的降载配对；不能据此宣布完整物理验收、D/T长期学习或正式长训就绪。

- 分支：`research/native-7200s-windows-verify-20261212`。
- 起点：`0d495fe137924be7234eca22c7791fe2a7d80be8`；候选备份来源 `2a3575739256f94d1557ee74a075f6ef830e84bd`。
- 实际源码交付 SHA：`c496f9cb302f4f620b56aefa87d54533b20962a8`，已推送并核验远端一致；发布回执在本目录 `PUBLICATION.json`。运行时为上述起点加本轮工作区补丁，实际源码/二进制哈希封存在检查点与构建manifest中，与交付源码相符。
- 用户明确授权现有便携编译器和最小物理验证。本轮没有安装软件、修改系统PATH、升级全局Python或改动Windows设置。
- 历史EXP116身份和原ZIP不变。当前候选完整发布状态仍为 `UNVERIFIED_BACKUP_BLOCKED`。

## 完成的工程工作

| 修改 | 用途与边界 |
|---|---|
| `accelerated/build_native.py`、`native_paths.py` | Windows DLL/EXE构建及路径解析，保留原Linux脚本；新构建目录不覆盖旧日志，全部成功后才提交成功manifest |
| `accelerated/native_api.cpp` | 为既有C接口增加Windows导出声明，未改变接口参数或物理计算 |
| `accelerated/native_bridge.py`、`run_formal.py` | 加载实际DLL并记录实际二进制身份，保留原严格检查点校验 |
| `accelerated/native_exact.cpp` | 修复标量S24分支遗漏已有资源先验，按原BLAS/Python公式补回；11行增量，不改资源/事件/需求/Reward |
| `scripts/preflight_official.py` | Win32内存读取；总量/可用量或来源未知时不宣称就绪；保留Linux cgroup检查 |
| 根入口 `scripts/native_7200s.py` | `--build-dir`在子进程中选择构建，无需修改系统环境；接通Windows预检 |
| 原生CLI相关测试与两份原fixture | 采用平台后缀解析，fixture从原ZIP恢复并按原哈希核对；没有改变已有物理期望值 |
| `scripts/compare_resume.py` | 追加可选完整状态语义比较，不修改训练/保存/恢复实现，不推进仿真 |

以上候选内部路径均相对于 `research/NATIVE_7200S_BACKUP_20261211/source/`。本轮仍未搬迁核心模块或合并配置。

## 必须保留的失败证据：标量推理遗漏先验

首次Windows编译及零到达检查成功，但原接口测试 **31通过、1失败**：同一观测Python资源先验策略选择22，原生标量分支选择30。
独立零GS复验150组输入表明：

- 原生先验开/关动作全部相同：150/150。
- 原生与Python裸网络全部相同：150/150。
- 原生与Python带原先验策略仅33/150相同，117组不一致。
- 首个不一致样本的参考Q差约0.434，不是接近并列导致的小舍入。

原因是原C++的BLAS分支实现了 `s_resource_q_prior`，而标量分支未实现。本机Windows使用标量分支，暴露了这个既有缺陷；Linux标量构建同样受影响，不能称为Windows独有物理错误。
本轮仅按BLAS已有公式在标量分支补回 `log1p` 资源代价项，没有新设计奖励或先验，也没有削弱S来改变研究结论。

首次失败日志 [source_tests_001.log](../../runs/results/NATIVE_7200S_WINDOWS_VERIFY_20261212/source_tests_001.log)、150样本证据 [scalar_prior_readonly.json](../../runs/results/NATIVE_7200S_WINDOWS_VERIFY_20261212/debug/scalar_prior_readonly.json) 均保留。
修复后的原测试与新增开关回归 **33项通过**；原P7/P8源码梯度/Adam、需求、Replay和推理检查均在0物理GS下完成。

## 实际验证结果

环境：Windows 10.0.26300，Python3.11.7、NumPy2.4.6、Torch2.11.0+cpu、SciPy1.17.1、Zig0.13.0/C++17。
最终构建：`runs/results/NATIVE_7200S_WINDOWS_VERIFY_20261212/build_002/`。

| 项目 | 实际结果 |
|---|---|
| 构建及零到达加载 | DLL/EXE成功；守恒与容量误差均0 |
| 根入口/平台测试 | 32项通过 |
| 原源码/需求/学习接口测试 | 33项通过；没有物理推进 |
| 状态比较器负例 | 权重、优化器绑定、Replay、RNG四种改变均被检出 |
| 物理预算 | seed13，连续2GS与分段恢复2GS，共4GS；每GS7200秒 |
| 流量与请求 | `traffic-scale=0.001`、`source-thinning`；每条轨迹319请求（181+138），实际重复执行638请求 |
| 终态 | 两条均DONE，均0超时；每条末时刻14401.50001秒，含原1.50001秒尾窗 |
| 真实更新 | 每条S更新2次；D/T更新均0，未到原更新时点 |
| 实际部署命令 | BOOTSTRAP一次、REDEPLOY一次，393→404副本；不作为T自主决策效果证据 |
| 原始账本 | Reward CSV和工程CSV逐字节相同，未平滑或筛选 |
| 物理状态 | GS1、GS2的physical.bin逐字节相同 |
| 学习状态 | GS1/GS2全部22顶层键精确一致；含5网络、3优化器、6RNG、Replay、需求与账本 |
| 参数绑定 | S/D/T优化器分别绑定12/6/8个对应工作网络参数 |

原始两点Reward为 `-3.2028164245657575`、`-3.286775099645429`，惩罚E2E为311.5420、318.2351ms。
这些来自0.1%流量工程诊断，**不能与正式负载成绩比较，也不能作为达到400ms目标的证据**。
最终守恒误差约3.55e-15、容量误差约5.68e-14，均通过原容差。

检查点在GS边界、最终尾窗之前保存。第2期learner.pt字节不同，仅涉及Torch档案的 `learner/data.pkl` 与 `.data/serialization_id`，其余108个成员一致。
比较器先分别验证原文件SHA，再精确比较恢复值与优化器绑定；结果通过。没有改写文件哈希或关闭原恢复校验来得到一致。
仅排除原有工程记录的峰值RSS字段；本机该字段均为-1（未实现Windows进程峰值RSS），不是0内存。

证据：[完整状态比较](../../runs/results/NATIVE_7200S_WINDOWS_VERIFY_20261212/checkpoint_semantic.json)、[原始字节比较](../../runs/results/NATIVE_7200S_WINDOWS_VERIFY_20261212/checkpoint_byte_comparison.json)、[物理命令](../../runs/results/NATIVE_7200S_WINDOWS_VERIFY_20261212/physical_commands.jsonl)。

## 保护、输出与复现

新结果全部位于 `runs/results/NATIVE_7200S_WINDOWS_VERIFY_20261212/`，旧中断构建和历史日志未覆盖。
1328个既有改动/未跟踪文件完成保护核对，无缺失或非授权变化；344个历史模型的大小/mtime未变（非内容哈希证明）。
新增状态文件路径、大小及SHA见 [model_and_state_manifest.json](../../runs/results/NATIVE_7200S_WINDOWS_VERIFY_20261212/model_and_state_manifest.json)。模型与二进制仅本机保存；原始构建、失败及小型回执随研究分支发布。
原ZIP SHA仍为 `824753587c6e996832cc4a338a361c9e3dc13b482efa650c3641dc37a338c10d`。

统一入口和完整PowerShell命令见 [Windows说明](../../docs/WINDOWS.md)。复查现有结果不新增GS：

```powershell
python -B -X utf8 research/NATIVE_7200S_BACKUP_20261211/source/scripts/compare_resume.py runs/results/NATIVE_7200S_WINDOWS_VERIFY_20261212/continuous runs/results/NATIVE_7200S_WINDOWS_VERIFY_20261212/resumed --seed 13 --checkpoints --output runs/results/NATIVE_7200S_WINDOWS_VERIFY_20261212/checkpoint_semantic_recheck.json
```

仅加载自己生成、可信的Torch检查点。新物理复验必须使用新输出目录，不能覆盖本轮原始记录。

## 尚未通过的门槛与下一步

1. **正式负载资源预检未通过**：当次可用7.76GiB，小于原8GiB阈值，总内存15.64GiB。没有降低正式门槛来宣布READY；降载最小验证不代表正式训练预算可行。
2. 本次GS边界队列为空，不能证明在途请求/严重积压恢复；此项仍需单独小预算状态测试。
3. D/T没有真实梯度更新；单步合成经验比较只证明原更新公式与接口，不证明持续协作或收敛。
4. 完整候选测试集、七类P9/C++事件配对、正式20req/s双种子168/336GS仍未完成。
5. 中文原生文件路径、Linux/Windows或不同编译器检查点互换、Windows峰值内存监测尚未验证。
6. 当前已有可复查的Windows小样本基准。下一批可据此开展低风险模块收拢与配置来源清点；涉及内核/检查点拆分之前，先补跨边界在途状态的配对证据，不混入仿真参数或算法改造。
