# 未覆盖行分解的同信息对照

H8 已看见开发域首两个单日面板至 48 次。全请求时延分别从 1248.78 与 867.98 秒降至 63.94 与 6.58 秒，剩余一次单日过万，早期落后于 H7。旧 H6 训练时的登录观测和行概率与 H8 不同，不能用 H6 线性组直接认定 H8 增益。

本项使用 [H8](H8.md) 的工作量响应、登录观测、业务量积分、需求预测、逐前缀未覆盖行变换、均匀调度、策略梯度和参数更新，保持全部物理约束和统计算法。仅将 3387 参数的 Actor 换成 [COMPACT](COMPACT.md) 共享的 30 参数线性策略。两者共享动态负荷与竞争信息，故该对照只检验状态相关的非线性部署决策层价值。独立种子 192941 从随机初始化开始，验证 1537 个需求网络和优化器状态、全部计数和登录观测及外部请求一致。开发短接口用 192996，与本对照独立。每次 2 个新系统各两条 12 步实际轨迹，均自然结清，1536 次更新、73728 张部署。供给每 2 小时调整，未引入 T 或 S 的学习。保持全部原始失败。程序、数值、观测与物理错误须保留证据并诊断。预估 6–11 秒一次，单个 2.6–4.7 小时，按实测重估。

开发域 dev 0–11 与 24–35 在第 0、48、256、512、1000、1280、1536 次运行单日评估，dev 36–43 在第 512、1000、1536 次运行 28 天评估，每个系统均自然结清。同源同策略随机键，初始动作未强制匹配。末次三个面板分别按全部请求及系统中位数平均时延衡量，H8 需较简单组两项均至少改善 10%，多数系统胜出、全请求相对收益配对重抽 95% 下限为正，无过万和超 900 秒结清，同时报告双方稳定及双方峰值不超过 20 的诊断。不能因少数失稳掩盖应有的正常收益，稳定区的方向与区间必须单列。所有统计和 [H3](H3.md) 平台判别采用原口径，该简单组稀疏网格只作能力对照。单开发种子不作正式独立验收。

```powershell
python -B -m training.deployment study192 plain learn --run plain_interface --seed 192996 --updates 2 --pairs 2 --steps 12 --workers 4
python -B -m training.deployment study192 plain validate --run plain_replay --source plain_interface --first 88 --systems 2 --steps 12 --workers 2 --at 0 2
python -B -m training.deployment study192 plain learn --run h8_linear --seed 192941 --updates 1536 --pairs 2 --steps 12 --workers 4
python -B -m research.REBUILD192.plain_panels --out queue_f
```
