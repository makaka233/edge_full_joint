# REBUILD205-B · 建模、证据边界及复算

[整版预登记](B_PROTOCOL.md) · [复原 A 版](B_REPLAY.md) · [B 版候选诊断](B_ATTRIBUTION.md) · [共同排序和组合干预](B_CROSS.md)

## 改变的量和不能独立归因的量

版本 f4d1d31d56ab917eaab866dac437adc8902bb961 含单独的 world205b 及物理入口。保留 A 的事件引擎和 [原设备范围与时钟](METHOD.md)。计算仍为一个节点级可分算力池，无显式物理核、线程、单任务上限或固定并发数量。终端仅发生一次外生上传。接入后按有向路径共享真实带宽，跨节点阶段量只串行化一次。旧请求保护已分派阶段，同一系统继续运行到自然结清。没有回传、部署传输、额外等待、内存排队、缓存管理或仿真器规定的切分点。V1 保留，不接入学习和旧权重。

* 两项本机归一化锚点仍为 547.7695 GFLOP/s 与 7.47635 GB/s，来自 [原始操作测量](../../runs/results/REBUILD205/ref1/anchor.json)。[HPC Systems 报告第 7、10 页](https://global.hpc.co.jp/assets/pdf/processor_benchmark_report.pdf#page=7) 的同平台 HPL 首行及 STREAM Triad 分别为 (2559.1,3923.4,6601.6) 和 (283,332.6,674.8)。各自除以第二项，再共用同一均匀分位在对数比例上分段线性插值。只使用相对跨度。服务器基准与边缘设备、HPL 与本机矩阵乘、STREAM 与本机顺序读并不等价。独立的跨边缘设备绝对标定尚缺。两项插值严格同向，故标称独占节点时长对所有阶段同序。设备供给随时间变化后再统计各阶段最快主机是否一致。这是共同排序压力测试，不能以三台设备证明所有设备应同序。
* 每系统 8–16 个独立业务，长度 2–5，每个业务有独立订阅、活动、规模、计算和资源向量，但共用一族数据处理代数。不能据此声称已覆盖多种实测软件栈。每业务目录 100 万至 1000 万记录，基础字段维数和阶段表示维数分别从 256/512/768/1024/1536 抽取。[Faiss 索引说明](https://github.com/facebookresearch/faiss/wiki/Faiss-indexes) 支持原始浮点向量 4d 字节的换算，不保证此处记录数、热集、访问次数或业务频率。
* 业务行数基数为 2 的 10–14 次幂间对数均匀，阶段行数 n 乘对数标准差 0.48 的因子向上取整。每个阶段的 d 维表示有 4nd 字节，末阶段没有回传。字段数 m 为两类维度分别按同一业务内 Dirichlet(1.6) 份额取整并相加。工作集为 0.25 GiB 加目录记录数乘 4m 字节，私有 SSD 为其 1–4 倍。驻留常量与放大比均为抽象假设。访问记录数为 n 乘 1–16 的离散随机扩展，至多访问整份目录。算术操作量 2nd²p，p 为 1 至业务深度的变换次数，业务深度 1–8。访问量包括读取记录和阶段输入输出两份表示。运算与访问依序计为 O/P + M/B，逻辑运算规模因子与实际边界字节扰动相乘的细节见引擎。上传对象与中间表示的精确相关性仍属假设。
* 规划人口先从每区 300–3000 名候选用户开始。按订阅、活动及参考独占时间计算预计工作，再取 min(1, 0.775 × 节点数 × 规划比例 / 预计工作)，缩放人口后四舍五入，最少一人。相对 A 取消了缩放后每区仍至少 300 的下限，避免大事务下人口下限破坏供需核算。规划比例在 40%–60% 独立抽取。未按真实实现的到达、拥塞或时延筛选。与 A 同编号具有相同主机资源、拓扑等，但业务和用户可变，不能用 A 到 B 的均值差归因给任一因素。

## 数学口径

固定活跃任务，节点 j 以连续份额最小化 Σ w_i/f_i，Σ f_i≤F_j。正剩余量的最优解为 F_j√w_i/Σ√w。固定路径通信最小化 Σ D_i/b_i，在每条有向资源上总带宽不超过当期供给。正流的解为 b_i=√(D_i/Σ_{e∈P_i}λ_e)。两者只保证当次静态子问题。S 按当前活跃负荷和剩余阶段成本逐阶段重算，不是未来已知的全局最优卸载。服务整体部署仅在入口决定副本。所有物理方法均计上传、计算与有线，整版负例也结清。

乐观界只用于排除过强结论。对阶段 i 的每单位规模，记到达时刻的最快独占时间为 m_i(a)，主机满份额工作为 τ_ij。账本的 floor 扣掉上传，是全部实际工作按 m_i(a) 所计的和。这并非有效下界，因为供给后来会变化。将每节点每秒能消化的这些单位放宽为 K_j(t)=F_j(t) max_i[max_a m_i(a)/τ_ij]。即使可以瞬时迁移，工作量积分也不能超过各节点忙时按 K 加权的和。对按登记定义稳定的目标，可额外提供最后供给下的 900 秒，按 K 倒序填满这些可用节点秒。去掉未来因果、路径、排队和部署约束后，所得节点忙时仍不超过实际所有请求的计算驻留。加上传并与全期间最快主机界逐系统取大，得到乐观下界。它不是可执行解。

候选池的留出最低成本是完美选中已生成候选才可达的事后值。原组合方法成本减其池内最低值为选错代价。再把原交换、多节点增删依次纳入集合，最低值各自的下降为该顺序下的候选覆盖贡献。这三项严格相加，但与完整可行空间的未知最优仍有差距。计数分布距离为两矩阵的实际阶段×节点分派次数之差的绝对值之和除以两倍阶段总次数。它不能定位同一请求的决策轨迹。近优均相对于该起点已经看到的候选。

## 复算

从根目录执行。首次准备事件库见 METHOD.md。保留原始结果，用未占用的新标签复算。克隆脚本默认从原 panelA 取原始记录。模拟入口虽在 training 包内，未构造学习器。

```powershell
$env:OPENBLAS_NUM_THREADS=1
$env:MKL_NUM_THREADS=1
$env:OMP_NUM_THREADS=1
python -B -m simulation.replay205b build
python -B -m unittest discover -s tests -p 'test_physical205*.py' -v
python -B -m simulation.replay205b replayB2
python -B -m simulation.audit_replay205b replayB2
python -B -m simulation.support205b replayB2
python -B -m simulation.equivalence205b panelA replayB2
python -B -m training.physical205b --label panelB2 --jobs 5
python -B -m simulation.audit205b panelB2
python -B -m simulation.substitution205 panelB2
python -B -m simulation.value205b panelB2
python -B -m simulation.matched205b panelB2 matchedB2
python -B -m simulation.audit_replay205b matchedB2
python -B -m simulation.support205b matchedB2
python -B -m simulation.equivalence205b panelB2 matchedB2
python -B -m simulation.cross205b panelB2 matchedB2 crossB2
```
