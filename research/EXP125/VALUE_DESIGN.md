# EXP125：D/T 相对价值与内部尺度修复

实现位置为 `edge_joint/core_value.py::FoundationGraphValue/FoundationValue`。旧 `CoreGraphValue/CoreValue` 完整保留，EXP124模型仍按原类读取。EXP125首次失败修复候选也保留为 `FoundationGraphValueV1/FoundationValueV1`。默认v2身份为 `EXP125-value-v2`，不会将v1检查点误读为v2。本文件区分结构正确性与已经学会判断：前者已有零GS测试，后者必须审阅真实历史留出、真实更新频率及物理分叉；不能因归一化有效就直接放行联合训练。

## 同一原始目标、候选无关基线

环境仍为 `R_t=-10 Lbar_t-C_t`，原延迟结算 `rho_t` 不变。调用方传入原单位真实n步目标 `G_t`。本模块不创造未执行动作回报，不修改环境Reward。

首先从当前已知上一期请求集合中分离不可撤销的已发生负担：

```
b(s) = -10 accrued_previous_cohort / (gamma * N_previous_cohort), N>0
b(s) = 0, N=0
```

宏观决策时上一期到达窗口已经关闭，N已知；accrued只含已经发生的停留与已完成时延，不猜未来完成或失败罚值。由于下一次 `rho_t` 本来就含 `-10 Lbar_(t-1)/gamma`，b是其已知组成。使用 `V=b+V_res`、`Q=b+Q_res`、目标 `G_res=G-b` 是代数分解，既不增添奖励也不改变动作排序；D优势仍为原单位 `G-V`。v2的V/KEEP另有无Tanh直接线性状态输入，包含旧布局CPU LP、已知cohort数量/累计停留/累计完成时延、真实CPU/在途/有线剩余工作。只有这些因果可知字段进入该通道。

在残差标准化单位中定义：

```
v(s) = h_V(E(s))
q_KEEP(s) = h_K(E(s))
delta(s,Xc) = f(s,Xc) - f(s,Xold)
q_REDEPLOY(s,Xc) = q_KEEP(s) + delta(s,Xc)
f(s,X) = w_delta^T [ E(s,X), c(s,X) ]
```

`E` 保留已有两轮物理链路、串行阶段、阶段—节点消息传递，只移除最终读出的Tanh；不是新增大型网络。V/KEEP头接收E以及上述22维直接状态输入。`V`、`KEEP`从不读取当期候选。候选与旧布局逐位相同时直接返回零delta，因此两动作相同，前提是冻结物理中同矩阵部署不额外收费。普通不同矩阵使用同一函数相减，允许正负两种偏好，不能用CPU特征直接当作价值标签。

CPU特征 `c(s,X)` 包含已知需求下的最小最大CPU利用率、加入当前已承诺CPU/在途工作后的24秒摊销利用率、均分诊断压力、覆盖缺口、资源占用等10项。最小最大LP沿用历史形式：`sum_n y_kn=w_k`，`sum_k y_kn+b_n <= rho F_n`，未部署位置不分流。`w_k`来自当前已知需求率×阶段工作量，`b_n`只来自已经存在的CPU/在途工作。历史图状态中CPU/20、阶段工作/2、阶段到达率/8可逆还原；新路径优先读取未压缩的精确字段。这里的24秒摊销是价值输入的近似解释，不是改变实际处理器、硬限制动作或宣称未来请求已知。

## 因果PopArt

真实值恢复为 `V=b+mu+sigma*v`、`Q=b+mu+sigma*q`。统计量只由当前已获得的残差目标 `G-b` 更新；线上使用Welford累计均值及方差，`sigma=max(std,1)`。历史留出不进入统计量。

统计量由 `(mu,sigma)` 变为 `(mu',sigma')` 时：

```
w_V' = (sigma/sigma') w_V
b_V' = (sigma b_V + mu - mu') / sigma'
w_K' = (sigma/sigma') w_K
b_K' = (sigma b_K + mu - mu') / sigma'
w_delta' = (sigma/sigma') w_delta
```

delta无bias，故不加入均值偏移。online和target同时精确进行上述变换，保持所有原单位预测不变（浮点误差单测容差6e-5）；它不是把预测凭空改成已观察目标均值。相应head的Adam一、二阶矩按比例与比例平方变换。这里只主张函数输出保持，不主张非线性网络及Adam整个优化轨迹具有重参数化不变性。

以标准化MSE更新 `V` 和实际选择的 `Q`，避免旧原单位Huber在几乎所有大残差上饱和。单一Adam拥有全部共享critic参数，actor参数不归此优化器；记录V/Q共享编码器梯度余弦，梯度裁剪仍明确记录。target权重按原tau进行Polyak更新，统计量保持同步。候选被拒绝时只训练实际KEEP的Q，D候选的真实策略信用由外层驱动保留。

数学依据：[van Hasselt等，Learning values across many orders of magnitude，NeurIPS 2016](https://proceedings.neurips.cc/paper_files/paper/2016/file/5227b6aaf294f5f027273aebf16015f2-Paper.pdf)。本实现采用累计Welford统计，并非声称复现论文全部实验。

## 零GS拟合协议

`python -B -m scripts.exp125_value_fit` 比较旧Tanh、只移除readout Tanh、新相对结构原单位、新相对结构PopArt。B/C两种子各取GS1～252拟合、253～336留出；每组固定512个优化步、每步8个不同样本，同一初始种子和同一批次序列。1008个独立拟合状态被重复呈现4096次，这些是明确的离线优化次数，绝不是新增环境经验。

`python -B -m scripts.exp125_value_fit --stream` 对每个历史job独立随机初始化，严格GS1～336顺序，每8GS只更新一次，共42次。每批先记录尚未见到当前targets的预测，再更新统计量及网络。另报仅利用过去targets的均值预测，避免把学会输出一个常数误当作学会状态价值。

初始B/C数据没有包含A组的−1053级别目标。为覆盖严重积压压力，另行登记 `--pressure` 及 `--pressure --stream`，只使用A两个历史种子，仍为252/84分割、512次拟合与42次stream，不覆盖B/C结果或追加单组优化次数。输出全部在 `runs/results/EXP125/value_fit/`，压力子实验在其 `pressure/` 下。

必须明确：时间留出来自同一历史物理轨迹及不断变化的策略；它不是新的独立需求测试。保存目标是原八步bootstrap目标，并不等于真实无限期回报。只有被选动作有监督标签，不能用factual拟合误差证明delta的反事实排序正确。重复离线拟合通过也不能替代真实42步更新或物理校准。

## 当前验收状态

`tests/test_exp125_value.py` 7项测试通过：CPU下界、KEEP候选隔离、同矩阵精确零差、同副本数关键位置可辨、PopArt原单位输出保持、真实样本更新及完整恢复、非零已知负担与残差统计、v1负面模型身份恢复。测试中人工翻转delta权重仅证明结构允许两种排序，不是物理价值证据。

B/C离线留出V MAE：旧13.073、解除输出Tanh12.779、相对原单位12.405、相对PopArt12.070。改进存在但有限。原更新频率下，PopArt末80样本V MAE分别为B11=8.372、B12=8.134、C11=16.154、C12=15.773；因果历史均值基线分别为8.239、8.136、14.577、15.658。**目前不能证明新critic已可靠利用状态作价值判断，不能凭此放行物理训练。** 压力实验结论以原始结果及主交接为准。

## v2开发复核与仍未解决的问题

首次v1结果全部保留后，检查训练子集发现已知b与A11/A12目标相关系数为0.664/0.823，才实施上述已知负担和直接状态通道。v2沿用相同数据划分、种子、512步预算及42步流协议，分别输出至 `value_fit/v2`、`value_fit/pressure/v2`。这些划分已经见过，**v2结果只能称开发复核，不能重新称独立泛化证据**。

| 历史job | 原Tanh流末80 MAE | v1 PopArt | v2 | 因果历史均值 |
|---|---:|---:|---:|---:|
| A / 20320111 | 37.892 | 25.022 | 24.013 | 37.352 |
| A / 20320112 | 112.776 | 101.321 | 89.653 | 100.141 |
| B / 20320111 | 15.569 | 8.372 | 8.233 | 8.239 |
| B / 20320112 | 15.094 | 8.134 | 8.117 | 8.136 |
| C / 20320111 | 29.959 | 16.154 | 14.541 | 14.577 |
| C / 20320112 | 30.078 | 15.773 | 15.014 | 15.658 |

v2的B/C开发留出MAE=11.682、RMSE=14.599；A压力开发留出MAE=52.849、RMSE=124.930。A最坏目标为−1053，v2预测最低仅−408且仍出现正值+15.98。因此输出单位与结构有修复，压力误差及可靠候选排序仍未通过；没有理由据此启动正式联合训练。B的流误差几乎等于常数历史均值，不能把它写成学会有效空间价值。

另一个已量化的训练信号问题：旧B11/B12的n步目标方差97.25%/91.93%，C11/C12的89.96%/78.80%，仅由8GS更新块内剩余backup步数解释。原target bootstrap全程仅约−1.24～+0.20。这不说明标准n步方法数学错误，而说明旧输出尺度与target传播尚未建立长期基线，使大部分监督差异成为1～8步期限差。拟合这些旧target不能证明已经学会完整168GS价值，也不能靠加入“块内位置”来伪造长期价值学习成功。

已从每个历史168GS完整世界（含原末端结算的rho）反向计算 `G_t^MC=sum_{j=t}^{167} gamma^(j-t) rho_j`，没有跨两个世界拼接。归档n步目标可以由原rho和原target bootstrap逐项重建，最大误差2.28e-13。它们与事后已知完整factual回报的平均绝对差分别为A11=424.90、A12=855.77、B11=203.01、B12=192.93、C11=342.26、C12=328.27原Reward单位。这表明它们是受旧bootstrap影响的有限步近似，不能称长期真值。完整MC来自历史中不断变化的联合行为策略，亦不是冻结策略反事实Q标签；本轮没有用这些MC标签拟合新网络，**不能据未训练的MC误差宣称网络表达容量不足**。后续应针对目标传播与真实更新能力做隔离验证，本轮不擅调tau或追加训练预算。

可复现：

```
python -B -m pytest tests/test_exp125_value.py -q
python -B -m scripts.exp125_value_fit
python -B -m scripts.exp125_value_fit --stream
python -B -m scripts.exp125_value_fit --pressure
python -B -m scripts.exp125_value_fit --pressure --stream
python -B -m scripts.exp125_value_fit --v2 --variant relative_popart
python -B -m scripts.exp125_value_fit --v2 --stream
python -B -m scripts.exp125_value_fit --pressure --v2 --variant relative_popart
python -B -m scripts.exp125_value_fit --pressure --v2 --stream
python -B -m scripts.exp125_value_fit --audit-targets
python -B -m scripts.exp125_value_fit --plot
```

已存在拟合/stream结果默认不覆盖；复现实验请增加 `--output runs/results/EXP125/value_fit_reproduction1`，指定明确的新身份，不能删除失败结果。所有过程新增物理GS=0；这些拟合得到的权重只是审计模型，不是已验证的在线D/T策略，不作为随机初始化正式训练的成熟权重来源。
