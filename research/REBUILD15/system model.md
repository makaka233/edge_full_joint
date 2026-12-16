# III. 系统模型与问题构建 / System Model and Problem Formulation

[中文版](#zh) · [English version](#en) · [参考文献 / References](#refs) · [版本说明 / Version notes](AI_RESEARCH_REVIEW.md)

> REBUILD15 · 论文第三节草案。两版共用表号与式号。本文定义拟研究的系统。硬件配额、模型规格、业务强度与性能参数仍需联合标定，现有仿真器尚未实现这一版本。
>
> REBUILD15 · Manuscript draft, Section III. Both versions use the same table and equation numbers. This section specifies the proposed system. Hardware budgets, model profiles, workload intensities and performance parameters await joint calibration. The existing simulator predates this specification.

<a id="zh"></a>

## III. 系统模型与问题构建

本文研究城市边缘网络中本地大模型业务的部署与逐阶段调度。不同业务可以调用同一推理模块。共享副本能够节省部署资源，也会使不同业务在同一节点竞争计算能力。分散部署可以缓解局部计算压力，却可能使请求携带的图像或中间特征经过多条有线链路。本文以请求从到达到末阶段计算完成的时间衡量服务性能，研究在未来需求未知时如何协调上述决策。

### A. 网络与时间尺度

将边缘网络表示为有向图 $G=(\mathcal V,\mathcal E)$。居民区、办公区、商业区和交通区各设 8 个接入点，每个接入点对应一个边缘节点。全网共有 32 个节点和 104 条有向链路。用 $i,j\in\mathcal V$ 标识节点，$e\in\mathcal E$ 标识有向链路。节点 $i$ 的无线接入容量为 $W_i=300$ Mbit/s，链路 $e$ 的可用带宽为 $B_e>0$ Mbit/s。相反方向的链路分别计量。由 $i$ 至 $j$ 的预设有序路径记作 $P_{ij}$，规定 $P_{ii}=\varnothing$。定义

$$
g_{ij}=\sum_{e\in P_{ij}}\frac{1}{B_e},\qquad
T^0_{ij}(d)=d\,g_{ij}.
\tag{1}
$$

其中 $d$ 为数据量，单位为 Mbit。每一跳完整接收后才开始下一跳，因此无竞争传输时间等于各跳串行化时间之和。式 (1) 不包含无线接入。接入点至首个执行节点的有线段可以跨越多跳。

物理时间 $t$ 连续，以秒计。部署时刻为 $t_k=k\Delta$，其中 $k=0,1,\ldots$，$\Delta=7200$ s。阶段派发和资源重分配均由离散事件触发。部署周期只规定何时允许改变布局。它不改变事件时间、资源分配精度或未完成工作量。

**表 III-1　主要符号与量纲**

| 符号 | 定义 | 单位或取值 |
|---|---|---|
| $s,\ell,L_s$ | 业务、链内位置、该链长度 | 正整数 |
| $f,\phi(s,\ell)$ | 子服务、调用位置至子服务的映射 | F1–F13 |
| $M_i,Z_i$ | 节点可用于本系统的 RAM、SSD 配额 | GiB |
| $m_f,z_f$ | 一个常驻副本的 RAM、SSD 需求 | GiB |
| $d_{s\ell},\tau_{s\ell i}$ | 阶段输入量、在节点 $i$ 上独占执行所需的时间 | Mbit、s |
| $x^k_{fi},y_{q\ell i}$ | 副本部署指示量、实际派发指示量 | 0 或 1 |
| $q,s_q,a_q$ | 请求、所属业务、接入节点 | 标识符 |
| $A_q,C_q,D_q$ | 请求到达时刻、完成时刻、完成时延 | s |
| $b_h,r_h$ | 传输作业剩余数据量、计算作业剩余独占时间 | Mbit、s |
| $H,N_H,D_H$ | 计分窗口长度、计分请求数、累计完成时延 | s、次、s |

### B. 业务链与共享子服务

业务集合为 $\mathcal S=\{1,\ldots,9\}$，独立部署的子服务集合为 $\mathcal F=\{\mathrm{F1},\ldots,\mathrm{F13}\}$。业务 $s$ 是有序的串行调用链。定义调用位置集合及其映射

$$
\mathcal L=\{(s,\ell):s\in\mathcal S,\ 1\le\ell\le L_s\},\qquad
\phi:\mathcal L\longrightarrow\mathcal F,\qquad
\mathcal L_f=\{(s,\ell)\in\mathcal L:\phi(s,\ell)=f\}.
\tag{2}
$$

**表 III-2　业务、执行顺序及接口语义**

| 业务 | 来源与任务 | 调用链 | 依次传给后继阶段的内容 |
|---|---|---|---|
| S1 | 用户文本助手 | F1 | 单阶段，直接生成答复 |
| S2 | 用户语音助手 | F2 → F1 | 转写文本与指令 |
| S3 | 用户图像问答 | F3 → F4 | 视觉嵌入、网格信息与问题 |
| S4 | 用户文档理解 | F5 → F6 → F7 | 规范化页面与指令 → 视觉嵌入、网格信息与指令 |
| S5 | 企业知识问答 | F8 → F9 → F10 | 查询向量与原问题 → 检索片段与原问题 |
| S6 | 城市场景问答 | F11 → F12 → F10 | 场景描述向量与问题 → 地理语义文本与问题 |
| S7 | 摄像设备场景摘要 | F3 → F4 | 单帧视觉嵌入、网格信息与摘要指令 |
| S8 | 交通设备道路分析 | F6 → F7 | 单帧视觉嵌入、网格信息与结构化提取指令 |
| S9 | 传感设备状态解释 | F13 → F1 | 工况特征及解释指令 |

F1 为文本语言模型，F2 为语音识别。F3/F4、F6/F7 分别是两套视觉语言模型的视觉编码器与对应语言推理模块。F5 解析文档并规范化页面。F8 和 F9 分别执行文本向量化和企业知识检索。F11 和 F12 分别提取场景特征和检索地理语义信息。F10 为两条检索链提供语言生成。F13 提取传感信号特征。视觉编码与语言推理的划分参考 [1](#ref1)、[2](#ref2)，检索与生成的划分参考 [3](#ref3)。同一次语言推理中的预填充与解码合并为一次调用。

表 III-2 给出 $\sum_s L_s=20$ 个调用位置，涉及 13 个部署对象。F1、F3、F4、F6、F7、F10 由多类业务共享。共享要求模型权重或索引版本、量化方式、接口和运行配置兼容。以 S3 和 S7 为例，两者可以调用同一 F3 副本，每个请求仍需独立完成视觉编码。共享只合并常驻资源计量，所有调用分别消耗计算与传输资源。

### C. 异构资源与参数化

节点 $i$ 的 $M_i,Z_i$ 表示分给本系统的静态可用额度，均不超过宿主机扣除平台开销后的可用容量。$m_f$ 按指定运行配置的常驻内存和工作空间预算计量，$z_f$ 按运行该副本实际需要在本地保留的模型、索引及必要文件计量。相同副本只计一次。模型文件大小不能直接替代运行内存，未参与服务的数据也不计入副本。并发请求共享预先核定的副本预算。该抽象的适用范围取决于标定时所覆盖的并发与上下文长度。

以 $\boldsymbol{\tau}=(\tau_{s\ell i})_{(s,\ell)\in\mathcal L,i\in\mathcal V}$ 表示 $20\times32$ 的独占执行时间矩阵。每个节点提供一个归一化计算资源池。$\tau_{s\ell i}>0$ 已包含节点性能，不再除以额外算力参数。相同子服务的调用可以具有不同的输入长度、图像尺寸和生成长度。对于语言推理，可按 [4](#ref4) 区分预填充与解码，在缺少整段实测时用下式估算

$$
\tau_{s\ell i}\simeq
\frac{n^{\mathrm{in}}_{s\ell}}{v^{\mathrm{pre}}_{s\ell i}}
+\frac{\max(n^{\mathrm{out}}_{s\ell}-1,0)}{v^{\mathrm{dec}}_{s\ell i}}.
\tag{3}
$$

$n^{\mathrm{in}}$ 为输入词元数，含实际进入语言模型的视觉词元，$n^{\mathrm{out}}\ge1$ 为生成词元数。吞吐率 $v^{\mathrm{pre}},v^{\mathrm{dec}}$ 以词元/s 计，分别对应生成首个词元为止的预填充和其余自回归步骤。采用其他首词元计时口径时须相应修正。编码、检索等调用直接使用对应负载下的单次耗时。式 (3) 供离线标定使用，仿真不逐词元推进。

$d_{s1}$ 同时是无线上传量和首段有线输入量。对 $\ell>1$，$d_{s\ell}$ 为前一阶段输出并传给本阶段的完整消息，含必要的原问题、指令和元数据。对于一幅经过尺寸对齐的静态图像，若采用合并后的稠密视觉嵌入作为接口，则

$$
n_{\mathrm{vis}}=\frac{h}{p m}\frac{w}{p m},\qquad
d_{\mathrm{vis}}=\frac{n_{\mathrm{vis}}\,d_{\mathrm{emb}}\,b_{\mathrm{el}}+b_{\mathrm{aux}}}{10^6}.
\tag{4}
$$

$h,w$ 是预处理后的像素尺寸，均为图块边长 $p$ 与每轴合并倍率 $m$ 之积的整数倍。$d_{\mathrm{emb}}$ 是输出维数，$b_{\mathrm{el}}$ 是每元素位数，$b_{\mathrm{aux}}$ 是随附信息的总位数。例如，候选 Qwen2.5-VL 两种规格均取 $p=14,m=2$，输出维数分别为 2048 和 3584 [5](#ref5)、[6](#ref6)。若 $h=672,w=952$，则有 816 个视觉词元。采用 16 位表示时，仅嵌入分别为 26.738688 和 46.792704 Mbit。该算例说明接口如何决定通信量，未指定业务平均负载。

### D. 有限需求源与实际到达

系统以 3500 名用户为基准，人数在 2500 至 4500 之间变化，另有 460 台独立设备。用户接入期间和设备运行期间接入点固定。令 $r(u)$ 为来源 $u$ 所在区域，$I_u(t)$ 表示该来源当前具备发起请求的资格。对用户，资格要求在网且活跃。设备只产生其对应的业务。区域人口、活跃程度、业务偏好与设备频率受持续性短期波动和长期变化影响。将这些外生过程及其演化状态记为 $\Xi(t)$，其演化不读取系统动作或队列。

长期变化与短期波动由两个独立的指数间隔时钟触发，分别影响一个或多个区域。令 $R(a,l)$ 表示历时 $a$、过渡长度 $l\ge0$ 的线性斜坡。当 $a<0$ 时取 0，当 $a\ge l$ 时取 1，其余情形取 $a/l$。一个区域变量的长期水平从上一次变化时刻 $t_{\mathrm{base}}$ 的水平 $\xi_0$ 过渡至目标 $\xi_*$，过渡长度为 $l_0$。对仍活跃的短期波动按开始时刻的先后编号。第 $j$ 个波动自 $t_j^{\mathrm{p}}$ 开始，目标为 $\xi_j^*$，上升结束、回落开始与结束的相对时刻满足 $0\le l_j\le h_j\le L_j^{\mathrm{p}}$。令 $a_j=t-t_j^{\mathrm{p}}$，则

$$
\begin{aligned}
\xi^{(0)}(t)&=\xi_0+(\xi_*-\xi_0)R(t-t_{\mathrm{base}},l_0),\\
\omega_j(t)&=R(a_j,l_j)\big[1-R(a_j-h_j,L_j^{\mathrm{p}}-h_j)\big],\\
\xi^{(j)}(t)&=(1-\omega_j(t))\xi^{(j-1)}(t)+\omega_j(t)\xi_j^*.
\end{aligned}
$$

最后一次混合给出当前水平。每次长期更新从当时的长期水平重新开始。区域偏好向量的分量共用同一混合权重，故两个概率向量的凸组合仍为概率向量。波动结束后其影响消失，长期水平继续演化。事件间隔、幅度和机会率均须与新业务目录联合核定。

给定外生路径，来源的业务机会按条件泊松过程产生。设 $\nu_u(t)$ 为有资格时的机会率，$p_{us}(t)$ 为一次机会选择业务 $s$ 的概率，满足 $\sum_s p_{us}(t)=1$。用户采用所在区域的六类业务偏好，设备采用对应业务的单位概率。令 $J_u^{\mathrm{pre}}(t)$ 表示在本次机会之前、同刻完成事件处理之后来源是否仍有未完成请求。实际到达的条件强度为

$$
\lambda_{us}(t)=I_u(t)\,[1-J_u^{\mathrm{pre}}(t)]\,\nu_u(t)\,p_{us}(t),\qquad
\lambda_s(t)=\sum_u\lambda_{us}(t).
\tag{5}
$$

每个来源至多有一个未完成请求。忙时机会不产生请求，也不排队。来源离开后，已发出的请求继续执行。在持续活跃、机会率恒为 $\nu$ 且循环均值存在的特例下，每次循环包含平均 $1/\nu$ 的空闲时间和平均 $\bar D_u$ 的请求完成时延。以循环数除以总历时可得

$$
\bar\lambda_u=\frac{1}{1/\nu+\bar D_u}.
\tag{6}
$$

式 (6) 解释了策略如何通过完成时间改变实际请求量。动态场景采用式 (5)，不能把式 (6) 逐时刻代入。比较策略时可共享外生路径和机会，但需分别记录实际到达数与吞吐。

### E. 部署可行域与逐阶段调度

记 $X^k=(x^k_{fi})$ 为第 $k$ 次决策产生的 $13\times32$ 二值矩阵。可行域为

$$
\begin{aligned}
\mathcal X=\bigg\{X\in\{0,1\}^{13\times32}:\quad
&\sum_{i\in\mathcal V}x_{fi}\ge1 &&\forall f\in\mathcal F,\\
&\sum_{f\in\mathcal F}m_fx_{fi}\le M_i &&\forall i\in\mathcal V,\\
&\sum_{f\in\mathcal F}z_fx_{fi}\le Z_i &&\forall i\in\mathcal V
\bigg\}.
\end{aligned}
\tag{7}
$$

二值性保证同一节点对同一子服务至多部署一份。覆盖约束保证每个调用至少有一个可选节点。容量约束仅对独立副本求和，RAM 和 SSD 必须分别满足。部署不预留计算份额。标定须验证 $\mathcal X\ne\varnothing$。总量充足仍可能因单节点容量组合而无法覆盖。

令 $\sigma_{q\ell}$ 为请求 $q$ 的第 $\ell$ 次派发时刻，$X[\sigma_{q\ell}]$ 为按事件顺序在该次派发时生效的矩阵，$v_{q\ell}$ 为所选节点，$v_{q0}=a_q$。于是

$$
y_{q\ell i}=\mathbf{1}\{v_{q\ell}=i\},\qquad
\sum_i y_{q\ell i}=1,\qquad
y_{q\ell i}\le x_{\phi(s_q,\ell),i}[\sigma_{q\ell}].
\tag{8}
$$

首次部署在首批到达前生效。周期边界先处理此前已提交的资源完成事件及其触发的派发，再部署，最后处理恰在边界到达的新请求。已派发阶段保留原目标、路径和剩余工作。尚未派发的阶段在就绪时读取当时的布局。式 (7) 约束当前可接收新调用的副本，不追计旧布局下在途任务的额外常驻开销。这一边界抽象不包含迁移、冷启动或中断。

### F. 连续时间资源共享

令 $\mathcal U_i,\mathcal B_e,\mathcal C_i$ 分别为接入点 $i$ 的上传集合、链路 $e$ 的传输集合和节点 $i$ 的计算集合。以下速率在相应资源加入或完成作业时重新计算，仅对非空集合定义。

**1）无线接入。** 对 $h\in\mathcal U_i$，均分给出

$$
u_h=\frac{W_i}{|\mathcal U_i|}.
\tag{9}
$$

无线速率由当前上传数决定，不作为控制变量。

**2）有线共享。** 对链路 $e$ 上剩余数据量为 $b_h>0$ 的作业，考虑固定速率下的局部问题

$$
\min_{\beta_h>0}\ \sum_{h\in\mathcal B_e}\frac{b_h}{\beta_h}
\quad\text{s.t.}\quad\sum_{h\in\mathcal B_e}\beta_h\le B_e.
\tag{10}
$$

每项随速率严格递减且严格凸，因此最优时带宽用满。设容量乘子为 $\mu$，一阶条件 $-b_h/\beta_h^2+\mu=0$ 给出 $\beta_h=\sqrt{b_h/\mu}$。代回容量等式可得

$$
\beta_h=B_e\frac{\sqrt{b_h}}{\sum_{j\in\mathcal B_e}\sqrt{b_j}}.
\tag{11}
$$

式 (10) 解释当次分配的平方根权重。后续作业加入或完成会触发重算，该推导不保证全网端到端最优。

**3）计算共享。** 作业 $h$ 进入节点 $i$ 时，剩余独占时间初始化为 $r_h=\tau_{s\ell i}$。本文采用原剩余工作量权重的时间形式，以节点上全目录的最小独占时间为参考。这是异构矩阵下的建模约定，需在标定中复核。

$$
r_i^{\mathrm{ref}}=\min_{(s,\ell)\in\mathcal L}\tau_{s\ell i},\qquad
w_h=\frac{1}{1+r_h/r_i^{\mathrm{ref}}},\qquad
\alpha_h=\frac{w_h}{\sum_{j\in\mathcal C_i}w_j}.
\tag{12}
$$

若独占时间可分解为工作量 $c_{s\ell}$ 除以节点速度 $F_i$，则剩余工作量 $c_h^{\mathrm{rem}}=F_i r_h$，且 $F_i r_i^{\mathrm{ref}}=\min_{s,\ell}c_{s\ell}$。故式 (12) 中的比值恰为原剩余工作量与参考工作量之比。一般异构矩阵无需该可分解性。$\sum_h\alpha_h=1$ 保证单池守恒。

**4）事件推进。** 对任一资源上的作业，取 $(z_h^{\mathrm{rem}},v_h)$ 为 $(b_h,u_h)$、$(b_h,\beta_h)$ 或 $(r_h,\alpha_h)$。在未发生本地事件的时间段内，速率保持不变。资源自身的下一预计完成间隔和经过 $\delta$ 秒后的剩余量满足

$$
\delta_{\mathrm{fin}}=\min_h\frac{z_h^{\mathrm{rem}}}{v_h},\qquad
z_h^{\mathrm{rem}}(t+\delta)=
\big[z_h^{\mathrm{rem}}(t)-v_h\delta\big]_+,\quad
0\le\delta\le\delta_{\mathrm{fin}}.
\tag{13}
$$

$[x]_+=\max(x,0)$。若新作业先到，则先按原速率结算至到达时刻，再更新作业集合及速率。后到作业由此影响先到作业未来的完成时间。计算权重在事件间保持不变。

### G. 请求完成时延与调度规则

对作业 $h$，令 $a_h^{\mathrm{op}}$ 为进入当前资源的时刻，$z_h^0$ 为初始需求，$v_h(t)$ 为式 (9)、(11) 或 (12) 给出的分段常数速率。其真实历时为

$$
T_h=\inf\left\{d\ge0:\int_{a_h^{\mathrm{op}}}^{a_h^{\mathrm{op}}+d}v_h(t)\,\mathrm dt\ge z_h^0\right\}.
\tag{14}
$$

用 $U_q$ 表示无线历时，$T_{q\ell e}$ 表示该次派发在链路 $e$ 上的历时，$K_{q\ell}$ 表示计算历时，$P_{q\ell}=P_{v_{q,\ell-1},v_{q\ell}}$。记 $C_{q\ell}$ 为阶段完成时刻。按串行执行顺序有

$$
\begin{aligned}
\sigma_{q1}&=A_q+U_q,\qquad
\sigma_{q,\ell+1}=C_{q\ell}\quad(\ell<L_{s_q}),\\
C_{q\ell}&=\sigma_{q\ell}+\sum_{e\in P_{q\ell}}T_{q\ell e}+K_{q\ell},\\
D_q&=C_q-A_q=U_q+
\underbrace{\sum_{e\in P_{q1}}T_{q1e}}_{\text{access to first host}}
+\underbrace{\sum_{\ell=2}^{L_{s_q}}\sum_{e\in P_{q\ell}}T_{q\ell e}}_{\text{between stages}}
+\sum_{\ell=1}^{L_{s_q}}K_{q\ell}.
\end{aligned}
\tag{15}
$$

其中 $C_q=C_{q,L_{s_q}}$。空路径或空求和贡献为零。末阶段计算结束即完成，无额外下行。竞争已包含在式 (14) 中，无需重复加入等待项。给定实际执行节点，由各速率的容量上界可得

$$
D_q\ge \frac{d_{s_q1}}{W_{a_q}}+
\sum_{\ell=1}^{L_{s_q}}
\left(d_{s_q\ell}g_{v_{q,\ell-1},v_{q\ell}}+\tau_{s_q\ell v_{q\ell}}\right).
\tag{16}
$$

该下界以给定执行路径为条件。改变部署或调度会同时改变路径、独占时间及其他请求的资源竞争，因而不能用单条路径下界替代系统最优值。

为单独识别部署的作用，先固定调度规则。令 $s=s_q$，$a=v_{q,\ell-1}$，$\mathcal H_\ell=\{i:x_{\phi(s,\ell),i}[\sigma_{q\ell}]=1\}$。以同一布局计算下一阶段的可选集。记 $R_i=\sum_{h\in\mathcal C_i}r_h$，$n_{ai}=\sum_{e\in P_{ai}}|\mathcal B_e|$。定义

$$
\begin{aligned}
V^+_\ell(i)&=
\begin{cases}
\min_{j\in\mathcal H_{\ell+1}}
\big(d_{s,\ell+1}g_{ij}+\tau_{s,\ell+1,j}\big),&\ell<L_s,\\
0,&\ell=L_s,
\end{cases}\\
v_{q\ell}&=\arg\min_{i\in\mathcal H_\ell}
\left[R_i+\tau_{s\ell i}+d_{s\ell}g_{ai}(1+0.06n_{ai})+0.45V^+_\ell(i)\right].
\end{aligned}
\tag{17}
$$

同分时选择编号最小的节点。式 (17) 将原固定 S 的计算项换算为独占秒数，保留既有系数。前瞻项只使用当前布局，不预订下一阶段节点。该评分仅用于选址，真实历时由式 (14) 决定。

### H. 系统状态与可观测信息

令 $\mathsf{S}(t)$ 包含时钟、外生需求的演化状态、来源资格与忙闲状态、当前布局、全部未完成请求的链位置及目标、路径进度、各资源上的剩余量和当前分配速率。还须保留决定后续事件的剩余时钟、同刻事件顺序、历史统计缓冲区和计分归属。给定这些充分信息及当前动作，未来演化只依赖当前状态和后续随机创新。该扩充状态可在事件时刻构成受控马尔科夫过程。仅知道剩余工作量通常不够，因为事件间使用上次分配的速率。

部署策略只能获得观测 $O_k$。令 $\mathcal I$ 为决策前一个已结束的 900 s 区间，$N_{is}(\mathcal I)$ 为该区间接入点 $i$ 的业务 $s$ 实际到达数，$Q_{is}(t)$ 为相应在途数。对最近 24 个区间分别记录

$$
\widehat\lambda_{is}(\mathcal I)=\frac{N_{is}(\mathcal I)}{900},\qquad
\overline Q_{is}(\mathcal I)=\frac{1}{900}\int_{\mathcal I}Q_{is}(t)\,\mathrm dt.
\tag{18}
$$

观测还含上一布局、节点剩余计算时间总量 $R_i$、已派发且尚未到达该节点的独占时间之和，以及各链路剩余量除以带宽。拓扑、目录和静态配额为已知参数。缺失历史与真实零值分开。策略无法读取未来请求、隐含变化目标或随机过程的内部时钟。相同观测可能对应不同的剩余变化时长和不同的来源状态，因此部署问题按部分可观测序贯决策处理。

### I. 计分口径与随机优化问题

从空系统开始，取 $H=K\Delta$，其中 $K$ 为正整数。对策略 $\pi$，计分集合为 $\mathcal A_H=\{q:0\le A_q<H\}$，$N_H=|\mathcal A_H|$，$D_H=\sum_{q\in\mathcal A_H}D_q$。令 $T_H=\max(\{H\}\cup\{C_q:q\in\mathcal A_H\})$。在 $[H,T_H)$ 继续生成需求、分配资源并按相同规则决策，直至所有计分请求完成。尾段新请求参与竞争，只有窗口内到达的请求计入 $N_H,D_H$。

定义计分在途数 $Q_H(t)=\sum_{q\in\mathcal A_H}\mathbf{1}\{A_q\le t<C_q\}$。对每个请求积分其在途指示函数，再交换有限求和与积分次序，可得

$$
\begin{aligned}
\int_0^t Q_H(u)\,\mathrm du
&=\sum_{q\in\mathcal A_H:C_q\le t}D_q+
\sum_{q\in\mathcal A_H:A_q\le t<C_q}(t-A_q),\\
D_H&=\int_0^{T_H} Q_H(t)\,\mathrm dt
=\sum_{k:t_k<T_H}\int_{t_k}^{\min(t_{k+1},T_H)}Q_H(t)\,\mathrm dt.
\end{aligned}
\tag{19}
$$

第一式保留边界时尚未完成请求的年龄。第二式给出无折扣的跨周期可加成本。只累计本周期完成的请求会遗漏在途代价。提前停止时，已累计面积与未完成数仅是暂定统计量。

令 $\pi_D$ 为基于可用观测历史选择单张可行矩阵的部署策略，$\pi_S$ 为阶段就绪时选择执行节点的调度策略。$\Pi_{\mathrm{causal}}$ 表示只利用决策时可用信息的策略集合。对满足 $0<\mathbb E_\pi[N_H]<\infty$、$\mathbb E_\pi[D_H]<\infty$ 且计分请求几乎必然结清的策略，定义

$$
\begin{aligned}
\mathrm{(P1)}\quad
\inf_{\pi=(\pi_D,\pi_S)\in\Pi_{\mathrm{causal}}}\quad
&J(\pi)=\frac{\mathbb E_\pi[D_H]}{\mathbb E_\pi[N_H]}\\
\text{s.t.}\quad &X^k\in\mathcal X \quad(t_k<T_H),\\
&\sum_i y_{q\ell i}=1,\quad y_{q\ell i}\in\{0,1\},\quad
y_{q\ell i}\le x_{\phi(s_q,\ell),i}[\sigma_{q\ell}]
\quad(\forall q,\ell).
\end{aligned}
\tag{20}
$$

期望覆盖需求与策略随机性。所有请求遵循式 (5)、(8)–(15) 的事件动力学，尾段到达者也受同一派发约束。以 $n$ 条独立结清轨迹估计时，使用 $\widehat J_n=\sum_{b=1}^nD_H^{(b)}/\sum_{b=1}^nN_H^{(b)}$。这使每个请求权重相同。式 (5) 意味着分母也依赖策略，等权平均轨迹均值通常得到不同的量。

当前部署研究固定式 (17) 的调度策略 $\pi_S^0$，求解 $\mathrm{(P2)}\ \inf_{\pi_D}J(\pi_D,\pi_S^0)$。允许 $X^k=X^{k-1}$。若以后用单独的时机决策在保持与重部署之间选择，在没有切换代价或额外约束时，该选择仍属于原可行域。本文只优化平均完成时延，不将切换次数、吞吐量或传输时延占比写入目标。

### J. 联合标定与模型适用范围

对固定布局下的一个平稳运行区间，记 $\bar\lambda_s$ 为业务实际长期请求率，$p_{s\ell i}^{\mathrm{host}}$ 为阶段在 $i$ 执行的比例，$p_{s\ell e}^{\mathrm{link}}$ 为该阶段输入路径经过 $e$ 的比例。将每次调用占用的独占秒数及每跳传输秒数按单位时间求和，得到

$$
\rho_i^{\mathrm{cpu}}=\sum_s\bar\lambda_s\sum_{\ell=1}^{L_s}
p_{s\ell i}^{\mathrm{host}}\tau_{s\ell i},\qquad
\rho_e^{\mathrm{wire}}=\sum_s\bar\lambda_s\sum_{\ell=1}^{L_s}
p_{s\ell e}^{\mathrm{link}}\frac{d_{s\ell}}{B_e}.
\tag{21}
$$

链路比例由相邻两次选址的联合分布决定，首段须包含接入点。共享模块的全部调用分别进入计算负载。式 (21) 衡量平均资源需求，不能直接预测排队时延。若用假定请求率计算出负载超过 1，说明该需求与分流组合无法按假定速率持续服务。有限源反馈会改变实际到达率。

标定时需联合检验三项性质。其一，在满足覆盖的布局中，分别检查能否出现仅受 RAM 或仅受 SSD 阻止的有用放置。其二，区分首段与阶段间有线传输，考察选址对路径、链路竞争和全网完成时延的影响。其三，在相同外生条件和相同初始在途状态下，比较保持与改变布局的后续累计代价及实际请求量。上述性质都需验证，模型本身不保证动态部署有收益。静态标定完成前，$M_i,Z_i,\tau_{s\ell i},d_{s\ell}$ 在一次运行中保持固定。

---

<a id="en"></a>

## III. System Model and Problem Formulation

We study placement and stage scheduling for locally hosted large language model applications in an urban edge network. Different applications may invoke the same inference module. A shared replica reduces the memory and storage required for deployment but exposes its callers to contention at the same node. Distributing replicas can relieve local compute pressure while sending images or intermediate representations over multiple wired links. We measure performance from request arrival to completion of the final computation and study how to coordinate these decisions under uncertain demand.

### A. Network and time scales

We represent the network by a directed graph $G=(\mathcal V,\mathcal E)$. Each of four districts, residential, office, commercial and transport, has eight access points (APs). Each AP is paired with an edge node, yielding 32 nodes and 104 directed links. Indices $i,j\in\mathcal V$ identify nodes and $e\in\mathcal E$ identifies a directed link. Node $i$ has wireless uplink capacity $W_i=300$ Mbit/s. Link $e$ has available bandwidth $B_e>0$ Mbit/s. Opposite directions use separate resources. Let $P_{ij}$ denote the ordered, predefined route from $i$ to $j$, with $P_{ii}=\varnothing$. Define

$$
g_{ij}=\sum_{e\in P_{ij}}\frac{1}{B_e},\qquad
T^0_{ij}(d)=d\,g_{ij}.
\tag{1}
$$

Here $d$ denotes the payload in Mbit. Each hop receives the entire message before the next hop starts. The uncontended transfer time therefore equals the sum of per-hop serialization times. Equation (1) excludes wireless access. The wired segment from the AP to the first execution node may span several hops.

Physical time $t$ is continuous and measured in seconds. Placement decisions occur at $t_k=k\Delta$, where $k=0,1,\ldots$ and $\Delta=7200$ s. Discrete events trigger dispatch and resource allocation. The placement interval determines when a layout may change. It neither quantizes event times nor resets residual work.

**Table III-1. Main notation and units**

| Symbol | Definition | Unit or domain |
|---|---|---|
| $s,\ell,L_s$ | Application, position in the chain and chain length | Positive integers |
| $f,\phi(s,\ell)$ | Deployable module and mapping from a call site to a module | F1–F13 |
| $M_i,Z_i$ | RAM and SSD budgets available to this system at node $i$ | GiB |
| $m_f,z_f$ | RAM and SSD requirements of a resident replica | GiB |
| $d_{s\ell},\tau_{s\ell i}$ | Stage input size and isolated execution time on node $i$ | Mbit, s |
| $x^k_{fi},y_{q\ell i}$ | Replica placement and actual dispatch indicators | 0 or 1 |
| $q,s_q,a_q$ | Request, application and ingress node | Identifiers |
| $A_q,C_q,D_q$ | Arrival time, completion time and latency | s |
| $b_h,r_h$ | Residual payload of a transfer and residual isolated time of a compute job | Mbit, s |
| $H,N_H,D_H$ | Measurement horizon, number of scored requests and cumulative latency | s, count, s |

### B. Application chains and shared modules

Let $\mathcal S=\{1,\ldots,9\}$ be the application set and $\mathcal F=\{\mathrm{F1},\ldots,\mathrm{F13}\}$ the set of independently deployable modules. Each application $s$ invokes an ordered sequence of modules. Define the set of call sites and its mapping to modules by

$$
\mathcal L=\{(s,\ell):s\in\mathcal S,\ 1\le\ell\le L_s\},\qquad
\phi:\mathcal L\longrightarrow\mathcal F,\qquad
\mathcal L_f=\{(s,\ell)\in\mathcal L:\phi(s,\ell)=f\}.
\tag{2}
$$

**Table III-2. Applications, execution order and interface semantics**

| Application | Source and task | Call sequence | Successive messages passed downstream |
|---|---|---|---|
| S1 | User text assistant | F1 | Single stage producing the response |
| S2 | User voice assistant | F2 → F1 | Transcript and instructions |
| S3 | User visual question answering | F3 → F4 | Visual embeddings, grid metadata and question |
| S4 | User document understanding | F5 → F6 → F7 | Normalized page and instructions → visual embeddings, grid metadata and instructions |
| S5 | Enterprise knowledge question answering | F8 → F9 → F10 | Query vector and original question → retrieved passages and original question |
| S6 | Urban scene question answering | F11 → F12 → F10 | Scene descriptor and question → geographic context in text and question |
| S7 | Camera scene summarization | F3 → F4 | Single-frame embeddings, grid metadata and summary instructions |
| S8 | Road analysis by traffic devices | F6 → F7 | Single-frame embeddings, grid metadata and structured extraction instructions |
| S9 | Interpretation of sensor conditions | F13 → F1 | Operating features and interpretation instructions |

F1 is a text language model and F2 performs speech recognition. F3/F4 and F6/F7 are the visual encoders and corresponding language inference modules of two vision-language models. F5 parses and normalizes documents. F8 embeds queries and F9 retrieves enterprise knowledge. F11 extracts scene descriptors and F12 retrieves geographic information. F10 generates answers for both retrieval chains. F13 extracts features from sensor signals. The separation of visual encoding from language inference follows [1](#ref1) and [2](#ref2). Retrieval and generation follow [3](#ref3). Prefill and decoding remain within one language inference call.

Table III-2 defines $\sum_s L_s=20$ call sites mapped to 13 deployment objects. F1, F3, F4, F6, F7 and F10 serve multiple applications. Sharing requires compatible weights or index versions, quantization, interfaces and runtime profiles. For example, S3 and S7 may use one F3 replica, while each request still requires its own visual encoding. Only the resident resource footprint is shared. Each invocation incurs its own computation and communication.

### C. Heterogeneous resources and parameterization

$M_i,Z_i$ denote static quotas allocated to the system at node $i$. Each is bounded by the corresponding host capacity after platform overhead. The per-replica RAM budget $m_f$ covers resident memory and workspace for the specified runtime profile. Its SSD requirement $z_f$ includes the model, index and other locally required files. A replica is counted once. File size alone does not determine runtime memory. Unused data are excluded. Concurrent requests share the provisioned replica budget. The validity of this abstraction depends on the concurrency and context lengths covered by calibration.

The $20\times32$ matrix $\boldsymbol{\tau}=(\tau_{s\ell i})_{(s,\ell)\in\mathcal L,i\in\mathcal V}$ specifies isolated execution times. Each node exposes one normalized compute pool. Each $\tau_{s\ell i}>0$ already accounts for node performance, so no additional speed factor is applied. Calls to a shared module may differ in input length, image resolution and output length. When direct measurements of a complete language inference call are unavailable, the prefill and decoding distinction in [4](#ref4) motivates the approximation

$$
\tau_{s\ell i}\simeq
\frac{n^{\mathrm{in}}_{s\ell}}{v^{\mathrm{pre}}_{s\ell i}}
+\frac{\max(n^{\mathrm{out}}_{s\ell}-1,0)}{v^{\mathrm{dec}}_{s\ell i}}.
\tag{3}
$$

$n^{\mathrm{in}}$ counts the input tokens, including visual tokens entering the language model, and $n^{\mathrm{out}}\ge1$ counts generated tokens. Rates $v^{\mathrm{pre}},v^{\mathrm{dec}}$ in tokens/s cover prefill through the first output token and the remaining autoregressive steps, respectively. Other timing conventions require a corresponding adjustment for the first token. Encoding and retrieval use the duration of a single invocation under the corresponding workload. Equation (3) is an offline calibration rule. Simulation proceeds at the level of calls.

$d_{s1}$ is both the wireless upload size and the input size of the first wired segment. For $\ell>1$, $d_{s\ell}$ is the complete message from the preceding stage, including the original question, instructions and metadata where needed. For an aligned still image transmitted as a dense array of merged visual embeddings,

$$
n_{\mathrm{vis}}=\frac{h}{p m}\frac{w}{p m},\qquad
d_{\mathrm{vis}}=\frac{n_{\mathrm{vis}}\,d_{\mathrm{emb}}\,b_{\mathrm{el}}+b_{\mathrm{aux}}}{10^6}.
\tag{4}
$$

The processed image dimensions $h,w$ in pixels are multiples of the patch size $p$ times the spatial merge factor $m$ per axis. $d_{\mathrm{emb}}$ is the output width, $b_{\mathrm{el}}$ is the number of bits per element and $b_{\mathrm{aux}}$ counts auxiliary bits. For example, two candidate Qwen2.5-VL configurations use $p=14,m=2$ and output widths of 2048 and 3584 [5](#ref5), [6](#ref6). At $h=672,w=952$, the encoder yields 816 visual tokens. With 16-bit elements the embeddings alone occupy 26.738688 and 46.792704 Mbit, respectively. This example illustrates interface sizing without specifying the mean workload.

### D. Finite sources and realized arrivals

The baseline population comprises 3,500 users, varying between 2,500 and 4,500, and 460 independent devices. Users retain their AP while attached. Devices have fixed APs. Let $r(u)$ denote the region of source $u$ and $I_u(t)$ indicate whether it is eligible to issue a request. Users must be present and active. Devices generate only their designated applications. Persistent short-term fluctuations and longer-term shifts affect regional populations, activity, application preferences and device frequencies. Let $\Xi(t)$ collect these exogenous processes and their evolution states. Their dynamics are independent of control actions and queues.

Two independent clocks with exponential inter-event times trigger long-term changes and short-term pulses across one or more regions. Let $R(a,l)$ be a linear ramp with elapsed time $a$ and transition length $l\ge0$. It equals zero for $a<0$, one for $a\ge l$ and $a/l$ otherwise. The long-term level of a regional variable moves from $\xi_0$ at its last change time $t_{\mathrm{base}}$ toward target $\xi_*$ over duration $l_0$. Index active pulses by onset time. Pulse $j$ starts at $t_j^{\mathrm{p}}$ with target $\xi_j^*$. Its rise ends, recovery begins and recovery ends at relative times $0\le l_j\le h_j\le L_j^{\mathrm{p}}$, respectively. Writing $a_j=t-t_j^{\mathrm{p}}$ gives

$$
\begin{aligned}
\xi^{(0)}(t)&=\xi_0+(\xi_*-\xi_0)R(t-t_{\mathrm{base}},l_0),\\
\omega_j(t)&=R(a_j,l_j)\big[1-R(a_j-h_j,L_j^{\mathrm{p}}-h_j)\big],\\
\xi^{(j)}(t)&=(1-\omega_j(t))\xi^{(j-1)}(t)+\omega_j(t)\xi_j^*.
\end{aligned}
$$

The last blend gives the current value. Each new long-term transition starts at the prevailing baseline. All coordinates of a regional preference vector share a blending weight, so convex combinations preserve the probability simplex. A pulse ceases to contribute when it expires, while the baseline continues to evolve. Inter-event times, amplitudes and opportunity rates require joint calibration with the new catalog.

Conditional on the exogenous path, opportunities follow Poisson processes. Let $\nu_u(t)$ be the opportunity rate of an eligible source and $p_{us}(t)$ the probability that an opportunity selects application $s$, with $\sum_s p_{us}(t)=1$. Users follow the six application preferences of their region. A device assigns probability one to its designated application. Let $J_u^{\mathrm{pre}}(t)$ indicate whether a request is still outstanding immediately before an opportunity, after processing simultaneous completions. The conditional intensity of realized arrivals is

$$
\lambda_{us}(t)=I_u(t)\,[1-J_u^{\mathrm{pre}}(t)]\,\nu_u(t)\,p_{us}(t),\qquad
\lambda_s(t)=\sum_u\lambda_{us}(t).
\tag{5}
$$

Each source may have at most one outstanding request. An opportunity during a busy period creates no request or backlog. Requests already issued remain in service if their source leaves. For a continuously active source with constant opportunity rate $\nu$ and well-defined cycle averages, a cycle consists of a mean idle period $1/\nu$ and mean request latency $\bar D_u$. Dividing the number of cycles by elapsed time gives

$$
\bar\lambda_u=\frac{1}{1/\nu+\bar D_u}.
\tag{6}
$$

Equation (6) illustrates how completion times affect realized demand. The dynamic model uses (5), since the cycle average does not hold pointwise. Paired policies may share exogenous paths and opportunities. Each policy has its own realized arrival count and throughput.

### E. Feasible placement and stage dispatch

Let $X^k=(x^k_{fi})$ be the $13\times32$ binary placement matrix produced at epoch $k$. Its feasible set is

$$
\begin{aligned}
\mathcal X=\bigg\{X\in\{0,1\}^{13\times32}:\quad
&\sum_{i\in\mathcal V}x_{fi}\ge1 &&\forall f\in\mathcal F,\\
&\sum_{f\in\mathcal F}m_fx_{fi}\le M_i &&\forall i\in\mathcal V,\\
&\sum_{f\in\mathcal F}z_fx_{fi}\le Z_i &&\forall i\in\mathcal V
\bigg\}.
\end{aligned}
\tag{7}
$$

Binary entries allow at most one replica of a module per node. Coverage gives every call site at least one eligible host. Each capacity constraint sums over distinct replicas, and both budgets must hold separately. Deployment reserves no compute share. Calibration must establish $\mathcal X\ne\varnothing$, since sufficient aggregate capacity alone does not ensure feasible packing at individual nodes.

For stage $\ell$ of request $q$, let $\sigma_{q\ell}$ denote the dispatch time, $X[\sigma_{q\ell}]$ the placement in force at that event and $v_{q\ell}$ the selected node, with $v_{q0}=a_q$. Then

$$
y_{q\ell i}=\mathbf{1}\{v_{q\ell}=i\},\qquad
\sum_i y_{q\ell i}=1,\qquad
y_{q\ell i}\le x_{\phi(s_q,\ell),i}[\sigma_{q\ell}].
\tag{8}
$$

The initial placement takes effect before the first arrivals. At a boundary, previously submitted completions and their resulting dispatches are processed first, followed by placement and then arrivals at that boundary. Dispatched stages retain their targets, routes and residual work. Subsequent stages read the current placement when ready. Equation (7) constrains replicas available to receive new calls. The model does not charge additional residency for work dispatched under an earlier layout. It excludes migration, cold starts and service interruption.

### F. Continuous-time resource sharing

Let $\mathcal U_i,\mathcal B_e,\mathcal C_i$ denote the active uploads at AP $i$, transfers on link $e$ and computations at node $i$, respectively. Rates are defined for nonempty sets and recomputed whenever a job joins or completes on the corresponding resource.

**1) Wireless access.** Equal sharing gives each $h\in\mathcal U_i$ the rate

$$
u_h=\frac{W_i}{|\mathcal U_i|}.
\tag{9}
$$

The number of concurrent uploads determines this rate. Wireless allocation is outside the control space.

**2) Wired bandwidth.** For transfers with residual payloads $b_h>0$ on link $e$, consider the following local problem with fixed rates.

$$
\min_{\beta_h>0}\ \sum_{h\in\mathcal B_e}\frac{b_h}{\beta_h}
\quad\text{s.t.}\quad\sum_{h\in\mathcal B_e}\beta_h\le B_e.
\tag{10}
$$

Each term is strictly decreasing and strictly convex in its rate. The capacity constraint therefore binds. With multiplier $\mu$, stationarity gives $-b_h/\beta_h^2+\mu=0$, hence $\beta_h=\sqrt{b_h/\mu}$. Substitution into the capacity equality yields

$$
\beta_h=B_e\frac{\sqrt{b_h}}{\sum_{j\in\mathcal B_e}\sqrt{b_j}}.
\tag{11}
$$

Equation (10) explains the square-root weights at one allocation event. Later arrivals and completions trigger reallocation. The derivation makes no claim of global optimality for end-to-end latency.

**3) Compute sharing.** Job $h$ enters node $i$ with residual isolated time $r_h=\tau_{s\ell i}$. We express the residual-work rule in time units. We use the smallest isolated duration across the full catalog at each node as a reference. This convention for a heterogeneous matrix requires review during calibration.

$$
r_i^{\mathrm{ref}}=\min_{(s,\ell)\in\mathcal L}\tau_{s\ell i},\qquad
w_h=\frac{1}{1+r_h/r_i^{\mathrm{ref}}},\qquad
\alpha_h=\frac{w_h}{\sum_{j\in\mathcal C_i}w_j}.
\tag{12}
$$

If isolated time factors as work $c_{s\ell}$ divided by node speed $F_i$, residual work is $c_h^{\mathrm{rem}}=F_i r_h$ and $F_i r_i^{\mathrm{ref}}=\min_{s,\ell}c_{s\ell}$. The ratio in (12) then exactly recovers residual work divided by reference work. A general execution-time matrix need not admit this factorization. Since $\sum_h\alpha_h=1$, allocation conserves the capacity of a single pool.

**4) Event progression.** For a job on any resource let $(z_h^{\mathrm{rem}},v_h)$ denote $(b_h,u_h)$, $(b_h,\beta_h)$ or $(r_h,\alpha_h)$. Rates remain constant between local events. The time to the next predicted completion on that resource and the residual amount after $\delta$ seconds satisfy

$$
\delta_{\mathrm{fin}}=\min_h\frac{z_h^{\mathrm{rem}}}{v_h},\qquad
z_h^{\mathrm{rem}}(t+\delta)=
\big[z_h^{\mathrm{rem}}(t)-v_h\delta\big]_+,\quad
0\le\delta\le\delta_{\mathrm{fin}}.
\tag{13}
$$

Here $[x]_+=\max(x,0)$. If a job arrives earlier, the system first applies the previous rates through that instant and then updates the active set and rates. A later arrival can thus change the future completion time of an earlier job. Compute weights remain constant between events.

### G. Request latency and scheduling

For operation $h$, let $a_h^{\mathrm{op}}$ denote entry into its current resource, $z_h^0$ its initial demand and $v_h(t)$ its piecewise constant rate from (9), (11) or (12). Its realized duration is

$$
T_h=\inf\left\{d\ge0:\int_{a_h^{\mathrm{op}}}^{a_h^{\mathrm{op}}+d}v_h(t)\,\mathrm dt\ge z_h^0\right\}.
\tag{14}
$$

Let $U_q$ be the upload duration, $T_{q\ell e}$ the time on link $e$ for the current dispatch, $K_{q\ell}$ the compute duration and $P_{q\ell}=P_{v_{q,\ell-1},v_{q\ell}}$. Write $C_{q\ell}$ for the stage completion time. Sequential execution gives

$$
\begin{aligned}
\sigma_{q1}&=A_q+U_q,\qquad
\sigma_{q,\ell+1}=C_{q\ell}\quad(\ell<L_{s_q}),\\
C_{q\ell}&=\sigma_{q\ell}+\sum_{e\in P_{q\ell}}T_{q\ell e}+K_{q\ell},\\
D_q&=C_q-A_q=U_q+
\underbrace{\sum_{e\in P_{q1}}T_{q1e}}_{\text{access to first host}}
+\underbrace{\sum_{\ell=2}^{L_{s_q}}\sum_{e\in P_{q\ell}}T_{q\ell e}}_{\text{between stages}}
+\sum_{\ell=1}^{L_{s_q}}K_{q\ell}.
\end{aligned}
\tag{15}
$$

Here $C_q=C_{q,L_{s_q}}$. Empty routes and empty sums contribute zero. The final computation completes the request without a further downlink. Equation (14) already accounts for contention, so an additional waiting term would double count it. Given the realized hosts, the capacity bound on each service rate implies

$$
D_q\ge \frac{d_{s_q1}}{W_{a_q}}+
\sum_{\ell=1}^{L_{s_q}}
\left(d_{s_q\ell}g_{v_{q,\ell-1},v_{q\ell}}+\tau_{s_q\ell v_{q\ell}}\right).
\tag{16}
$$

This bound is conditional on the execution path. Placement and scheduling can change routes, isolated durations and contention for other requests. A bound for a single path cannot serve as the system optimum.

To isolate placement effects, we first hold scheduling fixed. Let $s=s_q$, $a=v_{q,\ell-1}$ and $\mathcal H_\ell=\{i:x_{\phi(s,\ell),i}[\sigma_{q\ell}]=1\}$. Evaluate the next-stage host set under the same layout. Write $R_i=\sum_{h\in\mathcal C_i}r_h$ and $n_{ai}=\sum_{e\in P_{ai}}|\mathcal B_e|$. Define

$$
\begin{aligned}
V^+_\ell(i)&=
\begin{cases}
\min_{j\in\mathcal H_{\ell+1}}
\big(d_{s,\ell+1}g_{ij}+\tau_{s,\ell+1,j}\big),&\ell<L_s,\\
0,&\ell=L_s,
\end{cases}\\
v_{q\ell}&=\arg\min_{i\in\mathcal H_\ell}
\left[R_i+\tau_{s\ell i}+d_{s\ell}g_{ai}(1+0.06n_{ai})+0.45V^+_\ell(i)\right].
\end{aligned}
\tag{17}
$$

Ties favor the lowest node index. Equation (17) expresses the compute terms of the existing fixed scheduler S in isolated seconds and retains its coefficients. The lookahead uses only the current layout and makes no reservation for the next stage. The score selects a host. Equation (14) determines realized durations.

### H. System state and observations

Let $\mathsf{S}(t)$ contain the clock, the evolution state of exogenous demand, source eligibility and busy states, current placement, chain positions and destinations of outstanding requests, route progress, residual amounts and current allocations on all resources. It also retains residual event clocks, simultaneous-event order, history buffers and measurement cohort membership. Given this information and the current action, the future depends only on the present state and subsequent random innovations. The augmented state supports a controlled Markov process at event epochs. Residual work alone is generally insufficient because rates are held at their most recent allocation between events.

The placement policy receives only an observation $O_k$. Let $\mathcal I$ be a completed 900 s interval preceding a decision, $N_{is}(\mathcal I)$ the actual arrivals of application $s$ at AP $i$ in that interval and $Q_{is}(t)$ the corresponding outstanding count. For each of the most recent 24 intervals, record

$$
\widehat\lambda_{is}(\mathcal I)=\frac{N_{is}(\mathcal I)}{900},\qquad
\overline Q_{is}(\mathcal I)=\frac{1}{900}\int_{\mathcal I}Q_{is}(t)\,\mathrm dt.
\tag{18}
$$

Other observations include the previous placement, total residual compute time $R_i$, the sum of isolated times of dispatched stages still in transit to each node, and residual link payloads divided by link capacities. Topology, the catalog and static quotas are known. Missing history is distinguished from zero observations. The policy has no access to future requests, latent demand targets or internal clocks of the exogenous processes. Identical observations can correspond to different residual change durations and source states. We therefore treat placement as a partially observable sequential decision problem.

### I. Measurement and stochastic optimization

Start with an empty system and set $H=K\Delta$ for a positive integer $K$. Under policy $\pi$ the scored cohort is $\mathcal A_H=\{q:0\le A_q<H\}$, its size is $N_H=|\mathcal A_H|$ and cumulative latency is $D_H=\sum_{q\in\mathcal A_H}D_q$. Let $T_H=\max(\{H\}\cup\{C_q:q\in\mathcal A_H\})$. Over $[H,T_H)$, demand generation, resource sharing and decisions continue under the same rules until the cohort completes. New requests during this period compete for resources. Only arrivals within the measurement window contribute to $N_H,D_H$.

Define scored occupancy as $Q_H(t)=\sum_{q\in\mathcal A_H}\mathbf{1}\{A_q\le t<C_q\}$. Integrating each request's occupancy indicator and interchanging the finite sum and integral yields

$$
\begin{aligned}
\int_0^t Q_H(u)\,\mathrm du
&=\sum_{q\in\mathcal A_H:C_q\le t}D_q+
\sum_{q\in\mathcal A_H:A_q\le t<C_q}(t-A_q),\\
D_H&=\int_0^{T_H} Q_H(t)\,\mathrm dt
=\sum_{k:t_k<T_H}\int_{t_k}^{\min(t_{k+1},T_H)}Q_H(t)\,\mathrm dt.
\end{aligned}
\tag{19}
$$

The first identity retains the ages of requests outstanding at a boundary. The second gives an additive, undiscounted cost across decision periods. Counting only completions in a period omits outstanding work. For an interrupted run, the accrued area and outstanding count provide provisional statistics.

Let $\pi_D$ choose one feasible placement from the available observation history and $\pi_S$ select the execution node when a stage becomes ready. Let $\Pi_{\mathrm{causal}}$ contain policies using only information available at each decision. For policies with $0<\mathbb E_\pi[N_H]<\infty$, $\mathbb E_\pi[D_H]<\infty$ and almost sure completion of the scored cohort, define

$$
\begin{aligned}
\mathrm{(P1)}\quad
\inf_{\pi=(\pi_D,\pi_S)\in\Pi_{\mathrm{causal}}}\quad
&J(\pi)=\frac{\mathbb E_\pi[D_H]}{\mathbb E_\pi[N_H]}\\
\text{s.t.}\quad &X^k\in\mathcal X \quad(t_k<T_H),\\
&\sum_i y_{q\ell i}=1,\quad y_{q\ell i}\in\{0,1\},\quad
y_{q\ell i}\le x_{\phi(s_q,\ell),i}[\sigma_{q\ell}]
\quad(\forall q,\ell).
\end{aligned}
\tag{20}
$$

Expectations include demand and policy randomness. All requests follow the event dynamics in (5) and (8)–(15). Dispatch constraints also apply to arrivals after $H$. Given $n$ independent completed trajectories, the estimator is $\widehat J_n=\sum_{b=1}^nD_H^{(b)}/\sum_{b=1}^nN_H^{(b)}$. This assigns each request equal weight. By (5), the denominator depends on the policy, and equally averaging trajectory means generally estimates a different quantity.

The current placement study fixes $\pi_S^0$ to (17) and solves $\mathrm{(P2)}\ \inf_{\pi_D}J(\pi_D,\pi_S^0)$. Retaining $X^k=X^{k-1}$ is feasible. A future timing decision between retention and redeployment remains within this action set when switching carries no cost or additional constraint. Mean request latency is the sole objective. Switch counts, throughput and the fraction of latency due to transmission are excluded from the objective.

### J. Joint calibration and scope

Over a stationary interval with fixed placement, let $\bar\lambda_s$ be the realized long-run rate of application $s$, $p_{s\ell i}^{\mathrm{host}}$ the fraction of its stage-$\ell$ invocations executing at $i$ and $p_{s\ell e}^{\mathrm{link}}$ the fraction of those input routes traversing $e$. Summing isolated compute seconds and per-hop transmission seconds per unit time gives

$$
\rho_i^{\mathrm{cpu}}=\sum_s\bar\lambda_s\sum_{\ell=1}^{L_s}
p_{s\ell i}^{\mathrm{host}}\tau_{s\ell i},\qquad
\rho_e^{\mathrm{wire}}=\sum_s\bar\lambda_s\sum_{\ell=1}^{L_s}
p_{s\ell e}^{\mathrm{link}}\frac{d_{s\ell}}{B_e}.
\tag{21}
$$

Link fractions depend on the joint distribution of adjacent host selections, including the AP for the first segment. All calls to shared modules contribute separately to compute load. Equation (21) measures mean resource demand and does not directly predict queueing latency. A load above one under hypothetical rates indicates that those rates and routing fractions cannot be sustained together. Finite-source feedback changes realized arrival rates.

Joint calibration must examine three properties. First, among layouts satisfying coverage, determine whether RAM and SSD can each independently prevent useful placements. Second, distinguish the initial wired segment from interstage transfers when measuring the effect of host choices on routes, contention and network-wide latency. Third, compare subsequent cumulative latency and actual request counts under retention and redeployment from matching initial workloads and exogenous conditions. These properties require verification. The model does not guarantee a benefit from dynamic placement. Until static calibration is complete, $M_i,Z_i,\tau_{s\ell i},d_{s\ell}$ remain fixed within each run.

---

<a id="refs"></a>

## 参考文献 / References

<a id="ref1"></a>

[1] G. Singh et al., [“Efficiently Serving Large Multimodal Models Using EPD Disaggregation,”](https://arxiv.org/abs/2501.05460) arXiv:2501.05460, 2025.

<a id="ref2"></a>

[2] vLLM Project, [“Disaggregated Encoder,”](https://docs.vllm.ai/en/latest/features/disagg_encoder/) vLLM documentation.

<a id="ref3"></a>

[3] P. Lewis et al., [“Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks,”](https://proceedings.neurips.cc/paper/2020/hash/6b493230205f780e1bc26945df7481e5-Abstract.html) NeurIPS, 2020.

<a id="ref4"></a>

[4] Y. Zhong et al., [“DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving,”](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin) OSDI, 2024.

<a id="ref5"></a>

[5] Qwen Team, [Qwen2.5-VL-3B-Instruct model configuration](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/blob/66285546d2b821cf421d4f5eb2576359d3770cd3/config.json), vision configuration and projection width.

<a id="ref6"></a>

[6] Qwen Team, [Qwen2.5-VL-7B-Instruct model configuration](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/blob/cc594898137f460bfe9f0759e9844b3ce807cfb5/config.json), vision configuration and projection width.
