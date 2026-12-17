# REBUILD16 · 传统边缘计算业务联合标定前的证据调研

2026-12-17 · 分支 `rebuild/REBUILD16` · [完整调研报告](LITERATURE_REVIEW.md) · [报告版本 6e5a9ba13c4eacad80d9792d1bbe6ab22bc1be42](https://github.com/makaka233/edge_full_joint/commit/6e5a9ba13c4eacad80d9792d1bbe6ab22bc1be42)

## 范围与主要判断

用户确认以传统业务为主，允许重新审查原有八类业务，混合通用计算、视觉、语音和数据检索。研究仍以最小化实际请求平均完成时延为唯一目标。部署与调度保留为离散决策，计算与有线资源为连续决策，无线均分。[REBUILD15 大模型稿](../REBUILD15/system%20model.md) 保留为备选。分支基线为 [6a1bbcded62f11a8ac7679551b2efdcfdb02641b](https://github.com/makaka233/edge_full_joint/commit/6a1bbcded62f11a8ac7679551b2efdcfdb02641b)。

本轮只完成第一部分调研。没有修改代码、配置、测试或既有文档，没有启动仿真、训练、外部数据集下载或参数拟合，没有新增运行产物。报告中的业务替换、关键点数量、链路额度和计算负载示例均未定型。后续代码与实验仍须单独取得知情同意。

- [旧配置核查](LITERATURE_REVIEW.md#audit)显示 S6、S7 合计约占逻辑阶段间数据量的 74.71%。用原 6 跳上限核算，S5b 两条自然周的计分请求逐跳数据工作量至多占全网汇总带宽约 21.54%。这两个比例均不代表实际时延占比。局部拥塞与并发仍未测定。
- [业务接口](LITERATURE_REVIEW.md#apps)、[处理时间](LITERATURE_REVIEW.md#cpu)、[RAM 与 SSD](LITERATURE_REVIEW.md#storage) 应从同一可执行工作流取值。视觉定位可以将查询特征与本地参考库联系起来，OCR 能提供有依据的入口与裁剪图像尺寸。真实目录能否保证两类资源分别限制有用部署，尚无定论。
- [服务器与有线网络](LITERATURE_REVIEW.md#net) 必须区分整机、平台可用和项目额度，及端口、业务连接和实际逐跳流量。工作量大或传输慢不能保证连续分配具有收益。
- [需求与空间分布](LITERATURE_REVIEW.md#demand) 需要分别定义手动操作、会话自动分析和设备采样。原人类业务率按基准用户折算约 5213 次/日/人。公开资料只能分项约束，不足以直接恢复四区八业务的绝对到达率。
- [联合优化文献](LITERATURE_REVIEW.md#papers) 区分无线、固定回传与逐链路资源。平方根分配的局部目标与真实动态完成时间仍须区分。后续不为使任何分配器取得正收益而调整环境。

## 检索和复核说明

采用问题导向的范围调研，非穷尽性系统综述。围绕 service placement 与 request routing、service chaining 与 CPU sizing、two-timescale DRL、edge benchmark 与 tensor payload、edge instance 与 Ethernet CIR、spatial app traffic 与 workload traces 等主题检索。优先选择作者论文、官方实现、平台规格和数据集字段说明。报告有 12 张表，按去掉页面锚点后的外部 URL 去重计 61 个地址，含同一工作的论文、代码和数据入口，不能解释为 61 篇独立论文。未对外部数据集作新统计。报告中历史对照统计的来源如下。

1. 基准运行提交 [481fbe8c0c9a1a933b1b43dc5d611b9ea8080325](https://github.com/makaka233/edge_full_joint/commit/481fbe8c0c9a1a933b1b43dc5d611b9ea8080325)，见 [REBUILD14 交接](../REBUILD14/AI_RESEARCH_REVIEW.md)。本地证据为 [30000000](../../runs/results/REBUILD14/paired-r1/30000000-S5b.jsonl)、[30000016](../../runs/results/REBUILD14/paired-r1/30000016-S5b.jsonl) 及[历史清单](../../runs/results/REBUILD14/paired-r1/manifest.json)。原始文件继续留在本地。
2. 两条末行 done 为真，pending 均为 0，计分请求数分别为 194961874、194756062。逐业务合计 audit.counts，除以 2 × 7 × 86400 秒。用两条 delay 之和除以两条 arrived 之和，再乘 1000，得 158.3348 ms，与历史结果一致。
3. 根据 [scenario.hpp](../../simulation/native/scenario.hpp) 的 START、LEN 读取 INPUT 和 WORK。首项、余项和、全部工作量分别乘对应请求率。以 S6、S7 阶段间逻辑量之和除以八类总量。按路由最大跳数乘全部逻辑量，再除以有向容量总和，得宽松上界。以[已有六张布局](../../runs/results/REBUILD14/paired-r1/)逐行取已部署节点 CPU 值的集合，检查同速情况。未生成新布局。
4. 复核范围含报告 Markdown 表格结构、内部锚点、目录链接、参数量纲和汇总算术。公开厂商页面及源码主分支会随时间变化，数值与来源位置在报告内一同保留。

下一步是[联合标定](LITERATURE_REVIEW.md#next)，先定请求和接口粒度，再将任务、需求、节点与有线容量联表。硬件或调用参数的随机变化留到静态标定后讨论。
