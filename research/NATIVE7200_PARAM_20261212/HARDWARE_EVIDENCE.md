# 不同设备运行同一模型的时延证据

本轮核对公开的一手性能表，未在本机重测设备。**模型变化会改变平台间加速比，少数设备对可能发生快慢排序翻转。** 两者需要分开检验。下文各比值均为设备甲的推理时间除以设备乙的推理时间，大于 1 表示乙更快。所有表格均使用原作者报告的时延，没有从 FPS 倒推单请求耗时。

## 同精度、同线程的 CPU 对照

[Paddle-Lite 官方测试配置与 ARMv8 结果](https://github.com/PaddlePaddle/Paddle-Lite/blob/release/v2.11/docs/performance/benchmark.md#L26-L55)注明测试使用 release/v2.11 的 `4a3bdbe`，CPU 单线程绑定大核，预热 20 次，重复 600 次取平均，输入全为 1。仅取 ARMv8 FP32 稠密结果，排除其他精度与单列的稀疏表。

| 模型 | 甲 Mate 30 麒麟 990（ms） | 乙 Mate 20 麒麟 980（ms） | 甲/乙 |
|---|---:|---:|---:|
| MobileNetV1 分类 | 38.22 | 32.50 | 1.176 |
| SSD_MobileNetV3_large 检测 | 46.95 | 40.87 | 1.149 |
| humanseg 分割 | 31.76 | 41.67 | 0.762 |
| picodet 检测 | 56.40 | 73.70 | 0.765 |

两种检测模型的优胜设备不同，仅凭业务类别分配设备优势会漏掉这种差异。对原表全部 9 行、8 列逐对复核，对每对设备取 9 个时延比的最小值与最大值。仅上述 1 对满足最小值小于 1 且最大值大于 1，其他 27 对未翻转。例如 RK3399 开发板相对骁龙 865 的时延比，MobileNetV1 为 103.39/28.38≈3.64，SSD 为 153.94/33.62≈4.58。后者展示了加速比变化与排序稳定同时存在。

此统计仅描述这张表。若限于[模型清单](https://github.com/PaddlePaddle/Paddle-Lite/blob/release/v2.11/docs/performance/benchmark.md#L5-L25)中单独列出 FP32 下载链接的前 7 行，则 28 对均无翻转。humanseg 和 picodet 虽位于稠密结果表，下载清单只在稀疏部分列出这两个名称，精确模型文件待核实。各平台没有逐次数据和置信区间，无法排除温控、频率或实现差异。

## 两组独立参照

- [Ultralytics Jetson 官方详细表](https://docs.ultralytics.com/guides/nvidia-jetson/#detailed-comparison-tables)中，Jetson Orin Nano Super 开发板与 Orin NX 16GB 对应图均注明 Ultralytics 8.4.33，输入尺寸 640。读取 TensorRT FP32 行，YOLO26n 为 7.53/7.01 ms 每图，YOLO26x 为 67.17/57.18 ms 每图。比值从 1.07 变为 1.17，同系列检测网络五种规模均为 NX 更快。每图推理耗时不包含本项目的上行、排队和跨节点通信。
- [TensorFlow Lite v2.16.1 文档中的 Android 10 测试表](https://github.com/tensorflow/tensorflow/blob/v2.16.1/tensorflow/lite/g3doc/performance/measurement.md#L199-L324)中，Pixel 3 与 Pixel 4 运行浮点 MobileNet 1.0 224 和 Inception ResNet V2，四线程 CPU 分别为 23.9/14.0、422/272.6 ms，两次均为 Pixel 4 更快。GPU delegate 分别为 6.45/9.0、99.8/87.2 ms，排序翻转。文档版本不保证实际二进制版本，GPU 的内部精度也无法由该表确认。该例只说明后端选择会影响结论。

## 对本项目参数的约束

若空载计算时间采用 \(t_{ij}=w_i/c_j\)，同一对设备的时延比恒为 \(c_b/c_a\)。公开数据支持检查这种近似的误差，不能据此给 28 个阶段指定优势节点、设定必须翻转的比例或推出动态重部署必有净收益。

下一步应固定模型权重、分割点、输入形状、批量、精度、运行时、线程数与功耗模式，跨设备重复测量各阶段的空载时间、内存占用、输入与输出字节数。留出部分设备与任务组合，比较单一算力比例和实测阶段差异对时延的预测误差。只有重复测量可辨认的差异才适合作为参数依据。另测并发时的资源共享，不把空载推理时间当作 CPU 总吞吐或排队时间。缺乏项目对应实测时，外部比例仅供敏感性分析，需明确标记为假设。
