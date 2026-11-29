"""Reproducible, zero-physics parameter provenance and payload audit."""
import json
from pathlib import Path
import numpy as np
from scripts.exp093_run import ROOT, RESEARCH, read, write, digest, now

SOURCES={
 'pi':'https://www.raspberrypi.com/products/raspberry-pi-5/',
 'se30':'https://psref.lenovo.com/syspool/Sys/PDF/ThinkEdge/ThinkEdge_SE30/ThinkEdge_SE30_Spec.pdf',
 'k8s':'https://kubernetes.io/docs/tasks/administer-cluster/reserve-compute-resources/',
 'cilium':'https://docs.cilium.io/en/stable/network/kubernetes/bandwidth-manager/',
 'litert':'https://developers.google.com/edge/litert/models/measurement',
 'pose':'https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker',
 'hand':'https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker',
 'yamnet':'https://github.com/tensorflow/models/blob/master/research/audioset/yamnet/README.md',
 'docker':'https://docs.docker.com/engine/storage/drivers/'}


def main():
    runtime=read(ROOT/'runtime.json')['rows'];example=runtime[0]
    nodes=np.asarray(example['node_resources']);stages=np.asarray(example['stage_resources'])
    world=read('configs/world.json');catalog=read('comparison/edge_inference_profile.json')
    messages=[]
    for msg in catalog['messages']:
        a,b=msg['edge'];size=32+msg['records']*4*(msg.get('f32',0)+msg.get('u32',0))
        assert abs(size*8/1e6-stages[a,2])<1e-12 and stages[a,2]==stages[b,1]
        messages.append(dict(**msg,bytes=size,mbit=size*8/1e6,
            compute_contract='stage CU is aggregate synthetic work for this entire batch, never measured per-frame FLOPs'))
    aggregate=np.zeros(32)
    for a,b,rate,*_ in example['links']:aggregate[int(a)]+=rate;aggregate[int(b)]+=rate
    refs=[dict(id=k,url=v,accessed='2026-11-30',type='primary',used_for=k) for k,v in SOURCES.items()]
    data=dict(at=now(),sources=refs,config_sha256=digest('configs/exp093_environment.json'),messages=messages,
        node_incident_link_capacity_mbps=aggregate.tolist(),
        installed_vs_allocatable='Only business-allocatable budgets are modeled. Installed totals/system reserve not measured; no invented reserve ratio.',
        runtime=runtime,final_output_transmitted=False,propagation_delay_seconds=0.,
        hardware_CU_calibration='Not measured: CU/s is synthetic capacity, CPU GHz and cores are not converted to CU.',
        batch_collection='Input batch already collected at arrival; acquisition duration excluded for all policies.',
        allocation='finish_pf unchanged; independent directed wire resources and shared access wireless; no new aggregate NIC resource')
    write(ROOT/'parameter_basis.json',data)
    lines=['# EXP093 参数依据与适用边界','',
      '访问日期2026-11-30。来源只支持相应字段，不能把硬件规格当作本项目CU/部署预算的实测证明。原配置来源标记SYNTHETIC v2；本轮不把它改称真实设备标定。',
      '', '|参数/单位|原参考与来源|本轮采用与换算|类别及边界|','|---|---|---|---|',
      f'|CPU CU/s|[Pi 5]({SOURCES["pi"]})四核2.4GHz；[SE30]({SOURCES["se30"]})2/4核系列，PSREF 2026-04-08|保持32节点原值，{nodes[:,0].min():.6f}–{nodes[:,0].max():.6f} CU/s|合成有效容量；不将GHz/核心等同CU|',
      f'|RAM/SSD GB配额|[Kubernetes Node Allocatable]({SOURCES["k8s"]})区分Capacity与业务可分配；SE30最大16GB、SSD不同规格|节点RAM {nodes[:,1].min():g}–{nodes[:,1].max():g}，SSD {nodes[:,2].min():g}–{nodes[:,2].max():g}，不变|研究中的边缘站点业务配额，并非声称每节点是一台SE30/Pi；系统预留/物理总量未实测，不虚构预留比例|',
      f'|有线Mbps|[Pi 5]({SOURCES["pi"]})1GbE；[Cilium]({SOURCES["cilium"]})可配置ingress/egress业务带宽|原链路{min(x[2] for x in example["links"]):.3f}–{max(x[2] for x in example["links"]):.3f} Mbps，各方向独立共享；固定最短路|合成业务链路配额，不是NIC规格；未实现全节点NIC总线竞争|',
      f'|接入Mbps/基础传播|现有runtime与physics.py|接入{nodes[:,3].min():.3f}–{nodes[:,3].max():.3f}Mbps，按用户共享；未建模额外传播延迟(0s)|沿用物理抽象；拓扑第4列不擅自解释为毫秒|',
      f'|阶段CU/整批请求|原有效计算需求EXP081=基础JSON×2；[LiteRT]({SOURCES["litert"]})测量应分初始化/稳态/内存|只乘0.60/0.70/0.80，阶段相对异构不变；时间=CU/(分到的CU/s)|开发校准，不是测得某模型FLOPs；GPU/核数不参与换算|',
      f'|RAM每副本|原1.177–5.547GB合成工作集配额|不变；包括权重、runtime、激活、工作区与缓冲的合并预留|没有逐项测量，不能把全部叫模型权重，也不为限制副本调大|',
      f'|SSD每副本|原3.744–43.072GB合成配额；[Docker]({SOURCES["docker"]})镜像只读层可共享|不变，视作部署预留额度，不视为重复下载的实际镜像字节|私有资产/索引及预留的抽象；没有共享层物理计数，故费用非实测磁盘/能耗|',
      '|输入/最终输出Mbit|原基础JSON，按服务异构合成|输入保持；到达时已完成采集。引擎最后CPU完成即记finish，不发送最终输出返回用户|“E2E”沿旧系统内完成口径，包含上行与中间链路，不含采集或结果下行；最终输出列保留但不伪称计入网络|',
      '|变更/持有费|原cost model|holding=.04/h×footprint×2h；switch=.04×归一化增量与.25删除比例；normalizer=2|归一化RAM/SSD代理，非货币/能耗；BOOT与后续成本分列；没有冷启动时间|',
      '|时间|原EXP086|macro7200s、micro24s、tail8s、失败10s、latency_ref1s不变|代表窗口抽样；持有按宏观2h，不乘300；不缩放报告单位|',
      '|需求|原gain1.65/2.4、驻留中位72h|公共gain4/8、日幅.1–.2、总率与空间/服务组成解耦；全部写入唯一JSON|合成新情景，非实际边缘流量分布；校准后不按学习效果改|',
      '', '## 可引用的测量不能被直接当作当前CPU标定',
      f'[HandLandmarker官方表]({SOURCES["hand"]})的Pixel 6 CPU均值17.12ms/GPU12.27ms只对应其指定完整pipeline；页面没有给出本项目批处理、站点硬件与运行时条件的等价性。不能用17.12ms直接设本项目一个CU或16帧任务计算量。本轮完整批量CU仍为合成参数，明确的硬件benchmark映射是尚未完成的外部有效性限制。',
      '', '## 阶段间消息：全部以实际批量导出',
      f'统一32字节头；f32/u32均4字节，采用自定义二进制紧凑序列化、无额外压缩。消息是所列全部批数据；CU亦为这整批的聚合工作，未声称单帧计算。维度来源：[Pose 33点]({SOURCES["pose"]})、[Hand 21点]({SOURCES["hand"]})、[YAMNet 96×64及1024 embedding]({SOURCES["yamnet"]})；帧数/人数/记录数是本研究批量假设。',
      'YAMNet原始窗口0.96s及其采集过程在请求到达前完成，不把0.96s采集时间隐匿到400ms处理目标中。Pose只传x/y/z/visibility，未传presence或第二套world坐标；这明确是裁剪后的协议，不是原API完整返回包。',
      '', '|边|批量及字段|字节计算|实际字节|','|---|---|---|---:|']
    for m in messages:
        lines.append(f'|{m["edge"]}|{m["message"]}|32+{m["records"]}×4×({m.get("f32",0)}+{m.get("u32",0)})|{m["bytes"]}|')
    lines+=['','## 逐阶段冻结候选数值','', '|阶段|原EXP081整批CU|0.60/0.70/0.80 CU|RAM配额GB|SSD配额GB|输入Mbit|输出Mbit|','|---|---:|---|---:|---:|---:|---:|']
    for i,v in enumerate(stages):
        old=v[0]/.6
        lines.append(f'|{i}|{old:.6f}|'+ '/'.join(f'{old*x:.6f}' for x in (.6,.7,.8))+f'|{v[3]:.6f}|{v[4]:.6f}|{v[1]:.6f}|{v[2]:.6f}|')
    lines+=['',f'节点所有相邻链路单方向容量和范围{aggregate.min():.3f}–{aggregate.max():.3f}Mbps。逐节点及每条链路精确值见runs/results/EXP093/parameter_basis.json；不能把每条链路利用率当作全节点NIC约束。',
      '校准无竞争下界允许任意节点覆盖全部阶段，仅是乐观下界；实际合法矩阵已另外检查RAM/SSD和覆盖，真实排队时延必须由校准验证。']
    (RESEARCH/'PARAMETER_BASIS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':main()
