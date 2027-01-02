# REBUILD208 交接 · 物理鉴别，停止时的状态

仅补记已有结果。未追加运行，未从旧方案导入新研究。远端研究分支 [research/REBUILD208](https://github.com/makaka233/edge_full_joint/tree/research/REBUILD208) 最后源版本 6942d4a600fee512fa017de478cee2c23470ec57。下列结果都是完整结清的开发窗口，均无正式训练或验收含义。原始数据仅在本机共享结果目录。

| 任务 | 运行版本与证据 | 解读 |
|---|---|---|
| P207-D | 5f13e51eb6eceb63b951a33fe9e2ceb82124f0b6 的 [供需](../../runs/results/REBUILD208/population/population.json)与[配对调度](../../runs/results/REBUILD208/dispatch/run.json)，cdcd52bd7c419be171c461ba06250b08284adb68 的[核算](../../runs/results/REBUILD208/dispatch/certificate.json) | 128 个系统中 9 个存在整链必要条件冲突。C 四系统每臂 152,886 请求，整体 332.941 ms 使相对门槛给出的上限 266.353 ms 低于共同有线条件下界 311.055 ms。仅否决本批 C 开发目标。 |
| P208-D | 23eefd4c1e5f2096a279794ab61c627a3c5194e1 的[资源](../../runs/results/REBUILD208/fleet/fleet.json)与[首窗](../../runs/results/REBUILD208/screen/run.json)，6942d4a600fee512fa017de478cee2c23470ec57 的[松弛界](../../runs/results/REBUILD208/screen/room.json) | 4 个系统，6 臂，每臂 186,903 请求。整体规则 16,155.88 ms，简单切点加均衡 586.96 ms，有线占比 19.23%。整链严重拥塞，不能作充分优化的稳定对照。325.47 ms 仅为有线至少 15% 时的条件下界。H、P 缺失。 |

[协议](PROTOCOL.md)和[当时的 D 假设](DESIGN_D.md)仅供溯源。从项目根目录以 python -B -m training.deployment physical208 调用 population、diagnostic、fleet、screen，各给新的输出标签。运行标识依次是 population、dispatch、fleet、screen。两种离线界分别调用 simulation.certificate208.certify 和 simulation.room208.analyze、aggregate。未执行搜索、留出验收或训练。当前阶段切换到环境理论研究，停止旧轮。
