# REBUILD35 复现与接手

从项目根目录使用原工作区。源提交为 [ce229048c4518a5ca2fd18eb7081db148540bd07](https://github.com/makaka233/edge_full_joint/commit/ce229048c4518a5ca2fd18eb7081db148540bd07)。首次执行使用 Windows、Python 3.11.7、PyTorch 2.11.0+cpu 和 NumPy 2.4.6。原生构建见 [REBUILD32](../REBUILD32/AI_RESEARCH_REVIEW.md)。下述为执行记录，不应在已有数据上重建目录或重新发起实验。

## 输入和版本

- 从 runs/results/REBUILD32/engine.dll 原样复制到本轮根目录，SHA-256 为 5fa2ab1a040dea584fa0d4fd62f720f70aadc5bab8925ce842242aec8503898b。
- 固定对照读取 runs/results/REBUILD29/paired-r1/R0.bin，SHA-256 为 7747a80889a48c5441e53e7cc7627d03139b015ba0dec7d4fa4d53d4bcb96bae。仅验收驱动可访问，映射函数复用 tests/verify_rebuild30.py。
- 原入口 training.deployment 经 training.rollout 选择 configs/rebuild35.json 和 training.prefix_run。验收脚本直接调用同一 run_prefix。旧配置走原有流程。配置中 train_groups 为试运行默认组数 1，正式组数由本地 plan.json 指定，包含首组。新入口按组数运行，旧的 seconds 参数不控制本轮。

## 执行顺序

```powershell
$env:PYTHONPATH = "$PWD"
python -B -m unittest discover -s tests -p "test_rebuild*.py" -v
python -B -u tests/verify_rebuild35.py pilot
python -B -u tests/verify_rebuild35.py launch --target 2026-12-18T10:00:00
```

pilot 和 launch 均只允许首次使用，时间参数仅用于计算组数。重现同一规模应使用原封存的 plan.json 以及原 pilot 断点。发生意外退出且确认进程已停止后，核对原因和授权范围。已有有效计划时可使用下列恢复入口，不重新换算组数。

```powershell
python -B -u tests/verify_rebuild35.py resume
```

每期先保存 actions 文件及未结清环境的双槽快照，最后原子替换 checkpoint.pt。恢复时核对观测、时钟、报告、资源、优化器、策略和小批随机流。只从本地可信断点恢复。组内若在优化期间中断，由结清后且优化前的共同边界恢复，不重复采集。整组提交以 checkpoint.pt 内的 group 为准。单次部署复用以下原接口，输入为含 raw、valid、frame 的 NPZ，输出为本轮结果目录下的 NPY。

```powershell
python -B -m training.deployment deploy example --config configs/rebuild35.json --weights runs/results/REBUILD35/train-r1/policy-004.pt --seed 35100000 --observation observation.npz
```

## 只读核对已有证据

本地根目录为 [runs/results/REBUILD35](../../runs/results/REBUILD35/)。run.json、plan.json 与各子目录 manifest.json 分别记录源版本、执行规模和模型哈希。status.json 标记阶段，错误保留在标准错误日志。train-r1/group-NNN.json 含各路逐期结果、留一参考、回报、梯度和概率比。不同组使用不同训练轨迹，不能把组均值趋势当成独立评估。更新版本由组号乘四。eval-NNN 与 fixed-r0 各有一组。全部核对通过才写 acceptance.json。

```powershell
Get-Content runs/results/REBUILD35/status.json
Get-Content runs/results/REBUILD35/plan.json
python -B tests/analyze_rebuild35.py train-r1 1
```

离线统计从已提交的动作归档计算全网和四个顺位区间的探索指标、部署量、余量、相邻共置和跨期保留率。参数为子目录和从 1 起的组号。统计不调用环境步进、不生成额外动作。只有一次独立训练，禁止根据某个中间版本的优异结果改换验收终点。
