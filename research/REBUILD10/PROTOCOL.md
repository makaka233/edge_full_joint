# REBUILD10 · 按实际请求平均时延训练 Agent-D

[运行提交 b2eca62c7a7a1c61e38e4c4b8cfc6306496f5063](https://github.com/makaka233/edge_full_joint/commit/b2eca62c7a7a1c61e38e4c4b8cfc6306496f5063) · [配置](../../configs/rebuild10.json) · [结果与边界](AI_RESEARCH_REVIEW.md)

## 1. 环境与观测

沿用 [REBUILD09](../REBUILD09/PROTOCOL.md) 的物理定义、有限来源、设备强度、节点、服务和固定 S。两个 7200 秒计分周期内的实际请求均要完成。窗口末尾如有在途请求，策略继续在周期边界作出决策，背景需求继续发生。新请求继续使用资源，计分请求数保持不变，直至全部计分请求完成。

保留原 7016 个数值的含义和位置。独立的 `rebuild10_observe` 接口在末尾追加 6144 个数值，共 13160 个。每个 900 秒区间按原始接入点和业务累计请求在该段内的驻留秒数并除以 900。完成时计算本段内的停留时间，段末仍在途的请求计到右边界，下一段从左边界重新计算。同刻完成只计一次。观测保留最近 24 段，缺失位置为 NaN。运行时核对每个计分周期八段面积之和与原引擎计分面积增量。窗口外背景请求也进入真实观测，不作计分批次标签。

网络将有效历史恢复为从早到晚的顺序。每个接入点与服务依次编码 24 个到达率、24 个平均在途数、24 个有效标志。前两组用 log1p，缺失值编码为零。历史隐藏层仍为 16 维。Critic 在全局聚合后拼接剩余计分比例，三个决策位置分别取 1、0.5、0。Actor 不读取该比例或审计统计。新服务统计和外生指纹由 `rebuild10_audit` 单独读取。环境存档伴随文件使用 REBUILD10 标识，旧存档不能恢复到新环境。旧版 7016 维接口仍可用。

## 2. 目标与计算

主指标为完整计分批次合并后的请求平均完成时延。独立同分布轨迹下对应目标为

$$
J(\theta)=\frac{\mathbb E[D]}{\mathbb E[N]}.
$$

其中 $D$ 为累计完成时延，$N$ 为实际计分请求数。第 $i$ 条轨迹第 $t$ 个周期的 $d_{it}$ 为在途面积增量，包含在该段内发生的未完成等待，$n_{it}$ 为计分请求新增量。尾段有 $n_{it}=0$。每条轨迹完整结清后，$D_i=\sum_t d_{it}$，$N_i=\sum_t n_{it}$。外生条件相同也允许 $N_i$ 随部署变化。

每批 8 条独立轨迹，策略在收集期间冻结。$\bar D_{-i}$、$\bar N_{-i}$ 为其他七条完整轨迹的均值。保留固定尺度 $K=325.6\times14400=4688640$，不拿它替代实际请求数计算评价。记录中的 `cost` 为 $d_{it}/K$，训练目标另按下式构造。

$$
G_{it}=\frac{\bar N_{-i}\sum_{k\ge t}d_{ik}-\bar D_{-i}\sum_{k\ge t}n_{ik}}{K^2}.
$$

独立性使交叉乘积的期望可分解。动作得分函数乘上决策前已发生的成本，条件期望为零，因而每次只需计算从该决策起的回报。对完整轨迹求和后，未裁剪 Actor 成本梯度估计的期望与 $\nabla J$ 相差正尺度 $\mathbb E[N]^2/K^2$，另有固定的决策数归一化。该结论假设同策略独立采样且策略在所考察参数点可微。抽样反馈在截断边界沿用已有单侧处理，不保证每次 Adam 更新都能改善时延。

Actor 使用 $V_{it}-G_{it}$ 作为停止梯度的优势。负对数路径概率乘优势，对所有实际动作求和，再除以每批固定的 16 个常规决策数。Critic 拟合相同的 $G_{it}$，在所有真实决策上取二分之一均方误差。单标量 Critic，无额外跨轨迹残差基线，折扣为 1，完整结清后更新，无截断端预测。Adam 学习率 0.003，Critic 权重 0.5，总梯度范数上限 1。网络共享编码器，联合优化包含 Critic 梯度。

## 3. 预算与评价

模型初始化种子 20261216。训练使用外生种子 50000～50255，策略种子 60000～60255，各一一配对。最多 32 批、512 个计分周期。初始、第 16 次、第 32 次策略各评估 24 条，共 144 个计分周期。三版使用相同的外生种子 70000～70023、策略种子 80000～80023，独立于训练。每次只生成一张合法矩阵，不重抽、不修复。初始策略包含原有抽样反馈和中心化，学习改善只和本轮相同网络的初始策略比较。

首个训练边界保存，先核验恢复，再评估初始权重。恢复训练至第 16 次后配对评价，再继续至第 32 次并评价。合计约 1200 秒墙钟上限，调用前按剩余时间设置 `--seconds`。达到上限后在共同边界保存，未完整结清不报告最终均值。模型、断点、原始动作、日志与清单仅存于 [本地目录](../../runs/results/REBUILD10/)。

## 4. 构建与复核

在项目根目录使用 Windows、Zig 0.13.0、Python 3.11.7、NumPy 2.4.6、PyTorch 2.11.0+cpu。训练和评价由原主程序调用。DLL SHA-256 为 `c5a5a6fe37dec6d021627b676073753fd5e69a4b6b5a3a51f04f3896d52728ad`。本地已有结果时，以下命令不推进环境或更新策略。动作文件只从受信任的本地运行目录读取。

```powershell
python -B -m unittest discover -s tests -p "test_rebuild10.py" -v
python -B tests/verify_rebuild10.py
```

另有 [C++ 合成事件测试](../../tests/rebuild10.cpp)，核对原始接入点归属、跨 900 秒和 7200 秒的请求、未填满及环形覆盖的历史。用下方相同编译环境执行 `& $zig c++ -std=c++17 -O2 tests/rebuild10.cpp -o "$res/history.exe"`，再运行 `& "$res/history.exe"`。此前版本的本地 DLL 齐备时用 `python -B -m unittest discover -s tests -p "test_rebuild0[678].py" -q` 复核兼容性。

下列为本轮复现顺序，独立复跑需另计预算。已有产物不得覆盖。每次调用的秒数按同一个起点扣减，脚本中的独立函数用来计算剩余秒数。

```powershell
$res = "runs/results/REBUILD10"
$cfg = "configs/rebuild10.json"
New-Item -ItemType Directory -Path $res -ErrorAction Stop
$zig = ".\runs\results\NATIVE_7200S_WINDOWS\toolchain\ziglang\zig.exe"
$env:ZIG_LOCAL_CACHE_DIR = "$PWD/$res/zig-local"
$env:ZIG_GLOBAL_CACHE_DIR = "$PWD/$res/zig-global"
& $zig c++ -std=c++17 -O2 -shared simulation/native/native_api.cpp -o "$res/engine.dll"
$timer = [System.Diagnostics.Stopwatch]::StartNew()
function Invoke-Rebuild10Step {
    $seconds = [Math]::Floor(1200 - $timer.Elapsed.TotalSeconds)
    if ($seconds -le 0) { throw "Stop at saved boundary" }
    python -B -u -m training.deployment @args --config $cfg --seconds $seconds
    if ($LASTEXITCODE -ne 0) { throw "Check the saved run" }
}
Invoke-Rebuild10Step train train-r1 --until-boundary 1
Invoke-Rebuild10Step train train-r1 --verify
Invoke-Rebuild10Step evaluate eval-000 --weights "$res/train-r1/policy-000.pt"
Invoke-Rebuild10Step train train-r1 --resume --until-update 16
Invoke-Rebuild10Step evaluate eval-016 --weights "$res/train-r1/policy-016.pt"
Invoke-Rebuild10Step train train-r1 --resume --until-update 32
Invoke-Rebuild10Step evaluate eval-032 --weights "$res/train-r1/policy-032.pt"
```

运行前注册的版本由各自 manifest.json 记录。离线复核按原始决策路径还原概率与价值，按终点累计值减去历史前缀复算回报，核对历史在途面积、实际到达、合法布局、分业务时延、完整结清和三版本之间的外生指纹。只读复核不增加采样次数。
