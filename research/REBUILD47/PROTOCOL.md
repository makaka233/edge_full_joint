# REBUILD47 · 本机首次学习验收与复现

2026-12-18　[运行提交 710c8a44ff85bbaf069b6d79ed4c2707311c66c3](https://github.com/makaka233/edge_full_joint/commit/710c8a44ff85bbaf069b6d79ed4c2707311c66c3) · [已确认算法](../REBUILD46/DESIGN.md) · [获批方案与预定统计](../REBUILD46/PROTOCOL.md) · [配置](../../configs/rebuild47.json)

## 已锁定的范围

新 DLL 只在增加 REBUILD47_CAPACITY 宏后切换到七档新配额，资源映射和断点分开。保留 REBUILD25、29、30 的计分、外生需求和资源时钟，固定 S 与分配器不变。图编码后用[联合读出](../../agents/deployment/branch.py)逐列生成合法矩阵。[训练](../../training/branch_update.py)按已执行分支做监督，真实残差与可微校正项只用于 Actor，预测器不进入执行。没有专家布局、额外奖励、重抽或调参。

[原程序](../../training/deployment.py)的 rebuild47 入口调用[单线控制](../../training/rebuild47.py)，继续使用原分段运行与存档。8 路各 4 期同步更新，四组两周共 168 次。首组前 8 个同步期计入正式训练。留出固定为更新 0、84、168 和三项对照。R0 用旧身份还原映射，扩容固定对照每节点最多新增一份可容纳的 V，依次按同机 I、副本少、编号小排序。首张保持复用终版的真实首张矩阵，并检查首期报告。均不参与训练。

最多 13440 个计分期及 80 个自然结清期。主筛查只看终点相对初始的合并时延降幅至少 5%、至少 6/8 环境变快、恶化超过 10% 至多 1 路。固定竞争力、保持对照及段内外方向单列。无同配额旧算法训练线，不能量化相对旧算法的增益。单次训练不能证明多种子收敛。

## 复现条件

本机 Windows x64、Python 3.11.7、PyTorch 2.11.0+cpu、NumPy 2.4.6。以下命令记录已执行的流程，仅供空白运行目录复现。已运行的目录不得重新启动 pilot。进入项目根目录使用现有 Zig 工具链，缓存及二进制保留本机。

```powershell
$res = "runs/results/REBUILD47"
New-Item -ItemType Directory -Force -Path $res
$zig = ".\runs\results\NATIVE_7200S_WINDOWS\toolchain\ziglang\zig.exe"
$env:ZIG_LOCAL_CACHE_DIR = "$PWD/$res/zig-local"
$env:ZIG_GLOBAL_CACHE_DIR = "$PWD/$res/zig-global"
& $zig c++ -std=c++17 -O2 -shared -DREBUILD25_ACCEPTANCE -DREBUILD29_ACCEPTANCE -DREBUILD30_ACCEPTANCE -DREBUILD47_CAPACITY simulation/native/native_api.cpp -o "$res/engine.dll" 2> "$res/build.log"
if ($LASTEXITCODE -ne 0) { Get-Content "$res/build.log" -First 24; exit 1 }
Get-FileHash "$res/engine.dll"
python -B -m unittest discover -s tests -p "test_rebuild47.py" -v
python -B -u -m training.deployment rebuild47 pilot
python -B -u -m training.deployment rebuild47 launch
```

测试依赖原 tests/fixtures/rebuild41 的 R0.bin 和旧版 engine.dll。新版 DLL SHA-256 为 8440ed94b512232f7d07cec16b61420d69bc917cd3a14bf9cbf15ac768bf20b1。实际源码、随机流、库和配置以本机 [run.json](../../runs/results/REBUILD47/run.json) 为准。旧版测试还依赖原 REBUILD39 运行目录的 DLL。仅复核本轮工程无需重跑历史实验。

## 运行状态与恢复

查看 [status.json](../../runs/results/REBUILD47/status.json) 的本地时间、进程和已提交边界，并与 worker.log、worker.err 和系统进程交叉核验。tick 为一条线累计的同步期，group 为已结清组数。段末可能先保存动作后更新，两次提交的 tick 相同。中断后先确认未运行且已通过 pilot，保持原配置、DLL 与运行源码不变，使用 `python -B -u -m training.deployment rebuild47 resume`。原子断点、进程锁和路径核对防止重复执行已提交的段。不要以 launch 覆盖原有记录。

预计完成后核对 [验收结果](../../runs/results/REBUILD47/acceptance.json)、两个方向文件和 REBUILD47-analysis.zip。压缩包仅含汇总记录。需同时查 status.json 和运行日志，不能仅凭存在一个验收文件判断完成。核查方向使用同一批已执行路径，不增加仿真。
