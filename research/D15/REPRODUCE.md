# D15 复现

从唯一项目根目录执行，所有输出使用 runs/results/D15 下的新目录。初次容量验证执行于 9cf0130599e9a81832ca55a782f400a8ffd52185，需求匹配验证执行于 831fb870d131c7ab151377623ef9cd38097f1de3。学习诊断使用 D14 原始历史权重，分析执行于 82ee3717（完整 SHA 见其 diagnosis.json）。各运行 manifest.json 保存执行 SHA、配置、源和二进制指纹。

```powershell
$env:PYTHONUTF8 = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:FAST_NATIVE_BUILD_DIR = "$PWD/runs/results/D12/basebuild01"
python -B main.py audit-config --output runs/results/D15/repro-config.json
python -B main.py --build-dir runs/results/D12/basebuild01 physical --d15-storage audit --output runs/results/D15/repro-storage
python -B main.py --build-dir runs/results/D12/basebuild01 physical --d15-storage run --output runs/results/D15/repro-capacity
python -B main.py --build-dir runs/results/D12/basebuild01 physical --d15-storage mix --output runs/results/D15/repro-mix
```

RAM 是运行时配置，C++ 事件内核源码没有变化；因此本机复用已验证的 D12 基础库。没有该本机库时先按 `main.py prepare` 构建基础库，并把 --build-dir 与 FAST_NATIVE_BUILD_DIR 指向新构建。comparison 库由上述 physical 入口在新输出目录自动构建，读取新 BUDGET。不能加载旧训练检查点并把它称为新环境的接续训练。

```powershell
python -B main.py --build-dir runs/results/D12/basebuild01 physical --d15-storage-report runs/results/D15/repro-capacity --output runs/results/D15/repro-capacity-audit
python -B main.py --build-dir runs/results/D12/basebuild01 physical --d15-storage-report runs/results/D15/repro-mix --output runs/results/D15/repro-mix-audit
python -B main.py --build-dir runs/results/D12/basebuild01 physical --d15-learning-audit --output runs/results/D15/repro-learning-audit
python -B -m research.D15.summarize
```

独立复核按 600 秒读取重新生成外生流，与实际 30 秒读取的全流指纹和计数比较，并恢复每个原生检查点核对原时延、原奖励和守恒。汇总脚本读取本轮固定目录 validation01、mix01、learning-audit01；它不是通用重跑选择器。若在纯源码机器重跑，应显式将新目录接入汇总，不能把新结果覆盖本轮证据。

学习诊断需要本机 D14 的 resume-baseline/paused.pt、resume-relational/paused.pt、相应 summary.json 和 audit-training/audit.json；逐一匹配已登记 SHA256。只对可信本地文件使用 torch.load。没有这些权重文件时不能仅凭 JSON 伪造诊断重放，可核对源码依赖和已发布的数值回执。

本轮测试曾因未预建 pytest 临时目录的父目录而出现设置错误，保留 tests01.log。创建新的 tests02 后 54 项通过、1 项可选大检查点检查未启用。正式运行日志还保留 Zig 编译器的头文件警告；两轮编译和物理进程均退出 0。

`.chk`、`.chk.monitor`、source-*.pt 和编译二进制保留本机。Git 发布配置、代码、协议、规划布局、小型 JSON、测试回执和原始日志。所有完成标记均指四期目标到达批次结清；为保持真实背景竞争，终点仍可能有新到达请求在途。
