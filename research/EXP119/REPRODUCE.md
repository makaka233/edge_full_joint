# EXP119 诊断复现

从仓库根运行。保护清单固定了 EXP118 的原始学习权重与旧账本 SHA。物理运行读取压力臂 GS200 的 `last.pt`、原独立评价 `compact/holdout.200.json`、旧协议与 EXP115 Seed20261113 的 `last.pt`。依赖文件保留在原实验目录。

```powershell
python -B -m scripts.exp119_support
python -B -m scripts.exp119_d_t_probe
python -B -m scripts.exp119_d_t_probe --protect
```

`runs/results/EXP119/attempts.jsonl` 保留全部 125 个物理尝试与完成回执。`paired.json` 保存三臂的请求身份和原始逐期结果。已有尝试时入口会要求先核对原账本，避免重复覆盖。EXP119 只进行了有界物理诊断，没有长训进程。
