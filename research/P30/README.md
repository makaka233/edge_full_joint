# P30 仿真环境与 336 GS D/S/T 联合短训——本地研究源码

本文件夹是 P30 研究工程的**源码交付版**，供 Windows WSL/Linux 本地改进和从零训练。内含 P30 冻结物理引擎、阶段 24–30 的研究源码、环境与训练配置、运行脚本、测试摘要和研究说明，**不含任何模型权重（.pt/.pth）、优化器快照、逐窗原始训练日志或私人轨迹**。

## 下载与解压

下载 [P30_source_no_models.tar.xz](./P30_source_no_models.tar.xz)。在 Linux/WSL 运行：

```bash
mkdir -p ~/edge_p30
tar -xJf P30_source_no_models.tar.xz -C ~/edge_p30 --strip-components=1
cd ~/edge_p30
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-p26.txt
export PY="$(command -v python)"
bash run.sh prepare
bash run.sh check
bash run.sh smoke
```

## 从零联合训练 336 GS

```bash
bash run.sh train --seed 20261113 --work /tmp/edge-p30-local
bash run.sh train --seed 20261117 --work /tmp/edge-p30-local
bash run.sh evaluate --seed 20261113 --case 986 --gs 336 --restore DST --work /tmp/edge-p30-local
```

训练从随机权重开始；没有上传历史检查点，**无法直接复验原来 336 GS 的模型权重**。先本地训练，才能评价新检查点。阅读归档中的 `README.md`、`RESEARCH.md` 和 `GITHUB_SOURCE_NOTE.md`，了解环境假设、已有负结果和复现边界。

## 已验证结论及限制

双种子 336 GS 联合短训的主要早期时延收益来自 S。早期 32 GS 占终点时延改善约 91.5%–95.2%；固定成熟 S 后，训练侧拟合的 224 副本静态布局相较已学 D/T 降低 14.30–39.43 ms。**尚未证明动态 D/T 相对强静态部署有可靠的长期净收益，不能将此交付版视为正式研究通过。**

对本地实验，保留不平滑原始 Reward、各模块实际更新次数、全部失败及独立留出评价。正式 5 种子 × 5040 GS 尚未启动。

- 压缩包原始 SHA256：`62cd9a7b59d3f21fb9a5091ef7298ddb5760dce7c9e1d195864b85c5d6f0a140`
- P30 研究资料：另见对话 Library 中的 P30 完整报告和原始证据包（未上传到 GitHub）。
