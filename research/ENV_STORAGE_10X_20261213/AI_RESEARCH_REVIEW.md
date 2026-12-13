# ENV_STORAGE_10X_20261213 存储等比例调整

基线为 e50120a0。按要求将节点可用 RAM、SSD 与每个阶段的 RAM、SSD 预算同时乘 10，单位保持 GiB 和十进制 MB。Agent-D 的四个绝对存储特征的归一化除数同步乘 10。利用率、可行条件和基于利用率的费用公式保持原样。阶段预算为场景假设，未重新测量硬件。

## 验证范围

核对四组配置、归一化输入和已有部署矩阵。只用上一轮修订版种子 404 的四套固定部署各回放四个完整 GS，逐项对照原记录。若结果不一致则检查实现并报告。不进行新部署搜索、调参或训练。

## 结果

执行提交 `aa0a7d572208e465341efc70c35d79baabefbfbe`。四组共 120 项已逐项按十进制验证为原值的 10 倍，其余配置不变。全网 RAM 为 1600 GiB、SSD 为 220160 MB。28 阶段各部署一次需 330 GiB、33745.09832 MB。上一轮修订版档案中 80 份矩阵记录均合法，利用率最大绝对误差为 2.22×10⁻¹⁶。四项存储特征和利用率转为 float32 后均与原值一致。

配置[审计](../../runs/results/ENV_STORAGE_10X_20261213/audit.json)通过。[回放记录](../../runs/results/ENV_STORAGE_10X_20261213/cross/manifest.json)覆盖 16 GS，每套固定部署均使用 518236 个相同请求。[新结果](../../runs/results/ENV_STORAGE_10X_20261213/cross/seed-404.json)与[上一轮结果](../../runs/results/ENV_PHYSICAL_20261213/v2/cross/seed-404.json)逐字节相同，SHA256 为 `201a58df9ebe51f468d664b60f68d98ab0cd37a46b1cc4623483d1ea7d55f22c`。PowerShell 重定向编译警告和事件日志时报告 NativeCommandError，四组记录均已完整写出且独立哈希核对通过。未复跑其他种子。

## 复现

项目根目录下使用上一轮本地矩阵，指定全新输出路径。

```powershell
python -B main.py audit-config --output runs/results/ENV_STORAGE_10X_20261213/audit_repro.json
python -B main.py physical --output runs/results/ENV_STORAGE_10X_20261213/repro --cross-check runs/results/ENV_PHYSICAL_20261213/v2/revised/masks.npz
```
