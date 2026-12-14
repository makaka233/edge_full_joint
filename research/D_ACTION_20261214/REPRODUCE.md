# 复算 D_ACTION_20261214

在项目根目录使用现有环境。实测 Python 3.11、NumPy 2.4.6、Torch 2.11.0+cpu。指定与 BALANCED 物理表匹配且通过身份核验的构建。首次无构建可运行 `python -B main.py prepare --build-dir runs/results/BALANCED_20261214/build`。本次直接复用现有构建，拓扑特征会加载原生库，不推进事件队列。

[历史对照](../../runs/results/CAPACITY_RISK_20261214/holdout) 提供三份 windows 文件与清单。[终审输入](../../runs/results/FINAL_PHYSICS_20261214/check) 提供六份 check 文件及清单。原始输入各自的 SHA256 见审计结果的 inputs 字段。原请求身份核对沿用 FINAL_PHYSICS，当前工作仅重建第一期历史并核对规划样本与十类计数，没有再生成所有计分请求。

```powershell
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
python -B main.py physical --build-dir runs/results/BALANCED_20261214/build --audit-d runs/results/FINAL_PHYSICS_20261214/check runs/results/CAPACITY_RISK_20261214/holdout --output runs/results/D_ACTION_20261214/base_reproduction
python -B main.py physical --build-dir runs/results/BALANCED_20261214/build --audit-d runs/results/FINAL_PHYSICS_20261214/check runs/results/CAPACITY_RISK_20261214/holdout --output runs/results/D_ACTION_20261214/bias_reproduction --ablate-d-bias
python -B -m pytest -p no:cacheprovider -q tests/test_comparison.py tests/test_project_layout.py --basetemp runs/results/D_ACTION_20261214/check_reproduction
```

输出和测试使用新的目录名，避免覆盖。主测实际输出为 audit01，消融输出为 no_bias。NPZ 每个 i初始化_d需求 数组依次保存首期矩阵、第二期均值矩阵、第二期训练采样矩阵。所有矩阵维度为 28×32。首次结果提交与消融版本的 commit 字段不同，后者另有 bias_ablation 字段。复核时比较实际矩阵和 proposals、cohort_scores、inputs。比较训练状态的样本范围只有首个非启动决策，不读取或更新任何历史模型。

既有 15 窗的三种方案均值以总请求数、总完成数分别加权，6401–6403 的三个窗口另列。每组两次离线运行生成的原始矩阵逐项相同。探索性补充干预使用原策略同一旧部署，在模型副本清空 cell_bias，检查重新生成的噪声能准确还原原 latent。
