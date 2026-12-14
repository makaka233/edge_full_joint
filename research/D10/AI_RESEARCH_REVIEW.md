# D10 研究起点与动作复核

本轮仅归档备份与离线复核，执行版本为 `bc912c3f9d37a3fb7a7ea3d876bf3309e17c33dc`。尚未修改学习规则或启动新训练。

2026-12-15 从 [D09-research-start](https://github.com/makaka233/edge_full_joint/tree/D09-research-start) 建立独立分支。远端标签已回读，指向 `bc912c3f9d37a3fb7a7ea3d876bf3309e17c33dc`。D09 的[训练代码](../../comparison/d09.py)、[实验报告](../D09/AI_RESEARCH_REVIEW.md)和[结果](../../runs/results/D09/run01/)保留不动。

本机另有 `runs/results/D10/backup/D09-workspace.zip` 和 `index.json`。备份包含全部 Git 跟踪文件、当时未忽略的未跟踪文件及 D09 run01 实际输出与日志，逐个解压校验了 2,144 个文件的 SHA-256。归档 SHA-256 为 `82d4ed3f3b75acb2468ee08a52bea7974b6ea3a6571b0cde0f6fa9c4493639be`。压缩包不含 .git、其他轮次被忽略的运行文件或构建缓存。工作区个人文件和未提交的 D05 改动只在本地存档。恢复个别工作文件前，可以按 index.json 中的路径和哈希核对，避免覆盖后续改动。

## 不运行仿真的动作复核

对 D09 保存的十个实际训练输入，保留每次的均值、随机方向和解码器，分别以标准差 0、0.1、0.5 重算。相对不加噪声的矩阵，标准差 0.1 和 0.5 分别平均改变 31.5 和 96.8 个二进制位置。按 D09 失败期已识别出的五个瓶颈阶段，0、0.1、0.5 分别有 1、1、5 个仍有该阶段的容量缺口。此项仅检查旧动作，未估计整条新轨迹结清率。

[逐项数字](../../runs/results/D10/backup/offline.json)在原生构建路径配置后可用以下 Python 片段复算。

```python
import numpy as np,json
from pathlib import Path
from comparison.d09 import decode_scores_original
from simulation.topology import CPU,WORK
root=Path('runs/results/D09/run01')
results=json.loads((root/'summary.json').read_bytes())
a=json.loads((root/'audit.json').read_bytes())['bounds']
report={}
for r in results['results']:
 if not r['training']:continue
 tag=r['tag'];obs=a[tag]['fixed_period'];j=obs['stage']
 for p,step in enumerate(r['steps']):
  z=np.load(root/f'{tag}-{p}.npz')
  m=z['mean']; y=decode_scores_original(m)
  for sigma in [0,.1,.5]:
   x=decode_scores_original(m+(z['draw']-m)*(sigma/.5))
   if sigma==.5:assert np.array_equal(x,z['layout'])
   d=report.setdefault(str(sigma),{'flips':[],'last_capacity':[]})
   d['flips'].append(int(np.sum(x!=y)))
   if p+1==len(r['steps']):d['last_capacity'].append([int((x[j]@CPU)*7200/WORK[j]),obs['count_by_7170']])
print(report)
```
