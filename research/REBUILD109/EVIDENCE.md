# REBUILD109 · 核查记录与复算

[研究问题与范围](PROTOCOL.md) · [离线程序](../../tests/report_rebuild109.py) · [阶段目录](../../simulation/native/scenario.hpp) · [配额](../../simulation/native/resource_profile.hpp)

在原项目根目录，Python 启用断言，NumPy 2.4.6，SciPy 1.17.1，Git。程序复用 [107 的目录解析和子集枚举](../../tests/report_rebuild107.py)。需要原机的 [94 清单](../../runs/results/REBUILD94/r1/manifest.json) 与 [103 清单](../../runs/results/REBUILD103/r1/manifest.json)。原始文件保留在项目共享结果目录，GitHub 不含这些文件。

| 内容 | 标识 |
|---|---|
| 第一版计算提交 | [0cf0c96904ef100314bd95b5c77e277cd0adb5e1](https://github.com/makaka233/edge_full_joint/commit/0cf0c96904ef100314bd95b5c77e277cd0adb5e1) |
| [首份记录](../../runs/results/REBUILD109/r1-offline.json) SHA-256 | `363c07638d161263876581eec5075d9969fe4e46ebcf3729b5efbbab77d31e26` |
| 补查同时增配的提交 | [3c4170f8ea8c67ece8ca04bfb55a124c48046f32](https://github.com/makaka233/edge_full_joint/commit/3c4170f8ea8c67ece8ca04bfb55a124c48046f32) |
| [完整记录](../../runs/results/REBUILD109/r2-offline.json) SHA-256 | `e5f40bd874df82a5efa48a38dc5e5b9426e84fb91e2fafd3c959be120d3ec97a` |

`analysis_sha` 记录执行提交。`inputs` 记录两项源码和两份清单的散列。用当前版本复算时另存。

```powershell
New-Item -ItemType Directory -Force runs/results/REBUILD109 | Out-Null
python -B tests/report_rebuild109.py | Set-Content -Encoding ascii runs/results/REBUILD109/recheck.json
```

- `cases` 的键与报告的 12 组对照对应。`single` 按阶段行号排列，`pairs` 和 `chains` 按业务 S1–S8 排列。`local`、`bounds` 的三个数分别为只看索引、只看核验、二者合计的上界。前两个上界分别允许忽略其他阶段，不保证同时达到。
- `maximum_proof`、`equal_proof`、`together_proof` 是三项独立的存在性证明。每个列表有 32 列，按 `caps` 的顺序写明每列的阶段编号。另一个求解器版本可给出不同合法构造。复核时检查列内无重复、行全覆盖、逐列配额、目标数量即可。禁止将其导入决策或训练。
- `additions` 为已有图上的逐场景结果。`blocks` 依次统计可增配、仅 RAM 不足、仅 SSD 不足、两者均不足。`per_row` 按 22 行列出单独可增加的位置数。`simultaneous` 内 `hosts` 为至少能放一份的不同节点数，`extra` 为保留原图可同时增加的副本数，`by_node` 为逐节点分解，三项内部均按索引、核验、合计排列。各项最大值不能相加。`totals` 汇总 12 张图的 `blocks`，除以 12 得每图平均。
- 现行规则下每图有 704 个二值元素，已放 91 份。按阶段种类分别有 138、240、235 个零元素。每图单独增加的备选数和三类受限数之和必须与这些数一致。逐图核查了所有旧的单独增配选择在每个放宽方案中仍然可行。
