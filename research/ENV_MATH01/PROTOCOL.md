# ENV_MATH01　数学核算范围与复核方法

基准提交 [79cb907312d95ca4e664a38f2b191f9c6a49bbbd](https://github.com/makaka233/edge_full_joint/commit/79cb907312d95ca4e664a38f2b191f9c6a49bbbd)，分支 `research/env-math01`。本轮只推导数量关系并以存档作数值核对。不选择新参数、拓扑或模型，不执行仿真、训练、部署搜索和新需求抽样。D05 的未提交改动未参与本轮计算。输入身份见 [inputs.json](inputs.json)。

## 研究问题与数据

1. 按当前发生器的来源、活跃、偏好和强度更新规律推导请求流量和时间尺度。估算单位业务强度下的期望值，不能把它当成轨迹实测均值。
2. 用 D04 四条已公开 14 天外生需求的所有 672 个周期，交叉四张原有合法布局。对 2,688 个布局与周期组合分别求 CPU 最低峰值、全资源最低峰值、保持 CPU 和无线容量不变时的有线带宽临界倍数、在一期容量约束下没有竞争的最小平均服务时间。按先决条件无法成立者留空。仅在已有布局间计算数学上的覆盖范围，不产生在线动作。
3. 再以 LEGACY_DST01 的已到达 5,571 条请求、首装及四张参照布局计算同样的量。30 秒总量与两小时总量各用对应区间换算，禁止把前缀当成长周期。没有后续外生流输入。
4. 根据 D03 实际 44 次替换记录、四张参照布局的全部 12 个有向替换，检查完全重叠的 RAM/SSD 下界、完全先撤时丧失公共副本的阶段数，以及在原奖励下的切换盈亏平衡式。不假定 SSD 使用量就是实际迁移量。
5. 所有线性规划检查非负性、原始与对偶约束残差、目标相对差，阈值 1e-7。按轨迹、部署各取第 1、84、168 期核对已有 comparison.physical.flow_bound，共 48 项。测试包含同次缩放、单阶段已知瓶颈、无变化零成本和时间尺度。没有把四条需求当成 672 条独立轨迹。

## 复核

使用单一检出和主入口，输出改用未占用目录。命令仅调用离线分支，不编译或装入物理引擎。完整推导在本轮单文件交接中。

```powershell
$r = 'runs/results/ENV_MATH01'
New-Item -ItemType Directory -Force -Path $r | Out-Null
python -B -m pytest -q tests/native7200/test_environment_math.py --basetemp "$r/tmp-new" -p no:cacheprovider
python -B main.py physical --env-math --output "$r/run-new"
```
