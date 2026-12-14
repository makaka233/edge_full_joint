# D08_IMPL01　算力供需输入的训练对照

实施 [D08 已讨论的输入方案](../D08/AI_RESEARCH_REVIEW.md)，原始基线为 `82f3c381b0fa3931d44f74709e171dd8c139c170`。只增加位置网络输入 `log1p(rate[service]*work/cpu)` 和每角色 128 个初值为零的权重。首装使用配置名义率，后续用最近完整周期的真实到达，零值保留。阶段与全局网络不增加参数，解码器、学习函数、步长、KL、物理资源、S 和原始计分均不变。默认 Actor 仍使用原 D06。

训练和评价严格从主程序 physical 入口进入。本轮版本为 base 和 pressure，初始化 13、14，后续网络种子加 6000。两版旧参数及初始动作完全相同。训练键 126601–126616，8 批，每批每初始化两条，一奇一偶。沿用 D06 的探索键函数，不加入版本名或检查点号。每条连续四期，每期 7200 秒。每批参数固定，批末按原有首装 2 次、后续 6 次机会归一更新，保存第 0–8 批。每种版本最多 512 个期长分支，含主路径，不含尾流，实际早停与同动作复用据实统计。第一个批次两版实际结果逐项核对。

封存全部检查点后才评价。过程验证 126801–126804 在每个检查点分别做均值和单次随机动作的八小时连续运行，跨检查点同键抽样。末次另做首装保持。独立确认 126901–126904 只评价第 0、8 批的均值与随机动作，末次做首装保持。强静态加载 D06 中只用 126601–126608 训练数据预先确定的 static.npz，不重新搜索、不读取验证需求选布局。对照总计 392 条主轨迹。所有严重积压保留停算现场，失败不报告完整原回报或平均时延。全组均值仅在相应初始化的四条需求全部结清时给出。曲线保留每条实际记录并标记缺失，不选择表现最好的检查点。

复现于项目根目录，先使用新目录名避免覆盖原始运行。

~~~powershell
$r = 'runs/results/D08_IMPL01'
$env:PYTHONUTF8 = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:FAST_NATIVE_BUILD_DIR = "$PWD/$r/build01"
python -B main.py --build-dir "$r/build01" prepare
python -B -m pytest -q tests/native7200/test_d08.py tests/native7200/test_d06.py tests/native7200/test_d01.py tests/native7200/test_d02.py tests/native7200/test_d03.py tests/native7200/test_env_implement.py tests/native7200/test_physical_state_metamorphic.py --basetemp "$r/tmp-tests01" -o "cache_dir=$r/pytest-tests01"
python -B main.py --build-dir "$r/build01" physical --d08 run --output "$r/run01"
python -B main.py --build-dir "$r/build01" physical --d08-report "$r/run01" --output "$r/report01"
~~~

初始工作区已有 D05 未提交文件，本轮保留原状且不提交。运行清单保存实际加载模块与本轮代码指纹。轻量日志、每条轨迹 JSON/NPZ、统计、图表和权重指纹随本轮发布。原生 DLL、权重 PT、停算 CHK 保存在同一结果目录，本轮不上传这些大文件。
