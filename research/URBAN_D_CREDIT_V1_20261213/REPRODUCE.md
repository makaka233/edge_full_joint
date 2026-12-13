# Windows 复算

在仓库根目录执行。原环境 Python 3.11.7、NumPy 2.4.6、PyTorch 2.11.0+cpu、SciPy 1.17.1。主入口沿用 `scripts.native_7200s`，只增加 `audit-parameters --credit` 分支。使用上轮随 Git 交付的紧凑证据，无需大型模型、DLL 或新的物理运行。项目文件保持原字节与换行。

```powershell
$r = 'runs/results/URBAN_D_CREDIT_V1_20261213'
$tag = Get-Date -Format 'yyyyMMdd_HHmmss_fff'
python -B -m pytest -q -p no:cacheprovider tests/native7200/test_urban_credit.py tests/native7200/test_urban_credit_archive.py tests/native7200/test_urban_credit_blocks.py tests/native7200/test_urban_position.py tests/native7200/test_urban_position_evidence.py tests/native7200/test_urban_position_moves.py tests/native7200/test_urban_position_clocks.py tests/native7200/test_urban_density_evidence.py tests/native7200/test_density_head.py tests/native7200/test_urban_density_audit.py tests/native7200/test_urban_density_physics.py tests/native7200/test_graph_action.py tests/native7200/test_urban_graph.py tests/native7200/test_urban_graph_history.py tests/native7200/test_urban_graph_math.py tests/native7200/test_urban_profile.py tests/native7200/test_urban_review.py tests/native7200/test_urban_demand.py tests/native7200/test_urban_score_metrics.py tests/native7200/test_urban_score_physics.py tests/native7200/test_urban_score_audit.py --basetemp "$r/pytest_$tag"
if ($LASTEXITCODE -ne 0) { throw 'Tests failed' }
python -B -m scripts.native_7200s audit-parameters --credit --output "$r/run_$tag"
if ($LASTEXITCODE -ne 0) { throw 'Credit checks failed' }
```

[134 项定向测试](../../runs/results/URBAN_D_CREDIT_V1_20261213/tests.log)。实际批次使用输出名 check 和 repeat，各自约 8.01 和 7.80 秒，分别见[首次运行](../../runs/results/URBAN_D_CREDIT_V1_20261213/check.log)和[独立重跑](../../runs/results/URBAN_D_CREDIT_V1_20261213/repeat.log)。两次均在 b3a6029751deb06c00d96652db37a3fdc9ed2286 执行。9 项产物哈希逐项相同。Git 保留首份完整结果和第二次运行的验收清单，避免重复存放。执行用时不参与相等性检查。

```powershell
@'
import hashlib, json
from pathlib import Path
p = Path('runs/results/URBAN_D_CREDIT_V1_20261213')
def receipt(d):
    return json.loads((p/d/'receipt.json').read_bytes())
a, b = receipt('check'), receipt('repeat')
assert a['hashes'] == b['hashes']
assert a['source'] == b['source']
for f, stamp in a['hashes'].items():
    assert hashlib.sha256((p/'check'/f).read_bytes()).hexdigest() == stamp
print('Verified', len(a['hashes']))
'@ | python -B -
```

在报告提交重新执行时，identity.json 的提交号将不同。比较其他数值产物前先确认依赖和协议相同。不同浮点平台应先核验矩阵和输入指纹，再按协议的数学门槛复算，不得由浮点近似一致推断实际训练效果。

核心代码含[账本复核](../../edge_joint/native7200/validation/urban_credit_archive.py)、[块重采样](../../edge_joint/native7200/validation/urban_credit_blocks.py)、[解析矩](../../edge_joint/native7200/validation/urban_credit_math.py)、[真实网络梯度检查](../../edge_joint/native7200/validation/urban_credit.py)和[独立损失](../../edge_d/credit.py)。每个实际运行都使用新目录，不覆盖封存资料。
